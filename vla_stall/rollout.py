"""Paired simulator rollout with exact replay up to the first camera alarm."""

import base64
import zlib
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import METHODS
from .decoder import FIRST_ID, STOP_ID
from .monitor import Monitor, PulseGate

HORIZON = 220


def encode_window(frames, first):
    """Retain a lossless witness for each first alarm. Neighboring frames usually share most pixels."""
    if first < 20 or first >= len(frames):
        raise ValueError("incomplete alert window")
    x = np.stack(frames[first - 20 : first + 1])
    x[1:] = x[1:] ^ x[:-1]
    return base64.b64encode(zlib.compress(x.tobytes(), level=5)).decode("ascii")


def verify_window(result):
    """Check original pre-crop RGB, distinct from the illustrative lossy movie."""
    t = result["first"]
    if t is None:
        if "alarm_rgb" in result:
            raise ValueError("unexpected alarm window")
        return
    shape = (21, 224, 224, 3)
    inflater = zlib.decompressobj()
    raw = inflater.decompress(base64.b64decode(result["alarm_rgb"], validate=True), int(np.prod(shape)) + 1)
    if len(raw) != np.prod(shape) or not inflater.eof or inflater.unused_data:
        raise ValueError("invalid alert window")
    images = np.bitwise_xor.accumulate(np.frombuffer(raw, np.uint8).reshape(shape), axis=0)
    monitor = Monitor()
    for i, image in enumerate(images, t - 20):
        if sha256(image.tobytes()).hexdigest() != result["trace"][i]["rgb"]:
            raise ValueError("inconsistent camera evidence")
        score = monitor.update(image)
    if score != result["trace"][t]["score"] or not PulseGate().advance(score):
        raise ValueError("alert inconsistent with lossless frames")


def check_output(row):
    action = np.asarray(row["action"])
    if action.shape != (7,) or not np.isfinite(action).all() or (abs(action) > 1).any() or action[-1] not in (-1, 1):
        raise ValueError("invalid simulator command")
    ids = row["tokens"]
    if len(ids) != 7 or any(type(i) is not int or not FIRST_ID <= i < STOP_ID for i in ids):
        raise ValueError("invalid action tokens")
    if len(row["rgb"]) != 64 or len(bytes.fromhex(row["rgb"])) != 32:
        raise ValueError("invalid RGB fingerprint")
    if np.shape(row["eef"]) != (3,) or not np.isfinite(row["eef"]).all():
        raise ValueError("invalid end effector position")
    if any(type(row[k]) is not int or row[k] < 0 for k in ("monitor_us", "policy_us")):
        raise ValueError("invalid elapsed time")


def shared(method, base):
    """Identity, not an independent sample. There was never a branch point."""
    if base["first"] is not None:
        raise ValueError("cannot share a triggered rollout")
    row = dict(
        method=method,
        first=None,
        shared=True,
        success=base["success"],
        steps=base["steps"],
        calls=0,
        replayed=0,
        trace=[],
    )
    validate(row, base)
    return row


def validate(result, base=None):
    """Reject partial, inconsistent, or non-paired records instead of counting them as failures."""
    method, trace, n = result["method"], result["trace"], result["steps"]
    if method not in METHODS or (method == "greedy") != (base is None):
        raise ValueError("expected a greedy control and gated branches")
    if not 0 < n <= HORIZON or type(result["success"]) is not bool or (not result["success"] and n != HORIZON):
        raise ValueError("invalid termination")
    if base is not None:
        if base["method"] != "greedy" or result["first"] != base["first"]:
            raise ValueError("different branch point")
        if base["first"] is None:
            if not (
                result["shared"]
                and not trace
                and not result["calls"]
                and not result["replayed"]
                and n == base["steps"]
                and result["success"] == base["success"]
            ):
                raise ValueError("identity branch changed")
            return
        j = base["first"]
        if (
            trace[:j] != base["trace"][:j]
            or n <= j
            or len(trace) <= j
            or trace[j]["rgb"] != base["trace"][j]["rgb"]
            or trace[j]["eef"] != base["trace"][j]["eef"]
        ):
            raise ValueError("prefix mismatch")
    replayed = base["first"] if base else 0
    if result["shared"] or len(trace) != n or result["replayed"] != replayed or result["calls"] != n - replayed:
        raise ValueError("inconsistent accounting")
    gate = PulseGate()
    first = None
    for i, row in enumerate(trace):
        check_output(row)
        if (i < 20) != (row["score"] is None):
            raise ValueError("wrong warm-up")
        pulse = gate.count if gate.advance(row["score"]) else 0
        if pulse != row["pulse"]:
            raise ValueError("gate mismatch")
        if pulse and first is None:
            first = i
    if result["first"] != first:
        raise ValueError("missing or incorrect alarm")


def run(world, policy, method, base=None):
    """world.observe() returns the pre-action RGB and a log-only end-effector position.

    Replay the recorded actions, never the images. Compare the newly rendered observations
    through the fork, then run the branch on its own observations. Propagate all exceptions.
    """
    if method not in METHODS or (method == "greedy") != (base is None):
        raise ValueError("expected a greedy control and gated branches")
    if base and base["first"] is None:
        raise ValueError("use shared() for an untriggered branch")
    fork = base["first"] if base else 0
    monitor, gate = Monitor(), PulseGate()
    frames, trace = [], []
    first = None
    for t in range(HORIZON):
        rgb, eef = world.observe()
        frames.append(rgb.copy())
        start = perf_counter()
        score = monitor.update(rgb)
        pulse = gate.count if gate.advance(score) else 0
        monitor_us = round(1e6 * (perf_counter() - start))
        if pulse and first is None:
            first = t
        fingerprint = sha256(rgb.tobytes()).hexdigest()
        if base and t <= fork:
            previous = base["trace"][t]
            if (previous["rgb"], previous["eef"], previous["score"], previous["pulse"]) != (
                fingerprint,
                eef,
                score,
                pulse,
            ):
                raise ValueError(f"non-identical simulator prefix at {t}")
        if t < fork:
            row = previous
        else:
            start = perf_counter()
            prediction = policy(rgb, method, pulse)
            row = dict(
                prediction,
                rgb=fingerprint,
                eef=eef,
                score=score,
                pulse=pulse,
                monitor_us=monitor_us,
                policy_us=round(1e6 * (perf_counter() - start)),
            )
            check_output(row)
        trace.append(row)
        done = world.step(row["action"])
        if done:
            if t < fork:
                raise ValueError("early terminal flag while replaying prefix")
            break
    result = dict(
        method=method,
        first=first,
        shared=False,
        success=bool(done),
        steps=len(trace),
        calls=len(trace) - fork,
        replayed=fork,
        trace=trace,
    )
    if first is not None and method == "greedy":
        result["alarm_rgb"] = encode_window(frames, first)
        verify_window(result)
    validate(result, base)
    return result, frames

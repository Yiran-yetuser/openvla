"""Offline translation diagnostics for the archived LIBERO-Spatial experiment.

The units of a simulator action are NOT metres. Only positions are converted
to millimetres. We never treat consecutive actions as independent rollouts.
"""

import re
from collections import Counter
from itertools import groupby
from math import dist, hypot, isclose, isfinite
from statistics import fmean

NEAR_ZERO = 0.02  # Historical command-norm threshold, not a position tolerance.
STAGES = ("start", "middle", "penultimate")
QUANT = {"nf4": True, "double_quant": False, "compute": "bfloat16"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(values, size):
    require(isinstance(values, list) and len(values) == size
            and all(type(x) in (float, int) and isfinite(x) for x in values),
            f"expected {size} finite numeric components")
    return tuple(values)


def indexed_frames(data):
    """Index by physical demonstration and timestep, not JSON row order."""
    require(data["split"] == "train[0:8]" and data["held_out_from_training"] is False,
            "expected training diagnostics, not held-out frames")
    require(data["quantization"] == QUANT and data["quantization"]["nf4"] is True
            and data["quantization"]["double_quant"] is False,
            "offline quantization mismatch")
    rows, seen = {}, set()
    for row in data["rows"]:
        eid, t, length = (row[k] for k in ("episode", "t", "length"))
        require(all(type(x) is int for x in (eid, t, length))
                and 0 <= eid < 8 and length >= 4, "bad episode, step or length")
        key = (eid, t)
        require(key not in rows, f"duplicate frame {key}")
        digest = row["image_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", digest) and digest not in seen, "bad or repeated image hash")
        seen.add(digest)
        vector(row["raw_target"], 7)
        rows[key] = row
    require(len(rows) == data["samples"] == 24, "incomplete frame set")
    for eid in range(8):
        part = [r for (e, _), r in rows.items() if e == eid]
        require(len(part) == 3 and len({(r["length"], r["instruction"]) for r in part}) == 1,
                f"invalid trajectory {eid}")
        last = part[0]["length"] - 2
        require(sorted(r["t"] for r in part) == [0, last // 2, last], f"sampling mismatch {eid}")
    return rows


def _mae(a, b):
    return fmean(abs(x - y) for x, y in zip(a, b, strict=True))


def _translation_stats(predicted, targets):
    losses = [_mae(p, y) for p, y in zip(predicted, targets, strict=True)]
    zero = [fmean(map(abs, y)) for y in targets]
    gains = [z - v for z, v in zip(zero, losses, strict=True)]
    by_episode = [fmean(gains[i : i + 3]) for i in range(0, len(gains), 3)]
    return {
        "xyz_mae": round(fmean(losses), 8),
        "mae_reduction_vs_zero_pct": round(100 * fmean(gains) / fmean(zero), 3),
        "beats_zero_frames": sum(g > 0 for g in gains),
        "beats_zero_trajectories": sum(g > 0 for g in by_episode),
        "unique_xyz": len(set(predicted)),
        "near_zero": sum(hypot(*p) < NEAR_ZERO for p in predicted),
        "near_zero_by_stage": {s: sum(hypot(*p) < NEAR_ZERO for p in predicted[i::3])
                               for i, s in enumerate(STAGES)},
    }


def compare_frames(local, official):
    """Match images, labels and raw actions before comparing predictions."""
    a, b = indexed_frames(local), indexed_frames(official)
    require(a.keys() == b.keys(), "different episode/step sets")
    keys = sorted(a)
    for key in keys:
        for field in ("image_sha256", "length", "instruction", "raw_target"):
            require(a[key][field] == b[key][field], f"unmatched {field} for {key}")
    targets = [tuple(a[k]["raw_target"][:3]) for k in keys]
    require(any(hypot(*t) > 0 for t in targets), "zero-only labels")
    arms = {"base": a, "adapter": a, "adapter_no_crop": a, "official": b, "official_no_crop": b}
    outputs = {}
    for name, records in arms.items():
        outputs[name] = []
        for key in keys:
            row = records[key]
            action = vector(row[name]["action"], 7)
            motion = _mae(action[:6], row["raw_target"][:6])
            require(isclose(motion, row[name]["motion_mae_6d"], rel_tol=0, abs_tol=1e-12),
                    f"motion summary disagrees with {name} prediction at {key}")
            outputs[name].append(action[:3])
    # Use only the offline adapter to select the signature; do not choose
    # whichever command best matches the simulator traces.
    modes = Counter(outputs["adapter"]).most_common()
    require(len(modes) == 1 or modes[0][1] > modes[1][1], "no unique adapter mode")
    mode = modes[0][0]
    matches = [i for i, x in enumerate(outputs["adapter"]) if x == mode]
    # Post-hoc accounting, not a calibrated detector. Each row in each
    # stratum is scored on exactly the same ground truth as the zero command.
    groups = {}
    for label, in_mode in (("mode", True), ("other", False)):
        ids = [i for i, x in enumerate(outputs["adapter"]) if (x == mode) == in_mode]
        if not ids:
            continue
        actual = [_mae(outputs["adapter"][i], targets[i]) for i in ids]
        null = [fmean(map(abs, targets[i])) for i in ids]
        groups[label] = {"frames": len(ids), "adapter_xyz_mae": round(fmean(actual), 8),
                         "zero_xyz_mae": round(fmean(null), 8),
                         "beats_zero": sum(x < y for x, y in zip(actual, null, strict=True))}
    return {
        "adapter_error_by_output": groups,
        "frames": len(keys),
        "trajectories": len({e for e, _ in keys}),
        "instructions": len({row["instruction"] for row in a.values()}),
        "distinct_target_xyz": len(set(targets)),
        "target_min_norm": round(min(hypot(*t) for t in targets), 8),
        "zero_xyz_mae": round(fmean(fmean(map(abs, t)) for t in targets), 8),
        "arms": {name: _translation_stats(p, targets) for name, p in outputs.items()},
        "adapter_mode": {
            "xyz": list(mode),
            "norm": round(hypot(*mode), 8),
            "frames": len(matches),
            "trajectories": len({keys[i][0] for i in matches}),
            "distinct_target_xyz": len({targets[i] for i in matches}),
            "also_mode_without_crop": sum(outputs["adapter_no_crop"][i] == mode for i in matches),
        },
    }


def trace_summary(trace, mode):
    """Summarize one unbroken sequence of pre-action observations."""
    steps = trace["actions"]
    require(trace["error"] is None and type(trace["success"]) is bool and steps,
            "simulator error or empty trace")
    require(all(type(r["step"]) is int and r["step"] == i for i, r in enumerate(steps)),
            "missing or duplicated step")
    xyz = [vector(r["simulator_action"], 7)[:3] for r in steps]
    positions = [vector(r["eef_pos"], 3) for r in steps]
    near = [hypot(*x) < NEAR_ZERO for x in xyz]
    longest = max((sum(1 for _ in run) for flag, run in groupby(near) if flag), default=0)
    result = {
        "success": trace["success"],
        "commands": len(steps),
        "near_zero": sum(near),
        "longest_near_zero_run": longest,
        "max_sampled_eef_excursion_mm": round(1000 * max(dist(p, positions[0]) for p in positions), 4),
    }
    # Compare exact decoded commands only within the same adapter. The
    # official checkpoint has slightly different denormalization statistics.
    if mode is not None:
        result["exact_offline_mode"] = xyz.count(tuple(mode))
    return result


def compare_traces(traces, checkpoints, mode):
    """Pair by task and state index. Legacy records lack full-state hashes."""
    output = []
    for trial in (0, 1):
        pair = {"task": 0, "initial_state": trial}
        observed = []
        for arm in ("adapter", "official"):
            trace = traces[arm, trial]
            require(trace["task_id"] == 0 and trace["trial"] == trial and trace["seed"] == 7
                    and trace["center_crop"] is True and trace["double_quant"] is False
                    and trace["checkpoint"] == checkpoints[arm], f"{arm}/{trial}: incompatible setup")
            pair[arm] = trace_summary(trace, mode if arm == "adapter" else None)
            first = trace["actions"][0]
            observed.append((trace["instruction"], first["eef_pos"], vector(first["gripper_qpos"], 2)))
        require(observed[0] == observed[1], f"state {trial}: initial observations differ")
        output.append(pair)
    return output

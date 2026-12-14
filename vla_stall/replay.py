"""Audit archived alarms. NumPy only. The hypothetical stop accounting is not an intervention."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "results"
THRESHOLD = 0.30


def alarm(scores, threshold):
    series = np.asarray(scores)
    if not np.isfinite(series).all():
        raise ValueError("invalid score")
    indices = np.flatnonzero(series > threshold)
    return int(indices[0]) if indices.size else None


def cutoff(peaks, budget):
    """Largest alarm set with at most budget success alerts; strict > excludes boundary ties."""
    if not 0 <= budget < len(peaks):
        raise ValueError("need more development successes")
    return float(sorted(peaks, reverse=True)[budget])


def cusum(values, fit):
    """Adapted pixel EMA-CUSUM (Choi et al., arXiv:2612.16143, §8.2) on grayscale thumbnails."""
    fit = np.sort(fit)

    def stagnation(x):
        return 1 - np.searchsorted(fit, x, side="right") / len(fit)

    ref = stagnation(fit)
    increments = (stagnation(np.asarray(values)[1:]) - ref.mean()) / ref.std() - 0.25
    cumulative = np.cumsum(np.r_[0.0, increments])
    return cumulative - np.minimum.accumulate(cumulative)


def summarize(rows):
    if any(i is not None and not 0 <= i < length for _, length, i in rows):
        raise ValueError("alarm outside recording")
    totals = dict(
        n=len(rows),
        success=sum(int(y) for y, _, _ in rows),
        alarms_on_success=0,
        alarms_on_failure=0,
        total_calls=sum(int(n) for _, n, _ in rows),
        failure_calls_remaining=0,
        success_calls_remaining=0,
    )
    for y, length, i in rows:
        if i is not None:
            outcome = "success" if y else "failure"
            totals["alarms_on_" + outcome] += 1
            # i actions executed, i-th observation precedes the i-th action.
            totals[outcome + "_calls_remaining"] += int(length) - i
    return totals


def load(path, dev_only=False):
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    keys = list(zip(d["policy"].tolist(), d["task"].tolist(), d["state"].tolist(), strict=True))
    expected = {
        (p, t, s)
        for p in ("official", "local", "pilot")
        for t in range(10)
        for s in range(10 if dev_only or p == "pilot" else 50)
    }
    if keys != sorted(expected):
        raise ValueError("wrong, repeated or unsorted trials")
    if d["success"].dtype != bool or d["signals"].shape != (sum(d["frames"]), 3):
        raise ValueError("invalid recording structure")
    result = {}
    arrays = np.split(d["signals"], np.cumsum(d["frames"])[:-1])
    for k, y, a in zip(keys, d["success"], arrays, strict=True):
        if not (1 <= len(a) <= 220 and (y or len(a) == 220) and np.isfinite(a).all()):
            raise ValueError(f"invalid episode {k}")
        if not ((a[:20, :2] == -1).all() and (a[20:, :2] >= 0).all() and a[0, 2] == -1 and (a[1:, 2] >= 0).all()):
            raise ValueError(f"invalid warm-up {k}")
        result[k] = (bool(y), a)
    return result


def streams(a, fit):
    # Higher = more likely to alarm. Never use outcome or total length to score a frame.
    return {
        "span": np.where(a[:, 0] < 0, -1000, -a[:, 0]),
        "frame_mad": np.where(a[:, 1] < 0, -1000, -a[:, 1]),
        "clock": np.arange(len(a)),
        "ema_cusum": cusum(a[:, 2], fit),
    }


def analyze(records):
    positive = [a for (p, _, s), (y, a) in records.items() if p == "official" and s < 10 and y]
    fit = np.concatenate([a[1:, 2] for a in positive])
    dev = [streams(a, fit) for a in positive]
    budget = sum(int(max(r["span"]) > -THRESHOLD) for r in dev)
    thresholds = {m: cutoff([max(d[m]) for d in dev], budget) for m in dev[0]}
    thresholds["span"] = -THRESHOLD
    groups = {}
    for (p, _, s), (y, a) in records.items():
        g = p + ("_dev" if s < 10 else "_test")
        for m, scores in streams(a, fit).items():
            i = alarm(scores, thresholds[m])
            groups.setdefault(g, {}).setdefault(m, []).append((y, len(a), i))
    return {
        "source": "archived MP4, pre-action frames",
        "thresholds": thresholds,
        "calibration": {"official_dev_successes": len(dev), "max_success_alerts": budget},
        "groups": {g: {m: summarize(rows) for m, rows in methods.items()} for g, methods in groups.items()},
    }


def replay(path, dev_only):
    result = analyze(load(path, dev_only))
    result["signals_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", type=Path, default=DATA / "archive.npz")
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--check", action="store_true", help="Require exact equality with the shipped summary")
    args = parser.parse_args()
    report = replay(args.signals, args.dev_only)
    if args.check:
        if report != json.loads((DATA / "archive.json").read_text()):
            raise SystemExit("archive replay differs")
        print("Verified all archived summary fields.")
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))

"""Would 20 previous translation commands identify the same stalls as 21 camera frames?"""

import argparse
import gzip
import hashlib
import json
from zipfile import ZipFile

import numpy as np

from .replay import THRESHOLD, alarm, cutoff, load, summarize
from .score import RESULTS, check, read_csv


def streams(trace):
    """At step t, the current image can be seen, but action[t] has not been generated."""
    n = len(trace)
    warm = -1000.0
    motion = np.full(n, warm)
    commands = np.asarray([f["action"][:3] for f in trace])
    norms = np.linalg.norm(commands, axis=1)
    # A fixed summation order avoids changing a strict threshold at a numeric tie.
    for t in range(20, n):
        motion[t] = -sum(norms[t - 20 : t]) / 20
    return {
        "rgb": np.array([warm if f["score"] is None else -f["score"] for f in trace]),
        "command": motion,
        "clock": np.arange(n),
    }


def trials(results, split):
    check(results, split)
    rows = []
    with ZipFile(results / f"{split}.zip") as bundle:
        for r in read_csv(results / f"{split}.csv"):
            key = f"t{r['task']:02d}-s{r['state']:02d}/greedy.json.gz"
            raw = bundle.read(key)
            if hashlib.sha256(raw).hexdigest() != r["greedy_sha256"]:
                raise ValueError(f"unexpected greedy trace {key}")
            trace = json.loads(gzip.decompress(raw))["result"]["trace"]
            scores = streams(trace)
            i = alarm(scores["rgb"], -THRESHOLD)
            if (i if i is not None else -1) != r["first"] or len(trace) != r["greedy_steps"]:
                raise ValueError("alert / ledger disagreement")
            excursion = None
            if i is not None:
                window = np.asarray([row["eef"] for row in trace[i - 20 : i + 1]])
                excursion = 1000 * np.linalg.norm(window - window[0], axis=1).max()
            rows.append((bool(r["greedy"]), scores, excursion))
    return rows


def fit(dev):
    positive = [s for ok, s, _ in dev if ok]
    budget = sum(alarm(s["rgb"], -THRESHOLD) is not None for s in positive)
    return {
        "rgb": -THRESHOLD,
        **{m: cutoff([max(s[m]) for s in positive], budget) for m in ("clock", "command")},
    }


def evaluate(rows, thresholds):
    series = {m: [(ok, len(s[m]), alarm(s[m], th)) for ok, s, _ in rows] for m, th in thresholds.items()}
    overlap = {}
    for outcome, label in [(True, "success"), (False, "failure")]:
        both, rgb, command, neither = 0, 0, 0, 0
        for (ok, _, t_rgb), (_, _, t_cmd) in zip(series["rgb"], series["command"], strict=True):
            if ok != outcome:
                continue
            if t_rgb is not None and t_cmd is not None:
                both += 1
            elif t_rgb is not None:
                rgb += 1
            elif t_cmd is not None:
                command += 1
            else:
                neither += 1
        overlap[label] = dict(both=both, rgb_only=rgb, command_only=command, neither=neither)
    distances = [mm for _, _, mm in rows if mm is not None]
    return dict(
        methods={k: summarize(v) for k, v in series.items()},
        overlap=overlap,
        first_rgb_alarm_max_eef_excursion_mm={
            "n": len(distances),
            "median": round(float(np.median(distances)), 5) if distances else None,
            "p90": round(float(np.percentile(distances, 90)), 5) if distances else None,
        },
    )


def historical_agreement(history, ledger):
    """Nominal task/state matches only. Reset, rendering and inference may all differ."""
    success = {"both": 0, "archived_only": 0, "fresh_only": 0, "neither": 0}
    alerts = dict(success)
    for row in ledger:
        old_ok, signals = history["official", row["task"], row["state"]]
        old_alert = bool((signals[20:, 0] < THRESHOLD).any())
        for counts, old, new in (
            (success, old_ok, row["greedy"]),
            (alerts, old_alert, row["first"] >= 0),
        ):
            counts[("neither", "fresh_only", "archived_only", "both")[2 * int(old) + int(new)]] += 1
    return dict(n=len(ledger), success=success, rgb_alert=alerts)


def analyze(folder):
    dev = trials(folder, "dev")
    thresholds = fit(dev)
    history = load(RESULTS / "archive.npz")
    return {
        "thresholds": dict(
            rgb_below=-thresholds["rgb"],
            command_mean_norm_below=-thresholds["command"],
            clock_above=thresholds["clock"],
        ),
        "dev": evaluate(dev, thresholds),
        "test": evaluate(trials(folder, "test"), thresholds),
        "nominal_archive_comparison": {
            split: historical_agreement(history, read_csv(folder / f"{split}.csv")) for split in ("dev", "test")
        },
    }


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = analyze(args.results)
    if args.check:
        if report != json.loads((args.results / "sensors.json").read_text()):
            raise SystemExit("fresh sensor comparison differs")
        print("Verified alert baselines, overlap and measured motion.")
    else:
        print(json.dumps(report, allow_nan=False, indent=2, sort_keys=True))

"""Score full paired grids. Release check needs only the Python standard library."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from . import METHODS

RESULTS = Path(__file__).with_name("results")


def exact(rescued, harmed):
    """Two-sided exact McNemar test conditional on the number of discordant starts."""
    n = rescued + harmed
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(rescued, harmed) + 1)) / 2**n)


def paired(pairs):
    if not pairs:
        raise ValueError("empty set of pairs")
    n = len(pairs)
    rescued = sum(not a and b for a, b in pairs)
    harmed = sum(a and not b for a, b in pairs)
    both = sum(a and b for a, b in pairs)
    return dict(
        n=n,
        control=both + harmed,
        intervention=both + rescued,
        both_success=both,
        both_fail=n - both - harmed - rescued,
        rescued=rescued,
        harmed=harmed,
        delta_pp=round(100 * (rescued - harmed) / n, 6),
        exact_p=exact(rescued, harmed),
    )


def compare_traces(base, alt):
    """Before the first *action* difference, a different image is an invalid pair."""
    if alt.get("shared"):
        return None
    for i, (a, b) in enumerate(zip(base["trace"], alt["trace"], strict=False)):
        if a["rgb"] != b["rgb"] or a["eef"] != b["eef"]:
            raise ValueError(f"non-identical trajectories before action divergence, step {i}")
        if a["action"] != b["action"]:
            if not b["pulse"] and alt["method"] != "sham":
                raise ValueError("first action difference outside intervention")
            return i
    if base["success"] != alt["success"] or base["steps"] != alt["steps"]:
        raise ValueError("same decisions, inconsistent outcome")
    return None


def checked_grid(rows, split):
    states = {"dev": range(10), "test": range(10, 50)}[split]
    expected = [(t, s) for t in range(10) for s in states]
    if [(r["task"], r["state"]) for r in rows] != expected:
        raise ValueError(f"{split}: repeated, missing, or out-of-order trial")


def verify_commands(trace, grid):
    """Independently map every seven-token decision back to a simulator command."""
    if not trace:
        return
    import numpy as np

    from .decoder import FIRST_ID

    tokens = np.asarray([step["tokens"] for step in trace])
    decoded = grid[np.arange(7), tokens - FIRST_ID]
    decoded[:, 6] = -np.sign(2 * decoded[:, 6] - 1)
    observed = np.asarray([step["action"] for step in trace])
    if not np.allclose(decoded, observed, atol=1e-10, rtol=0):
        raise ValueError("token / command inconsistency")


def collect(folder):
    """Validate the raw simulator traces and reduce to a compact, auditable episode ledger."""
    from .decoder import action_grid, verify_pulse
    from .libero import PINS
    from .mechanism import first_difference
    from .rollout import verify_window
    from .study import GRID_SHA256, grid_digest, keys, load_result

    manifest = json.loads((folder / "manifest.json").read_text())
    split = manifest["split"]
    if manifest["methods"] != list(METHODS):
        raise ValueError("different intervention set")
    rows, jobs = [], []
    table = action_grid(PINS["action"])
    for task, state in keys(split):
        directory = folder / f"t{task:02d}-s{state:02d}"
        job = json.loads(gzip.decompress((directory / "greedy.json.gz").read_bytes()))["job"]
        if (job["split"], job["task"], job["state"]) != (split, task, state):
            raise ValueError("trial outside declared grid")
        jobs.append(job)
        row = dict(task=task, state=state, initial=job["initial_sha256"])
        base = mask = None
        for method in METHODS:
            path = directory / f"{method}.json.gz"
            run = load_result(path, job, method, base)
            verify_commands(run["trace"], table)
            if base is None:
                base = run
                verify_window(base)
                if any(f["intervention"] for f in run["trace"]):
                    raise ValueError("unexpected greedy intervention")
                row["first"] = base["first"] if base["first"] is not None else -1
                row["monitor_us"] = median(f["monitor_us"] for f in run["trace"])
                row["policy_us"] = median(f["policy_us"] for f in run["trace"])
            else:
                first = compare_traces(base, run)
                row[method + "_diverged"] = first if first is not None else -1
                edits = 0
                for frame in run["trace"]:
                    if method in ("mass", "mask") and frame["pulse"]:
                        verify_pulse(PINS["action"], method, frame["intervention"], frame["tokens"])
                    elif frame["intervention"]:
                        raise ValueError("unexpected logits outside gated decoding")
                    changes = [x for x in frame["intervention"] if x["selected"] != x["greedy"]]
                    if len(changes) > 1 or (changes and (not frame["pulse"] or method in ("crop", "sham"))):
                        raise ValueError("unexpected token change")
                    for change in changes:
                        axis = change["axis"]
                        if axis not in (0, 1, 2) or change["selected"] != frame["tokens"][axis]:
                            raise ValueError("incorrect token audit")
                    edits += len(changes)
                row[method + "_edits"] = edits
            row[method] = int(run["success"])
            row[method + "_steps"] = run["steps"]
            row[method + "_calls"] = run["calls"]
            row[method + "_active"] = sum(bool(f["pulse"]) for f in run["trace"])
            row[method + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            if method == "mask":
                mask = run
            if method == "mass":
                row["fork_step"], row["fork_reason"] = first_difference(mask, run)
        rows.append(row)
    if grid_digest(jobs) != GRID_SHA256[split] or manifest["grid_sha256"] != GRID_SHA256[split]:
        raise ValueError("task instructions or canonical states changed")
    return rows, manifest


def report(rows, split):
    checked_grid(rows, split)
    if len({r["initial"] for r in rows}) != len(rows):
        # Initial states across language tasks may legitimately coincide. Require within-task uniqueness.
        for t in range(10):
            fingerprints = [r["initial"] for r in rows if r["task"] == t]
            if len(set(fingerprints)) != len(fingerprints):
                raise ValueError("repeated initial state within task")
    for r in rows:
        first = r["first"]
        fork, reason = r["fork_step"], r["fork_reason"]
        if reason not in (
            "no_alarm",
            "same_actions",
            "weak_support",
            "ambiguous_sign",
            "opposite_sign",
            "different_size",
            "unmatched",
        ) or (reason == "no_alarm") != (first == -1):
            raise ValueError("invalid mask/mass comparison")
        if reason in ("no_alarm", "same_actions"):
            if fork != -1 or (r["mask"], r["mask_steps"]) != (r["mass"], r["mass_steps"]):
                raise ValueError("inconsistent identical branches")
        elif not first <= fork < min(r["mask_steps"], r["mass_steps"]):
            raise ValueError("unexpected mask/mass difference")
        for m in METHODS:
            ok, steps, calls = r[m], r[m + "_steps"], r[m + "_calls"]
            if ok not in (0, 1) or not 1 <= steps <= 220 or (not ok and steps != 220):
                raise ValueError("invalid termination")
            if first != -1 and not 20 <= first < steps:
                raise ValueError("invalid first alarm")
            if calls != (steps if m == "greedy" else (0 if first == -1 else steps - first)):
                raise ValueError("invalid call accounting")
            if not 0 <= r[m + "_active"] <= 15 or (first < 0) != (r[m + "_active"] == 0):
                raise ValueError("invalid intervention duration")
            if m == "greedy":
                continue
            div = r[m + "_diverged"]
            if div == -1:
                if (ok, steps) != (r["greedy"], r["greedy_steps"]):
                    raise ValueError("identical actions with different outcomes")
            elif first < 0 or not first <= div < min(steps, r["greedy_steps"]):
                raise ValueError("invalid divergence")
            if not 0 <= r[m + "_edits"] <= r[m + "_active"] or (m in ("crop", "sham") and r[m + "_edits"]):
                raise ValueError("invalid edit counts")
    triggered = [r for r in rows if r["first"] >= 0]
    summary = dict(
        split=split,
        n=len(rows),
        baseline=sum(r["greedy"] for r in rows),
        triggered=len(triggered),
        alerts_on_success=sum(r["greedy"] for r in triggered),
        alerts_on_failure=sum(1 - r["greedy"] for r in triggered),
        median_first=median(r["first"] for r in triggered) if triggered else None,
        median_episode_monitor_us=median(r["monitor_us"] for r in rows),
        median_episode_policy_us=median(r["policy_us"] for r in rows),
    )
    summary["executed_calls"] = {m: sum(r[m + "_calls"] for r in rows) for m in METHODS}
    summary["policy_steps"] = {m: sum(r[m + "_steps"] for r in rows) for m in METHODS}
    summary["mask_mass_forks"] = {}
    for reason in sorted({r["fork_reason"] for r in triggered}):
        group = [r for r in triggered if r["fork_reason"] == reason]
        summary["mask_mass_forks"][reason] = dict(
            n=len(group),
            mass_only=sum(r["mass"] > r["mask"] for r in group),
            mask_only=sum(r["mask"] > r["mass"] for r in group),
            both_success=sum(r["mass"] and r["mask"] for r in group),
        )
    summary["comparisons"] = {}
    for m, control in [
        ("mass", "greedy"),
        ("mask", "greedy"),
        ("crop", "greedy"),
        ("sham", "greedy"),
        ("mass", "mask"),
        ("mass", "crop"),
    ]:
        comparisons = paired([(r[control], r[m]) for r in rows])
        comparisons["task_deltas"] = [sum(r[m] - r[control] for r in rows if r["task"] == t) for t in range(10)]
        gains = comparisons["task_deltas"]
        leave_one_out = [round(100 * (sum(gains) - gain) / (len(rows) * 0.9), 6) for gain in gains]
        comparisons["leave_one_task_out_pp"] = [min(leave_one_out), max(leave_one_out)]
        summary["comparisons"][m + "_vs_" + control] = comparisons
    for m in METHODS[1:]:
        summary[m] = dict(
            changed_trajectories=sum(r[m + "_diverged"] >= 0 for r in rows),
            active_decisions=sum(r[m + "_active"] for r in rows),
            direct_edits=sum(r[m + "_edits"] for r in rows),
        )
    return summary


def read_csv(path):
    def parse(k, x):
        if k.endswith("_sha256") or k in ("initial", "fork_reason"):
            return x
        return float(x) if k.endswith("_us") else int(x)

    with path.open(newline="") as f:
        return [{k: parse(k, x) for k, x in r.items()} for r in csv.DictReader(f)]


def publish(raw, dest):
    rows, spec = collect(raw)
    split = spec["split"]
    summary = report(rows, split)
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"{split}.csv"
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    payload = dict(manifest=spec, ledger_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), summary=summary)
    with (dest / f"{split}.json").open("x") as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return summary


def check(dest, split):
    path = dest / f"{split}.csv"
    saved = json.loads((dest / f"{split}.json").read_text())
    computed = report(read_csv(path), split)
    if (
        saved["ledger_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        or saved["summary"] != computed
        or saved["manifest"]["split"] != split
    ):
        raise ValueError("summary or ledger mismatch")
    return computed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--collect", type=Path, help="Reduce a full raw run into a new ledger instead of checking one")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()
    print(json.dumps(publish(args.collect, args.results) if args.collect else check(args.results, args.split), indent=2))

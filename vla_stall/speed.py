"""Audit the accelerated rollouts and summarize synchronized on-policy timings."""

import argparse
import gzip
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZipInfo

from .graph import ENGINES
from .libero import digest
from .probe import case
from .runtime import PANEL, check_episode, reference, spec
from .score import RESULTS, check, read_csv


def describe(values):
    if not values:
        return {"n": 0}
    asc = sorted(values)
    return dict(
        n=len(asc),
        sum_us=sum(asc),
        median_us=median(asc),
        p95_us=asc[math.ceil(0.95 * len(asc)) - 1],
        mean_us=round(sum(asc) / len(asc), 3),
    )


def compare(control, graph):
    if len(control) != len(graph):
        raise ValueError("timings must be paired")
    if not graph:
        return {"n": 0}
    return dict(
        n=len(graph),
        speedup=round(sum(control) / sum(graph), 5),
        reduction_percent=round(100 * (1 - sum(graph) / sum(control)), 4),
        graph_faster=sum(b < a for a, b in zip(control, graph, strict=True)),
    )


def summarize(rows):
    paired = defaultdict(list)
    by_task = defaultdict(lambda: defaultdict(list))
    separate = []
    startup = []
    checked = steps = 0
    for job, r in rows:
        if r["startup_us"] is not None:
            startup.append(r["startup_us"])
        steps += r["steps"]
        times = r["times_us"]
        if "reference" in times:
            checked += 1
            for name, series in times.items():
                paired[name].extend(series)
                by_task[job["task"]][name].extend(series)
        else:
            separate.extend(times["graph"])
    ordinary = [i for i, t in enumerate(paired["direct"]) if t is not None]
    fallback = [i for i, t in enumerate(paired["direct"]) if t is None]
    task_ratios = {str(k): compare(g["reference"], g["graph"]) for k, g in sorted(by_task.items())}

    def subset(indices, methods):
        times = {k: [paired[k][i] for i in indices] for k in methods}
        return dict(
            latency={k: describe(v) for k, v in times.items()},
            vs_graph={k: compare(v, times["graph"]) for k, v in times.items() if k != "graph"},
        )

    return dict(
        matched_starts=len(rows),
        matched_steps=steps,
        matched_action_tokens=7 * steps,
        paired_starts=checked,
        paired_all=subset(range(len(paired["graph"])), ENGINES),
        paired_ordinary=subset(ordinary, (*ENGINES, "direct")),
        paired_intervention_window=subset(fallback, ENGINES),
        paired_reference_by_task=task_ratios,
        graph_outside_panel=describe(separate),
        first_graph_call=describe(startup),
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for _, r in rows),
    )


def audit(results, split, path):
    primary = check(results, split)
    ledger = read_csv(results / f"{split}.csv")
    names = ["manifest.json", *[case(r) + ".json.gz" for r in ledger]]
    records = []
    outside = {"ordinary": [], "intervention_window": []}
    with ZipFile(path) as speed, ZipFile(results / f"{split}.zip") as source:
        if speed.namelist() != names or json.loads(speed.read(names[0])) != spec(results, split):
            raise ValueError("wrong timing inputs or grid")
        for row, name in zip(ledger, names[1:], strict=True):
            job, original = reference(source, row)
            if (job["task"], job["state"], job["split"]) != (row["task"], row["state"], split):
                raise ValueError("incorrect reference")
            record = json.loads(gzip.decompress(speed.read(name)))
            check_episode(record, job, original)
            r = record["result"]
            if "reference" not in r["times_us"]:
                for elapsed, frame in zip(r["times_us"]["graph"], original["trace"], strict=True):
                    outside["intervention_window" if frame["pulse"] else "ordinary"].append(elapsed)
            if job["state"] == PANEL[split][0] and not r["startup_us"]:
                raise ValueError("missing start-up measurement")
            records.append((job, r))
    report = summarize(records)
    report["outside_by_gate"] = {k: describe(v) for k, v in outside.items()}
    paired_active = report["paired_intervention_window"]["latency"]["graph"]["n"]
    if paired_active + len(outside["intervention_window"]) != primary["mass"]["active_decisions"]:
        raise ValueError("different intervention coverage")
    if report["matched_steps"] != primary["policy_steps"]["mass"] or report["paired_starts"] != 10 * len(PANEL[split]):
        raise ValueError("timing coverage mismatch")
    return dict(source_sha256=digest(path), summary=report)


def pack(out, results, split):
    target = results / f"speed-{split}.zip"
    path = results / f"speed-{split}.json"
    if target.exists() or path.exists():
        raise FileExistsError(target)
    tmp = target.with_suffix(f".{os.getpid()}.part")
    try:
        with ZipFile(tmp, "x") as bundle:
            for p in [out / "manifest.json", *sorted(out.glob("t*.json.gz"))]:
                bundle.writestr(ZipInfo(p.name), p.read_bytes())
        info = audit(results, split, tmp)
        os.link(tmp, target)
        with path.open("x") as f:
            json.dump(info, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    finally:
        tmp.unlink(missing_ok=True)
    return info["summary"]


def verify(results, split):
    info = audit(results, split, results / f"speed-{split}.zip")
    if info != json.loads((results / f"speed-{split}.json").read_text()):
        raise ValueError("timing summary differs from measurements")
    return info["summary"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--pack", type=Path, help="seal timing records without overwriting an existing release")
    args = p.parse_args()
    summary = pack(args.pack, args.results, args.split) if args.pack else verify(args.results, args.split)
    print(json.dumps(summary, indent=2, allow_nan=False))

"""Run, package, or check the single-edit experiment using a frozen five-arm release."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from zipfile import Path as ZipPath
from zipfile import ZipFile, ZipInfo

from .libero import digest, initial_states, setup, simulator
from .once import VARIANTS, OncePolicy, inspect
from .rollout import run
from .score import RESULTS, check, paired, read_csv
from .study import LAB, load_result, manifest, metadata, open_run, save_movie, save_result, verify_grid


def spec(results, split):
    root = Path(__file__).parent
    primary = json.loads((results / f"{split}.json").read_text())
    return dict(
        reference=primary["manifest"],
        ledger_sha256=primary["ledger_sha256"],
        sources={f: digest(root / f) for f in ("once.py", "probe.py")},
        variants=list(VARIANTS),
    )


def case(row):
    return f"t{row['task']:02d}-s{row['state']:02d}"


def reference(source, row):
    """Only supply the greedy prefix to run(). Other traces are used after rollout for validation."""
    parent = source / case(row)
    traces = {}
    for method in ("greedy", "mass"):
        path = parent / f"{method}.json.gz"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row[method + "_sha256"]:
            raise ValueError("wrong reference recording")
        if method == "greedy":
            job = json.loads(gzip.decompress(raw))["job"]
        traces[method] = load_result(path, job, method, traces.get("greedy"))
    return job, traces["greedy"], traces["mass"]


def run_probe(out, results, split, lab):
    check(results, split)
    suite = setup(lab)
    verify_grid(suite, split)
    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    config = spec(results, split)
    if manifest(split) != config["reference"]:
        raise ValueError("run alongside the exact original environment")
    open_run(out, config)
    policy = OncePolicy(lab / "checkpoint")
    with ZipFile(results / f"{split}.zip") as bundle:
        source = ZipPath(bundle)
        for row in read_csv(results / f"{split}.csv"):
            if row["first"] < 0:
                continue
            job, greedy, original = reference(source, row)
            task = suite.get_task(row["task"])
            init = initial_states(task)[row["state"]]
            if job != metadata(split, row["task"], row["state"], init, task.language):
                raise ValueError("initial state or task differs")
            folder = out / case(row)
            folder.mkdir(exist_ok=True)
            for variant in VARIANTS:
                path = folder / f"{variant}.json.gz"
                key = dict(job, variant=variant)
                if path.exists():
                    result = load_result(path, key, "mass", greedy)
                    inspect(greedy, original, result, variant)
                    if digest(folder / f"{variant}.mp4") != result["movie_sha256"]:
                        raise ValueError("wrong video file")
                    continue
                policy.begin(task.language, variant)
                with simulator(task, init) as world:
                    result, images = run(world, policy, "mass", greedy)
                report = inspect(greedy, original, result, variant)
                result["movie_sha256"] = save_movie(folder, variant, images)
                save_result(path, key, result)
                print(case(row), variant, "first proposal", report["step"], "steps", result["steps"], flush=True)


def members(rows):
    yield "manifest.json"
    for row in rows:
        if row["first"] >= 0:
            for v in VARIANTS:
                yield f"{case(row)}/{v}.json.gz"


def summarize(rows):
    pairs = [("single", "greedy"), ("reverse", "greedy"), ("single", "mass"), ("single", "reverse")]
    groups = {
        "all": rows,
        "early": [r for r in rows if r["first"] == 20],
        "later": [r for r in rows if r["first"] > 20],
    }
    comparisons = {
        name: {f"{a}_vs_{b}": paired([(r[b], r[a]) for r in part]) for a, b in pairs}
        for name, part in groups.items()
        if part
    }
    edits = [r["pair"] for r in rows if r["pair"]]
    return dict(
        comparisons=comparisons,
        starts=len(rows),
        alarmed=sum(r["first"] >= 0 for r in rows),
        edited_per_arm=len(edits),
        no_opposite_match=sum(r["step"] >= 0 and not r["pair"] for r in rows),
        max_mismatch_bins=max((e["mismatch_bins"] for e in edits), default=None),
        executed_calls={v: sum(r[v + "_calls"] for r in rows) for v in VARIANTS},
        policy_steps={v: sum(r[v + "_steps"] for r in rows) for v in VARIANTS},
    )


def audit(results, split, archive):
    check(results, split)
    ledger = read_csv(results / f"{split}.csv")
    config = spec(results, split)
    records = []
    with ZipFile(results / f"{split}.zip") as source, ZipFile(archive) as sub:
        if sub.namelist() != list(members(ledger)) or json.loads(sub.read("manifest.json")) != config:
            raise ValueError("missing, extra, or mismatched probes")
        for row in ledger:
            item = {k: row[k] for k in ("task", "state", "first", "greedy", "mass")}
            if row["first"] < 0:
                item.update(step=-1, pair=None)
                for v in VARIANTS:
                    item.update({v: row["greedy"], v + "_steps": row["greedy_steps"], v + "_calls": 0})
            else:
                job, greedy, original = reference(ZipPath(source), row)
                interventions = []
                for v in VARIANTS:
                    path = ZipPath(sub) / case(row) / f"{v}.json.gz"
                    result = load_result(path, dict(job, variant=v), "mass", greedy)
                    interventions.append(inspect(greedy, original, result, v))
                    item.update(
                        {v: int(result["success"]), v + "_steps": result["steps"], v + "_calls": result["calls"]}
                    )
                if interventions[0] != interventions[1]:
                    raise ValueError("different histories or proposed tokens")
                item.update(interventions[0])
            records.append(item)
    return dict(
        source_sha256=digest(archive),
        summary=summarize(records),
        triggered=[r for r in records if r["first"] >= 0],
    )


def pack(out, results, split):
    """Only the two suffixes for each alarm need additional records."""
    archive = results / f"once-{split}.zip"
    path = results / f"once-{split}.json"
    tmp = archive.with_suffix(f".{os.getpid()}.part")
    if path.exists() or archive.exists():
        raise FileExistsError(archive)
    try:
        with ZipFile(tmp, "x") as bundle:
            for name in members(read_csv(results / f"{split}.csv")):
                bundle.writestr(ZipInfo(name), (out / name).read_bytes())
        report = audit(results, split, tmp)
        os.link(tmp, archive)
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    finally:
        tmp.unlink(missing_ok=True)
    return report["summary"]


def verify(results, split):
    found = audit(results, split, results / f"once-{split}.zip")
    if found != json.loads((results / f"once-{split}.json").read_text()):
        raise ValueError("signed intervention summary does not match traces")
    return found["summary"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--lab", type=Path, default=LAB)
    choices = p.add_mutually_exclusive_group()
    choices.add_argument("--run", type=Path, help="execute signed interventions in a new or resumed run directory")
    choices.add_argument("--pack", type=Path, help="release a complete signed run")
    args = p.parse_args()
    if args.run:
        run_probe(args.run, args.results, args.split, args.lab)
    elif args.pack:
        print(json.dumps(pack(args.pack, args.results, args.split), indent=2))
    else:
        print(json.dumps(verify(args.results, args.split), indent=2))


if __name__ == "__main__":
    main()

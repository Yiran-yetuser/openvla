"""Post-hoc diagnosis only. Cross the first different seven-axis action with the continuation policy."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import Path as ZipPath
from zipfile import ZipFile, ZipInfo

from .decoder import action_grid, verify_pulse
from .libero import PINS, Policy, digest, initial_states, setup, simulator
from .mechanism import first_difference
from .monitor import Monitor, PulseGate
from .probe import case
from .rollout import HORIZON, check_output
from .score import RESULTS, check, compare_traces, read_csv, verify_commands
from .study import LAB, load_result, manifest, metadata, open_run, save_result, verify_grid

# A = stationary-band mask, B = directional mass. The first letter includes the whole fork action.
SWITCHES = {"AB": ("mask", "mass"), "BA": ("mass", "mask")}


def run(world, policy, source, t, target):
    """Replay *actions* through t. Continue from the next observation with the same live gate."""
    if source["method"] == target or not 20 <= t < source["steps"]:
        raise ValueError("invalid crossover")
    monitor, gate = Monitor(), PulseGate()
    suffix = []
    for i in range(HORIZON):
        rgb, eef = world.observe()
        start = perf_counter()
        score = monitor.update(rgb)
        pulse = gate.count if gate.advance(score) else 0
        monitor_us = round((perf_counter() - start) * 1e6)
        fingerprint = hashlib.sha256(rgb.tobytes()).hexdigest()
        if i <= t:
            f = source["trace"][i]
            if (fingerprint, eef, score, pulse) != (f["rgb"], f["eef"], f["score"], f["pulse"]):
                raise ValueError("different reconstructed crossover prefix")
        else:
            start = perf_counter()
            prediction = policy(rgb, target, pulse)
            f = dict(
                prediction,
                rgb=fingerprint,
                eef=eef,
                score=score,
                pulse=pulse,
                monitor_us=monitor_us,
                policy_us=round((perf_counter() - start) * 1e6),
            )
            check_output(f)
            suffix.append(f)
        done = world.step(f["action"])
        if i <= t and bool(done) != (source["success"] and i == source["steps"] - 1):
            raise ValueError("different terminal flag in replay")
        if done:
            break
    return dict(
        first=source["method"],
        target=target,
        switch_after=t,
        steps=i + 1,
        success=bool(done),
        calls=len(suffix),
        suffix=suffix,
    )


def inspect(source, t, target, result):
    n, success = result["steps"], result["success"]
    suffix = result["suffix"]
    if (
        (result["first"], result["target"], result["switch_after"]) != (source["method"], target, t)
        or not (20 <= t < source["steps"] and t < n <= HORIZON)
        or type(success) is not bool
        or (not success and n != HORIZON)
        or not n - t - 1 == len(suffix) == result["calls"]
    ):
        raise ValueError("invalid crossover record")
    full = source["trace"][: t + 1] + suffix
    gate = PulseGate()
    for i, f in enumerate(full):
        pulse = gate.count if gate.advance(f["score"]) else 0
        if f["pulse"] != pulse:
            raise ValueError("gate improperly restarted")
        if i > t:
            check_output(f)
            if f["score"] is None:
                raise ValueError("missing motion score")
            if pulse:
                verify_pulse(PINS["action"], target, f["intervention"], f["tokens"])
            elif f["intervention"]:
                raise ValueError("decoder active outside pulse")
    verify_commands(suffix, action_grid(PINS["action"]))
    divergence = compare_traces(source, dict(method=target, success=success, steps=n, trace=full))
    return dict(success=int(success), steps=n, calls=len(suffix), next_change=divergence)


def spec(results, split):
    primary = json.loads((results / f"{split}.json").read_text())
    base = Path(__file__).parent
    return dict(
        reference=primary["manifest"],
        ledger_sha256=primary["ledger_sha256"],
        sources={f: digest(base / f) for f in ("crossover.py", "mechanism.py")},
    )


def forks(results, split):
    check(results, split)
    with ZipFile(results / f"{split}.zip") as main:
        src = ZipPath(main)
        for row in read_csv(results / f"{split}.csv"):
            if row["first"] < 0:
                continue
            logs = {}
            for m in ("greedy", "mask", "mass"):
                path = src / case(row) / f"{m}.json.gz"
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != row[m + "_sha256"]:
                    raise ValueError("different branch recording")
                if m == "greedy":
                    job = json.loads(gzip.decompress(raw))["job"]
                logs[m] = load_result(path, job, m, logs.get("greedy"))
                if (logs[m]["success"], logs[m]["steps"]) != (row[m], row[m + "_steps"]):
                    raise ValueError("different branch outcome")
            t, reason = first_difference(logs["mask"], logs["mass"])
            if (t, reason) != (row["fork_step"], row["fork_reason"]):
                raise ValueError("different fork index")
            if t >= 0:
                yield row, job, logs


def execute(out, results, split, lab):
    suite = setup(lab)
    verify_grid(suite, split)
    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    config = spec(results, split)
    if config["reference"] != manifest(split):
        raise ValueError("different crossover environment")
    open_run(out, config)
    policy = Policy(lab / "checkpoint")
    for row, job, logs in forks(results, split):
        task = suite.get_task(row["task"])
        init = initial_states(task)[row["state"]]
        if job != metadata(split, row["task"], row["state"], init, task.language):
            raise ValueError("different crossover inputs")
        policy.instruction = task.language
        folder = out / case(row)
        folder.mkdir(exist_ok=True)
        t = row["fork_step"]
        for variant, (prior, after) in SWITCHES.items():
            path = folder / f"{variant}.json.gz"
            ident = dict(job, variant=variant)
            if path.exists():
                read(path, ident, logs[prior], t, after)
                continue
            with simulator(task, init) as world:
                result = run(world, policy, logs[prior], t, after)
            inspect(logs[prior], t, after, result)
            save_result(path, ident, result)
            print(case(row), variant, "calls", result["calls"], flush=True)


def read(path, ident, source, t, target):
    r = json.loads(gzip.decompress(path.read_bytes()))
    if r["job"] != ident:
        raise ValueError("different crossover identity")
    return inspect(source, t, target, r["result"])


def classify(aa, ab, ba, bb):
    if aa == ab == ba == bb:
        return "unchanged"
    if aa == ab and ba == bb:
        return "first"
    if aa == ba and ab == bb:
        return "continuation"
    return "interaction"


def summarize(rows):
    aa, ab, ba, bb = [sum(r[v] for r in rows) for v in ("AA", "AB", "BA", "BB")]
    first = [aa - ba, ab - bb]
    later = [aa - ab, ba - bb]
    return dict(
        n=len(rows),
        success=dict(AA=aa, AB=ab, BA=ba, BB=bb),
        first_difference=first,
        continuation_difference=later,
        first_mean=sum(first) / 2,
        continuation_mean=sum(later) / 2,
        pattern={k: sum(r["pattern"] == k for r in rows) for k in ("unchanged", "first", "continuation", "interaction")},
        executed_calls=sum(r[v + "_calls"] for r in rows for v in SWITCHES),
    )


def audit(results, split, path):
    rows = []
    with ZipFile(path) as bundle:
        if json.loads(bundle.read("manifest.json")) != spec(results, split):
            raise ValueError("unexpected crossover reference or sources")
        expected = ["manifest.json"]
        src = ZipPath(bundle)
        for row, job, logs in forks(results, split):
            entry = {k: row[k] for k in ("task", "state", "fork_reason", "fork_step")}
            entry.update(AA=row["mask"], BB=row["mass"], AA_steps=row["mask_steps"], BB_steps=row["mass_steps"])
            for variant, (prior, after) in SWITCHES.items():
                member = f"{case(row)}/{variant}.json.gz"
                expected.append(member)
                alt = read(src / member, dict(job, variant=variant), logs[prior], row["fork_step"], after)
                entry[variant] = alt.pop("success")
                entry.update({variant + "_" + k: v for k, v in alt.items()})
            entry["pattern"] = classify(entry["AA"], entry["AB"], entry["BA"], entry["BB"])
            rows.append(entry)
        if [p.filename for p in bundle.infolist()] != expected:
            raise ValueError("missing, duplicate or extra crossover record")
    groups = sorted({r["fork_reason"] for r in rows})
    return dict(
        source_sha256=digest(path),
        summary=summarize(rows),
        by_reason={g: summarize([r for r in rows if r["fork_reason"] == g]) for g in groups},
        rows=rows,
    )


def pack(out, results, split):
    archive = results / f"crossover-{split}.zip"
    path = results / f"crossover-{split}.json"
    tmp = archive.with_suffix(f".{os.getpid()}.part")
    if path.exists() or archive.exists():
        raise FileExistsError(archive)
    try:
        with ZipFile(tmp, "x") as bundle:
            for p in [out / "manifest.json", *sorted(out.glob("t*/*.json.gz"))]:
                bundle.writestr(ZipInfo(p.relative_to(out).as_posix()), p.read_bytes())
        report = audit(results, split, tmp)
        os.link(tmp, archive)
        with path.open("x") as f:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    finally:
        tmp.unlink(missing_ok=True)
    return report["summary"]


def verify(results, split):
    report = audit(results, split, results / f"crossover-{split}.zip")
    if report != json.loads((results / f"crossover-{split}.json").read_text()):
        raise ValueError("inconsistent crossover summary")
    return report["summary"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--lab", type=Path, default=LAB)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", type=Path)
    mode.add_argument("--pack", type=Path)
    args = p.parse_args()
    if args.run:
        execute(args.run, args.results, args.split, args.lab)
    else:
        result = pack(args.pack, args.results, args.split) if args.pack else verify(args.results, args.split)
        print(json.dumps(result, indent=2))

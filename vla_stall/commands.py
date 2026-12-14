"""Change only the alarm in the mass controller. Re-run flagged episodes from reset."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import Path as ZipPath
from zipfile import ZipFile, ZipInfo

import numpy as np

from .decoder import action_grid, verify_pulse
from .libero import PINS, Policy, digest, initial_states, setup, simulator
from .monitor import PulseGate
from .probe import case
from .replay import alarm
from .rollout import HORIZON, check_output
from .score import RESULTS, check, compare_traces, paired, read_csv, verify_commands
from .sensors import streams
from .study import LAB, load_result, manifest, metadata, open_run, save_result, verify_grid

# Frozen after the first 100 starts. No evaluation-time calibration or label access.
THRESHOLD = 0.0617198892212355
WINDOW = 20


def previous_motion(history):
    """Only completed actions may enter the score at the next decision."""
    if len(history) < WINDOW:
        return None
    xyz = np.array([row["action"][:3] for row in history[-WINDOW:]])
    return float(sum(np.linalg.norm(xyz, axis=1)) / WINDOW)


def run(world, policy):
    """Compute the online score from this branch, including its own past interventions."""
    gate, trace, first = PulseGate(threshold=THRESHOLD), [], None
    for t in range(HORIZON):
        rgb, eef = world.observe()
        start = perf_counter()
        score = previous_motion(trace)
        pulse = gate.count if gate.advance(score) else 0
        duration = round(1e6 * (perf_counter() - start))
        if pulse and first is None:
            first = t
        start = perf_counter()
        prediction = policy(rgb, "mass", pulse)
        elapsed = round(1e6 * (perf_counter() - start))
        row = dict(
            prediction,
            rgb=hashlib.sha256(rgb.tobytes()).hexdigest(),
            eef=eef,
            score=score,
            pulse=pulse,
            monitor_us=duration,
            policy_us=elapsed,
        )
        check_output(row)
        trace.append(row)
        done = world.step(row["action"])
        if done:
            break
    return dict(method="command", first=first, success=bool(done), steps=len(trace), calls=len(trace), trace=trace)


def inspect(base, result):
    """Independently rebuild the command score and verify every pulse and the fork."""
    trace, n = result["trace"], result["steps"]
    if (
        result["method"] != "command"
        or result.get("shared", False)
        or type(result["success"]) is not bool
        or not (1 <= n <= HORIZON and len(trace) == n == result["calls"])
        or (not result["success"] and n != HORIZON)
    ):
        raise ValueError("invalid command trial")
    for f in trace:
        check_output(f)
    verify_commands(trace, action_grid(PINS["action"]))
    scores = streams(trace)["command"]
    first = alarm(scores, -THRESHOLD)
    if first is None or first != result["first"] or first != alarm(streams(base["trace"])["command"], -THRESHOLD):
        raise ValueError("different command branch point")
    divergence = compare_traces(base, result)
    gate, edits, active = PulseGate(threshold=THRESHOLD), 0, 0
    for t, f in enumerate(trace):
        score = None if t < WINDOW else -float(scores[t])
        pulse = gate.count if gate.advance(score) else 0
        if score != f["score"] or pulse != f["pulse"]:
            raise ValueError("command score or pulse mismatch")
        if pulse:
            verify_pulse(PINS["action"], "mass", f["intervention"], f["tokens"])
            active += 1
        elif f["intervention"]:
            raise ValueError("unexpected command intervention")
        changes = [x for x in f["intervention"] if x["selected"] != x["greedy"]]
        if len(changes) > 1:
            raise ValueError("multiple direct edits in one decision")
        if edits == 0:
            # Before a substitution, every token agrees with the greedy controller.
            # At the first edit the remaining tokens may change autoregressively.
            old = base["trace"][t]["tokens"]
            if changes:
                c = changes[0]
                axis = c["axis"]
                if divergence != t or old[:axis] != f["tokens"][:axis] or old[axis] != c["greedy"]:
                    raise ValueError("first substitution inconsistent with greedy")
            elif f["tokens"] != old or divergence == t:
                raise ValueError("unexplained pre-edit divergence")
        edits += len(changes)
    return dict(
        command=int(result["success"]),
        command_steps=n,
        command_calls=n,
        command_diverged=divergence if divergence is not None else -1,
        command_edits=edits,
        command_active=active,
    )


def spec(results, split):
    primary = json.loads((results / f"{split}.json").read_text())
    root = Path(__file__).parent
    return dict(
        reference=primary["manifest"],
        ledger_sha256=primary["ledger_sha256"],
        sources={f: digest(root / f) for f in ("commands.py", "sensors.py", "replay.py")},
        threshold=THRESHOLD,
        window=WINDOW,
        decoder="mass",
    )


def references(results, split):
    """Greedy histories select the states to regenerate. Untriggered policies coincide."""
    check(results, split)
    with ZipFile(results / f"{split}.zip") as bundle:
        source = ZipPath(bundle)
        for row in read_csv(results / f"{split}.csv"):
            path = source / case(row) / "greedy.json.gz"
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["greedy_sha256"]:
                raise ValueError("unexpected reference trace")
            job = json.loads(gzip.decompress(raw))["job"]
            base = load_result(path, job, "greedy")
            if (
                (job["split"], job["task"], job["state"]) != (split, row["task"], row["state"])
                or (base["success"], base["steps"]) != (row["greedy"], row["greedy_steps"])
                or job["initial_sha256"] != row["initial"]
            ):
                raise ValueError("greedy ledger mismatch")
            t = alarm(streams(base["trace"])["command"], -THRESHOLD)
            yield row, dict(job, variant="command"), base, t


def load_record(path, job):
    record = json.loads(gzip.decompress(path.read_bytes()))
    if record["job"] != job:
        raise ValueError("command trial identity mismatch")
    return record["result"]


def execute(out, results, split, lab):
    suite = setup(lab)
    verify_grid(suite, split)
    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    config = spec(results, split)
    if manifest(split) != config["reference"]:
        raise ValueError("command run must match the primary environment")
    open_run(out, config)
    policy = Policy(lab / "checkpoint")
    for row, job, base, first in references(results, split):
        if first is None:
            continue
        task = suite.get_task(row["task"])
        init = initial_states(task)[row["state"]]
        if job != dict(metadata(split, row["task"], row["state"], init, task.language), variant="command"):
            raise ValueError("initial state or task differs")
        folder = out / case(row)
        folder.mkdir(exist_ok=True)
        path = folder / "command.json.gz"
        if path.exists():
            inspect(base, load_record(path, job))
            continue
        policy.instruction = task.language
        with simulator(task, init) as world:
            result = run(world, policy)
        inspect(base, result)
        save_result(path, job, result)
        print(case(row), "command", "calls", result["calls"], flush=True)


def summarize(rows):
    """Use all starts. Separate detection overlap from paired outcome changes."""

    def outcomes(part):
        if not part:
            return {"n": 0}
        return dict(
            n=len(part),
            command_vs_greedy=paired([(r["greedy"], r["command"]) for r in part]),
            mass_vs_greedy=paired([(r["greedy"], r["mass"]) for r in part]),
            command_vs_mass=paired([(r["mass"], r["command"]) for r in part]),
            direct_edits={k: sum(r[k + "_edits"] for r in part) for k in ("command", "mass")},
        )

    overlap = {}
    for key, rgb, cmd in [
        ("neither", False, False),
        ("rgb_only", True, False),
        ("command_only", False, True),
        ("both", True, True),
    ]:
        overlap[key] = outcomes([r for r in rows if (r["first"] >= 0, r["command_first"] >= 0) == (rgb, cmd)])
    early = [r for r in rows if r["first"] == WINDOW]
    later = [r for r in rows if r["first"] > WINDOW]
    # The policies are identical until t=20. This derived strategy selects either
    # the *entire* mass trajectory or the *entire* greedy trajectory then.
    startup = dict(
        vs_greedy=paired([(r["greedy"], r["mass"] if r["first"] == WINDOW else r["greedy"]) for r in rows]),
        policy_steps=sum(r["mass_steps"] if r["first"] == WINDOW else r["greedy_steps"] for r in rows),
        direct_edits=sum(r["mass_edits"] for r in early),
    )
    return dict(
        all=outcomes(rows),
        overlap=overlap,
        alarmed=sum(r["command_first"] >= 0 for r in rows),
        changed=sum(r["command_diverged"] >= 0 for r in rows),
        active=sum(r["command_active"] for r in rows),
        executed_calls=sum(r["command_calls"] for r in rows),
        policy_steps=sum(r["command_steps"] for r in rows),
        rgb_early=outcomes(early),
        rgb_later=outcomes(later),
        derived_startup=startup,
    )


def audit(results, split, archive):
    records, members = [], ["manifest.json"]
    with ZipFile(archive) as sub:
        # ZipPath may add virtual parent directories to namelist(). Compare real entries only.
        stored = [info.filename for info in sub.infolist()]
        if json.loads(sub.read("manifest.json")) != spec(results, split):
            raise ValueError("different command reference, source or threshold")
        for row, job, base, first in references(results, split):
            item = {
                k: row[k]
                for k in ("task", "state", "first", "greedy", "greedy_steps", "mass", "mass_steps", "mass_edits")
            }
            if first is None:
                item.update(
                    command=row["greedy"],
                    command_steps=row["greedy_steps"],
                    command_calls=0,
                    command_first=-1,
                    command_diverged=-1,
                    command_edits=0,
                    command_active=0,
                )
            else:
                name = f"{case(row)}/command.json.gz"
                members.append(name)
                result = load_record(ZipPath(sub) / name, job)
                item.update(command_first=first, **inspect(base, result))
            records.append(item)
        if stored != members:
            raise ValueError("missing or extra command runs")
    return dict(
        source_sha256=digest(archive),
        summary=summarize(records),
        triggered=[r for r in records if r["command_first"] >= 0],
    )


def pack(out, results, split):
    archive = results / f"commands-{split}.zip"
    path = results / f"commands-{split}.json"
    if path.exists() or archive.exists():
        raise FileExistsError(archive)
    tmp = archive.with_suffix(f".{os.getpid()}.part")
    try:
        with ZipFile(tmp, "x") as bundle:
            for p in [out / "manifest.json", *sorted(out.glob("t*/command.json.gz"))]:
                bundle.writestr(ZipInfo(p.relative_to(out).as_posix()), p.read_bytes())
        report = audit(results, split, tmp)
        os.link(tmp, archive)
        with path.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    finally:
        tmp.unlink(missing_ok=True)
    return report["summary"]


def verify(results, split):
    found = audit(results, split, results / f"commands-{split}.zip")
    if found != json.loads((results / f"commands-{split}.json").read_text()):
        raise ValueError("command summary differs from recorded traces")
    return found["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--lab", type=Path, default=LAB)
    parser.add_argument("--results", type=Path, default=RESULTS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", type=Path, help="run flagged episodes in a new or resumed directory")
    group.add_argument("--pack", type=Path, help="verify traces and create a new result archive")
    args = parser.parse_args()
    if args.run:
        execute(args.run, args.results, args.split, args.lab)
    elif args.pack:
        print(json.dumps(pack(args.pack, args.results, args.split), indent=2))
    else:
        print(json.dumps(verify(args.results, args.split), indent=2))


if __name__ == "__main__":
    main()

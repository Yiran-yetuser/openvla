"""Post-hoc simulator control. Emit one altered coordinate after the greedy seven-token action is complete."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from zipfile import Path as ZipPath
from zipfile import ZipFile, ZipInfo

from . import probe
from .decoder import AxisDecoder, action_grid
from .libero import PINS, Policy, digest, initial_states, setup, simulator
from .once import VARIANTS, changed, signed_pair
from .probe import case
from .rollout import run
from .score import RESULTS, compare_traces, read_csv, verify_commands
from .study import LAB, load_result, manifest, metadata, open_run, save_result, verify_grid


class Observe:
    """Record the exact same proposal as the online decoder, never force the next token."""

    def __init__(self, decoder):
        self.decoder = decoder

    def __call__(self, input_ids, scores):
        self.decoder(input_ids, scores)
        return scores


def substitute(step, grid, variant):
    if variant not in VARIANTS:
        raise ValueError("invalid sign")
    proposal = changed(step["intervention"])
    if proposal is None:
        return step
    pair = signed_pair(grid, proposal)
    if not pair:
        return step
    axis = pair["axis"]
    tokens, action = list(step["tokens"]), list(step["action"])
    if tokens[axis] != proposal["greedy"] or action[axis] != proposal["greedy_value"]:
        raise ValueError("original greedy decision was already modified")
    tokens[axis], action[axis] = pair[variant], pair[variant + "_value"]
    return dict(step, tokens=tokens, action=action)


class IsolatedPolicy(Policy):
    def begin(self, instruction, variant):
        if variant not in VARIANTS:
            raise ValueError("invalid sign")
        self.instruction, self.variant, self.consumed = instruction, variant, False

    def predict_action(self, **kwargs):
        if isinstance(self.processors[0], AxisDecoder):
            self.processors[0] = Observe(self.processors[0])
        return super().predict_action(**kwargs)

    def __call__(self, rgb, method, pulse):
        if self.consumed or not pulse:
            return super().__call__(rgb, "greedy", 0)
        decision = super().__call__(rgb, "mass", pulse)
        self.consumed = changed(decision["intervention"]) is not None
        return substitute(decision, self.grid, self.variant)


def differences(a, b):
    return [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]


def inspect(base, signed, fixed, variant, row):
    """The signed rollout has already been checked against the reference probability vectors."""
    t, pair = row["step"], row["pair"]
    target = t if pair is not None else None
    verify_commands(fixed["trace"], action_grid(PINS["action"]))
    if compare_traces(base, fixed) != target:
        raise ValueError("different time of the one-coordinate edit")
    for i, frame in enumerate(fixed["trace"]):
        if pair is not None and i > t:
            if frame["intervention"]:
                raise ValueError("additional intervention after the single edit")
            continue
        original = base["trace"][i]
        earlier = signed["trace"][i]
        if frame["intervention"] != earlier["intervention"]:
            raise ValueError("different proposal or probability vector")
        for key in ("tokens", "action"):
            indices = differences(original[key], frame[key])
            if indices != ([pair["axis"]] if i == target else []):
                raise ValueError("a non-target component changed")
            if i == target:
                axis = pair["axis"]
                wanted = pair[variant] if key == "tokens" else pair[variant + "_value"]
                if frame[key][axis] != wanted or frame[key][axis] != earlier[key][axis]:
                    raise ValueError("wrong signed coordinate")
    # If all components agree at t, both controllers take the same greedy policy thereafter.
    expected = t if pair and signed["trace"][t]["action"] != fixed["trace"][t]["action"] else None
    if compare_traces(signed, fixed) != expected:
        raise ValueError("inconsistent response to identical actions")
    if expected is None and any(
        a["tokens"] != b["tokens"] for a, b in zip(signed["trace"], fixed["trace"], strict=True)
    ):
        raise ValueError("different tokens after an identical action")


def movement(row, arms):
    """One-step motion in the direction proposed by the policy. Do not pad terminal episodes."""
    t, axis = row["step"], row["pair"]["axis"]
    direction = 1 if row["pair"]["single_value"] > 0 else -1
    a, b = (arms[v]["trace"][t] for v in VARIANTS)
    if a["eef"] != b["eef"] or a["rgb"] != b["rgb"]:
        raise ValueError("different motion origin")
    result = {}
    for k in ("tokens", "action"):
        indices = differences(a[k], b[k])
        if not indices or indices[0] != axis:
            raise ValueError("unexpected edited coordinate")
        result["other_" + k] = indices[1:]
    for v in VARIANTS:
        trace = arms[v]["trace"]
        mm = None
        if t + 1 < len(trace):
            mm = 1000 * direction * (trace[t + 1]["eef"][axis] - trace[t]["eef"][axis])
        result[v + "_mm"] = mm
    return result


def counts(rows, names):
    a, b = names
    values = {(i, j): sum((r[a], r[b]) == (i, j) for r in rows) for i in [0, 1] for j in [0, 1]}
    return dict(
        n=len(rows),
        both=values[1, 1],
        single_only=values[1, 0],
        reverse_only=values[0, 1],
        neither=values[0, 0],
    )


def summarize(rows, ledger):
    edited = [r for r in rows if r["pair"]]
    groups = {}
    for name, prefix in [("autoregressive", ""), ("isolated", "fixed_")]:
        names = [prefix + v for v in VARIANTS]
        shifts = [r[name] for r in edited]
        valid = [s["single_mm"] - s["reverse_mm"] for s in shifts if None not in (s["single_mm"], s["reverse_mm"])]
        groups[name] = dict(
            outcomes=counts(edited, names),
            other_tokens=sum(bool(s["other_tokens"]) for s in shifts),
            other_commands=sum(bool(s["other_action"]) for s in shifts),
            valid=len(valid),
            missing=len(shifts) - len(valid),
            positive=sum(x > 0 for x in valid),
            median_difference_mm=median(valid) if valid else None,
        )
    totals = {}
    for name in ("single", "reverse", "fixed_single", "fixed_reverse"):
        gains = sum(r["greedy"] < r[name] for r in rows)
        losses = sum(r["greedy"] > r[name] for r in rows)
        totals[name] = dict(success=sum(r["greedy"] for r in ledger) + gains - losses, rescued=gains, harmed=losses)
    return dict(
        starts=len(ledger),
        alarms=len(rows),
        edited=len(edited),
        groups=groups,
        totals=totals,
        executed_calls=sum(r["fixed_" + v + "_calls"] for v in VARIANTS for r in rows),
    )


def spec(results, split):
    original = json.loads((results / f"once-{split}.json").read_text())
    return dict(
        reference=probe.spec(results, split),
        signed_sha256=original["source_sha256"],
        source=digest(Path(__file__)),
        rule="post-generation, one translation coordinate only",
    )


def inputs(results, split):
    probe.verify(results, split)
    cases = json.loads((results / f"once-{split}.json").read_text())["triggered"]
    ledger = {(r["task"], r["state"]): r for r in read_csv(results / f"{split}.csv")}
    with ZipFile(results / f"{split}.zip") as main, ZipFile(results / f"once-{split}.zip") as earlier:
        main_root, earlier_root = ZipPath(main), ZipPath(earlier)
        for row in cases:
            job, base, _ = probe.reference(main_root, ledger[row["task"], row["state"]])
            arms = {
                v: load_result(earlier_root / case(row) / f"{v}.json.gz", dict(job, variant=v), "mass", base)
                for v in VARIANTS
            }
            yield row, job, base, arms


def execute(out, results, split, lab):
    suite = setup(lab)
    verify_grid(suite, split)
    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    config = spec(results, split)
    if manifest(split) != config["reference"]["reference"]:
        raise ValueError("different environment")
    open_run(out, config)
    policy = IsolatedPolicy(lab / "checkpoint")
    for row, job, base, signed in inputs(results, split):
        task = suite.get_task(row["task"])
        init = initial_states(task)[row["state"]]
        if job != metadata(split, row["task"], row["state"], init, task.language):
            raise ValueError("different task or initial state")
        folder = out / case(row)
        folder.mkdir(exist_ok=True)
        for v in VARIANTS:
            ident = dict(job, isolated=v)
            path = folder / f"{v}.json.gz"
            if path.exists():
                inspect(base, signed[v], load_result(path, ident, "mass", base), v, row)
                continue
            policy.begin(task.language, v)
            with simulator(task, init) as world:
                result, _ = run(world, policy, "mass", base)
            inspect(base, signed[v], result, v, row)
            save_result(path, ident, result)
            print(case(row), v, "calls", result["calls"], flush=True)


def audit(results, split, archive):
    ledger = read_csv(results / f"{split}.csv")
    rows = []
    with ZipFile(archive) as source:
        if source.namelist() != list(probe.members(ledger)) or json.loads(source.read("manifest.json")) != spec(
            results, split
        ):
            raise ValueError("invalid isolated-axis bundle")
        root = ZipPath(source)
        for row, job, base, signed in inputs(results, split):
            fixed = {}
            for v in VARIANTS:
                path = root / case(row) / f"{v}.json.gz"
                fixed[v] = load_result(path, dict(job, isolated=v), "mass", base)
                inspect(base, signed[v], fixed[v], v, row)
                row["fixed_" + v] = int(fixed[v]["success"])
                for k in ("steps", "calls"):
                    row["fixed_" + v + "_" + k] = fixed[v][k]
            if row["pair"]:
                row.update(autoregressive=movement(row, signed), isolated=movement(row, fixed))
                if row["isolated"]["other_action"] or row["isolated"]["other_tokens"]:
                    raise ValueError("other components were not held fixed")
            rows.append(row)
    return dict(source_sha256=digest(archive), summary=summarize(rows, ledger), rows=rows)


def pack(out, results, split):
    archive, dest = (results / f"axis-{split}.{ext}" for ext in ("zip", "json"))
    if dest.exists() or archive.exists():
        raise FileExistsError(archive)
    tmp = archive.with_suffix(f".{os.getpid()}.part")
    try:
        with ZipFile(tmp, "x") as z:
            for name in probe.members(read_csv(results / f"{split}.csv")):
                z.writestr(ZipInfo(name), (out / name).read_bytes())
        report = audit(results, split, tmp)
        os.link(tmp, archive)
        with dest.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    finally:
        tmp.unlink(missing_ok=True)
    return report["summary"]


def verify(results, split):
    report = audit(results, split, results / f"axis-{split}.zip")
    if report != json.loads((results / f"axis-{split}.json").read_text()):
        raise ValueError("inconsistent isolated-axis summary")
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

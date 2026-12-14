"""Re-run mass with a captured ordinary path, comparing policies on a fixed timing panel."""

import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

from .graph import ENGINES, GraphPolicy
from .libero import SUITE, digest, initial_states, setup, simulator
from .monitor import Monitor, PulseGate
from .probe import case
from .rollout import HORIZON
from .score import RESULTS, check, read_csv
from .study import LAB, manifest, metadata, open_run, save_result, verify_grid

PANEL = {"dev": [0], "test": [10, 11]}
ORDERS = {p: list(itertools.permutations(ENGINES if p else (*ENGINES, "direct"))) for p in [False, True]}


def spec(results, split):
    root = Path(__file__).parent
    main = json.loads((results / f"{split}.json").read_text())
    return dict(
        reference=main["manifest"],
        ledger_sha256=main["ledger_sha256"],
        panel=PANEL[split],
        sources={f: digest(root / f) for f in ("runtime.py", "graph.py")},
        controller="mass",
        timing="synchronized policy wall time, microseconds",
    )


def fingerprints(trace):
    """Bind the observations, all model decisions (including abstentions) and commands in step order."""

    def stamp(keys):
        seq = [[r[k] for k in keys] for r in trace]
        raw = json.dumps(seq, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()

    return dict(
        sensing=stamp(["rgb", "eef", "score", "pulse"]),
        tokens=stamp(["tokens"]),
        commands=stamp(["action"]),
        evidence=stamp(["intervention"]),
    )


def reference(bundle, row):
    """Read only the recorded branch that the mass controller followed."""
    name = "mass" if row["first"] >= 0 else "greedy"
    raw = bundle.read(f"{case(row)}/{name}.json.gz")
    if hashlib.sha256(raw).hexdigest() != row[name + "_sha256"]:
        raise ValueError("unexpected timing reference")
    payload = json.loads(gzip.decompress(raw))
    return payload["job"], payload["result"]


def check_episode(record, job, expected):
    trial = record["result"]
    if record["job"] != job:
        raise ValueError("invalid identity in timing run")
    if type(trial["success"]) is not bool or type(trial["steps"]) is not int:
        raise ValueError("invalid timing record")
    if (trial["success"], trial["steps"]) != (expected["success"], expected["steps"]):
        raise ValueError(f"{case(job)}: different completion or length")
    for k, v in fingerprints(expected["trace"]).items():
        if v != trial["fingerprints"][k]:
            raise ValueError(f"{case(job)}: different {k}")
    n = trial["steps"]
    panel = job["state"] in PANEL[job["split"]]
    times = trial["times_us"]
    expected_keys = {*ENGINES, "direct"} if panel else {"graph"}
    if set(times) != expected_keys or any(len(series) != n for series in times.values()):
        raise ValueError("incomplete timing panel")
    for k, series in times.items():
        for i, elapsed in enumerate(series):
            skipped = k == "direct" and bool(expected["trace"][i]["pulse"])
            valid = (elapsed is None) if skipped else (type(elapsed) is int and elapsed > 0)
            if not valid:
                raise ValueError("invalid timing")
    if type(trial["peak_allocated_bytes"]) is not int or trial["peak_allocated_bytes"] <= 0:
        raise ValueError("invalid peak allocation")
    first = trial["startup_us"]
    if first is not None and (type(first) is not int or first <= 0):
        raise ValueError("invalid capture time")


def direct(policy, rgb):
    """No token logger. Only defined for ordinary greedy calls."""
    from experiments.robot.openvla_utils import get_vla_action
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action

    raw = get_vla_action(
        policy.net, policy.processor, "openvla-7b", {"full_image": rgb}, policy.instruction, SUITE, center_crop=True
    )
    return invert_gripper_action(normalize_gripper_action(raw, binarize=True)).tolist()


def measure(policy, rgb, pulse, order, sync):
    """Keep reference and timing outputs separate from the action sent to the simulator."""
    times, outputs = {}, {}
    for engine in order:
        if engine == "direct" and pulse:
            raise ValueError("unwrapped HF is not a pulse controller")
        policy.engine = engine
        sync()
        start = perf_counter_ns()
        decision = direct(policy, rgb) if engine == "direct" else policy(rgb, "mass", pulse)
        sync()
        times[engine] = round((perf_counter_ns() - start) / 1000)
        outputs[engine] = decision
    chosen = outputs["graph"]
    for name, item in outputs.items():
        if item != (chosen["action"] if name == "direct" else chosen):
            raise ValueError(f"{name} disagrees with graph on the same observation")
    return chosen, times


def episode(world, policy, job, sync, warm):
    """Execute fresh observations from reset. This loop does not receive the reference trace."""
    panel = job["state"] in PANEL[job["split"]]
    records = []
    times = {e: [] for e in ((*ENGINES, "direct") if panel else ("graph",))}
    offset = job["task"] * 3 + job["state"]
    monitor, gate = Monitor(), PulseGate()
    cold = None
    for t in range(HORIZON):
        rgb, eef = world.observe()
        score = monitor.update(rgb)
        pulse = gate.count if gate.advance(score) else 0
        if not t and warm:
            # Re-capture once at the start of each task or after resuming a run.
            policy.capture = None
            _, startups = measure(policy, rgb, 0, ("reference", "direct", "eager", "graph"), sync)
            cold = startups["graph"]
        num_graphs = policy.captures
        orders = ORDERS[bool(pulse)]
        order = orders[(t + offset) % len(orders)] if panel else ("graph",)
        prediction, durations = measure(policy, rgb, pulse, order, sync)
        if num_graphs != policy.captures:
            raise ValueError("unexpected recapture during steady-state timing")
        for key, seq in times.items():
            seq.append(durations.get(key))
        row = dict(prediction, rgb=hashlib.sha256(rgb.tobytes()).hexdigest(), eef=eef, score=score, pulse=pulse)
        records.append(row)
        done = world.step(prediction["action"])
        if done:
            break
    return dict(
        steps=len(records), success=bool(done), fingerprints=fingerprints(records), times_us=times, startup_us=cold
    )


def execute(results, split, lab, out):
    check(results, split)
    suite = setup(lab)
    verify_grid(suite, split)
    import torch

    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    config = spec(results, split)
    if manifest(split) != config["reference"]:
        raise ValueError("timing experiment requires the same machine and runtime")
    open_run(out, config)
    policy = GraphPolicy(lab / "checkpoint")
    task_id = None
    with ZipFile(results / f"{split}.zip") as bundle:
        for row in read_csv(results / f"{split}.csv"):
            path = out / (case(row) + ".json.gz")
            job, expected = reference(bundle, row)
            if path.exists():
                check_episode(json.loads(gzip.decompress(path.read_bytes())), job, expected)
                continue
            task = suite.get_task(row["task"])
            init = initial_states(task)[row["state"]]
            if job != metadata(split, row["task"], row["state"], init, task.language):
                raise ValueError("different timing inputs")
            policy.instruction = task.language
            with simulator(task, init) as world:
                trial = episode(world, policy, job, torch.cuda.synchronize, task_id != row["task"])
            trial["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            check_episode(dict(job=job, result=trial), job, expected)
            save_result(path, job, trial)
            task_id = row["task"]
            print(
                case(row),
                "matched",
                trial["steps"],
                "graph_us",
                sum(trial["times_us"]["graph"]) // trial["steps"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab", type=Path, default=LAB)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    execute(args.results, args.split, args.lab, args.out)

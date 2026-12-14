"""Run a single LIBERO-Spatial episode. No baseline archive or recorded prefix is needed."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import Path as ZipPath
from zipfile import ZipFile

from .commands import THRESHOLD, WINDOW, load_record, previous_motion
from .graph import GraphPolicy
from .libero import Policy, digest, initial_states, setup, simulator
from .monitor import Monitor, PulseGate
from .probe import case
from .replay import alarm
from .rollout import HORIZON
from .runtime import fingerprints, reference
from .score import RESULTS, check, read_csv
from .sensors import streams
from .study import LAB, load_result, manifest, metadata, save_movie, save_result, verify_grid


class Controller:
    """One image in, one prediction out. Single caller, one policy instance per controller."""

    def __init__(self, policy, signal="rgb", decoder="mass"):
        if signal not in ("rgb", "command"):
            raise ValueError("unknown alarm signal")
        if decoder not in ("mass", "mask"):
            raise ValueError("unknown action decoder")
        self.policy = policy
        self.signal = signal
        self.decoder = decoder
        self.ready = False

    def reset(self, instruction):
        self.ready = False
        if not instruction.strip():
            raise ValueError("empty instruction")
        self.policy.instruction = instruction
        self.monitor, self.history = Monitor(), []
        self.gate = PulseGate() if self.signal == "rgb" else PulseGate(threshold=THRESHOLD)
        self.ready = True

    def step(self, rgb):
        if not self.ready:
            raise RuntimeError("reset before the first step and after any interrupted decision")
        self.ready = False
        score = self.monitor.update(rgb) if self.signal == "rgb" else previous_motion(self.history)
        pulse = self.gate.count if self.gate.advance(score) else 0
        prediction = self.policy(rgb, self.decoder, pulse)
        if self.signal == "command":
            self.history.append({"action": list(prediction["action"][:3])})
            self.history = self.history[-WINDOW:]
        self.ready = True
        return dict(prediction, score=score, pulse=pulse)


def rollout(controller, world):
    trace, images = [], []
    for _ in range(HORIZON):
        rgb, eef = world.observe()
        images.append(rgb.copy())
        # The end-effector measurement is used only by the independent logger.
        step = controller.step(rgb)
        trace.append(dict(step, rgb=hashlib.sha256(images[-1].tobytes()).hexdigest(), eef=eef))
        done = world.step(step["action"])
        if done:
            break
    return dict(success=bool(done), steps=len(trace), trace=trace), images


def summary(trial):
    trace = trial["trace"]
    return dict(
        success=trial["success"],
        steps=trial["steps"],
        first_alarm=next((t for t, f in enumerate(trace) if f["pulse"]), None),
        edits=[
            dict(t=t, axis="XYZ"[e["axis"]], before=e["greedy_value"], after=e["selected_value"])
            for t, f in enumerate(trace)
            for e in f["intervention"]
            if e["selected"] != e["greedy"]
        ],
        fingerprints=fingerprints(trace),
    )


def controller_sources(engine, signal):
    """The primary manifest covers the model and simulator. Bind the extra paths used here too."""
    if engine not in {"reference", "graph"} or signal not in {"rgb", "command"}:
        raise ValueError("unknown standalone settings")
    names = ["controller.py"]
    if signal == "command":
        names.append("commands.py")
    if engine == "graph":
        names.append("graph.py")
    return {name: digest(Path(__file__).with_name(name)) for name in names}


def execute(lab, out, task_id, state, engine, signal, decoder="mass"):
    split = "dev" if state < 10 else "test"
    sources = controller_sources(engine, signal)
    if out.exists():
        raise FileExistsError("choose a new output directory")
    suite = setup(lab)
    verify_grid(suite, split)
    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    task = suite.get_task(task_id)
    init = initial_states(task)[state]
    job = metadata(split, task_id, state, init, task.language)
    policy = (GraphPolicy if engine == "graph" else Policy)(lab / "checkpoint")
    controller = Controller(policy, signal, decoder)
    controller.reset(task.language)
    with simulator(task, init) as world:
        trial, frames = rollout(controller, world)
    out.mkdir(parents=True)
    trial.update(
        engine=engine,
        decoder=decoder,
        signal=signal,
        movie_sha256=save_movie(out, "episode", frames),
        setup=manifest(split),
        controller_sources=sources,
    )
    save_result(out / "episode.json.gz", job, trial)
    return summary(trial)


def verify(out, results, example=None):
    """Read the study only after execution. This comparison never supplies observations to the policy."""
    obj = json.loads(gzip.decompress((out / "episode.json.gz").read_bytes()))
    job, trial = obj["job"], obj["result"]
    split = job["split"]
    check(results, split)
    if (
        trial["movie_sha256"] != digest(out / "episode.mp4")
        or trial["controller_sources"] != controller_sources(trial["engine"], trial["signal"])
        or trial["setup"] != json.loads((results / f"{split}.json").read_text())["manifest"]
        or type(trial["success"]) is not bool
        or type(trial["steps"]) is not int
        or trial["steps"] != len(trial["trace"])
    ):
        raise ValueError("unexpected episode evidence")
    identity = (trial["engine"], trial["signal"], trial["decoder"], job["task"], job["state"])
    if example is not None and identity != example:
        raise ValueError("unexpected standalone example")
    row = next(r for r in read_csv(results / f"{split}.csv") if case(job) == case(r))
    with ZipFile(results / f"{split}.zip") as main:
        identity, mass = reference(main, row)
        if job != identity:
            raise ValueError("task or initial state differs")
        if trial["decoder"] not in ("mass", "mask"):
            raise ValueError("unknown episode decoder")
        if trial["decoder"] == "mask" and trial["signal"] == "command":
            raise ValueError("the published study has no command-triggered mask reference")
        if trial["signal"] == "rgb":
            expected = mass
            if trial["decoder"] == "mask" and row["first"] >= 0:
                folder = ZipPath(main) / case(job)
                base = load_result(folder / "greedy.json.gz", job, "greedy")
                alt = folder / "mask.json.gz"
                if hashlib.sha256(alt.read_bytes()).hexdigest() != row["mask_sha256"]:
                    raise ValueError("wrong mask recording")
                expected = load_result(alt, job, "mask", base)
        elif trial["signal"] == "command":
            path = ZipPath(main) / case(job) / "greedy.json.gz"
            expected = load_result(path, job, "greedy")
            past = streams(expected["trace"])["command"]
            if alarm(past, -THRESHOLD) is None:
                for i, f in enumerate(expected["trace"]):
                    f.update(score=None if i < WINDOW else -float(past[i]), pulse=0)
            else:
                with ZipFile(results / f"commands-{split}.zip") as other:
                    trial_path = ZipPath(other) / case(job) / "command.json.gz"
                    expected = load_record(trial_path, dict(job, variant="command"))
        else:
            raise ValueError("unknown episode signal")
    if summary(trial) != summary(expected):
        raise ValueError("standalone controller differs from the experiment")
    return summary(trial)


def verify_examples(results):
    """Audit six deployments against their original study arms, from inside the portable archive."""
    examples = {
        "rgb": ("rgb", "mass", 2, 0),
        "command": ("command", "mass", 2, 0),
        "mask": ("rgb", "mask", 2, 21),
    }
    checked = {}
    with ZipFile(results / "standalone.zip") as archive:
        source = ZipPath(archive)
        names = []
        for engine in ("reference", "graph"):
            for label, spec in examples.items():
                folder = f"solo-{engine}-{label}"
                names.extend([f"{folder}/episode.json.gz", f"{folder}/episode.mp4"])
                result = verify(source / folder, results, (engine, *spec))
                if engine == "graph" and result != checked[f"solo-reference-{label}"]:
                    raise ValueError("standalone engines disagree")
                checked[folder] = result
        if sorted(p.filename for p in archive.infolist()) != sorted(names):
            raise ValueError("unexpected standalone archive members")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="new directory for the MP4 and action record")
    mode.add_argument("--check", type=Path, help="compare an existing run with the published decision traces")
    parser.add_argument("--task", type=int, default=2, choices=range(10))
    parser.add_argument("--state", type=int, default=0, metavar="0..49")
    parser.add_argument("--signal", choices=["rgb", "command"], default="rgb")
    parser.add_argument("--decoder", choices=["mass", "mask"], default="mass")
    parser.add_argument("--engine", choices=["reference", "graph"], default="reference")
    parser.add_argument("--lab", type=Path, default=LAB)
    parser.add_argument("--results", type=Path, default=RESULTS, help="only read when using --check")
    args = parser.parse_args()
    if not 0 <= args.state < 50:
        parser.error("state must be in [0,49]")
    if args.check:
        result = verify(args.check, args.results)
        print("Standalone action sequence and outcome match the paired study.")
    else:
        result = execute(args.lab, args.out, args.task, args.state, args.engine, args.signal, args.decoder)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

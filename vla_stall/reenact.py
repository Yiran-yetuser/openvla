"""Exercise the simulator and camera on archived actions before loading policy weights."""

import argparse
import json
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import numpy as np

from .libero import environment, initial_states, reset, setup, simulator
from .monitor import Monitor, PulseGate
from .study import LAB


def compare(world, old):
    monitor, gate = Monitor(), PulseGate()
    first = None
    maximum = 0.0
    count = matched = 0
    images = sha256()
    poses = sha256()
    for i, step in enumerate(old["actions"]):
        if step["step"] != i:
            raise ValueError("unordered commands")
        rgb, eef = world.observe()
        images.update(rgb.tobytes())
        poses.update(np.asarray(eef, dtype="<f8").tobytes())
        if "image_sha256" in step:
            count += 1
            matched += int(sha256(rgb.tobytes()).hexdigest() == step["image_sha256"])
        maximum = max(maximum, float(np.linalg.norm(np.subtract(eef, step["eef_pos"]))))
        if gate.advance(monitor.update(rgb)) and first is None:
            first = i
        done = world.step(step["simulator_action"])
        if bool(done) != (old["success"] and i == len(old["actions"]) - 1):
            raise ValueError(f"unexpected terminal flag at step {i}")
    if not old["actions"] or not np.isfinite(maximum) or maximum > 1e-6:
        raise ValueError(f"inconsistent dynamics, max end-effector difference {maximum} m")
    return dict(
        steps=len(old["actions"]),
        success=old["success"],
        max_eef_difference_m=maximum,
        image_hashes=count,
        matching_images=matched,
        rgb_stream_sha256=images.hexdigest(),
        eef_stream_sha256=poses.hexdigest(),
        alarm=first,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab", type=Path, default=LAB)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    suite = setup(args.lab)
    root = Path(__file__).resolve().parents[1] / "reproduction/results"
    records = {}
    paths = sorted(root.glob("sim_*/**/*trial*.json"))
    for parent, group in groupby(paths, key=lambda p: p.parent):
        pair = [(p, json.loads(p.read_bytes())) for p in group]
        if [v["trial"] for _, v in pair] != [0, 1] or len({v["task_id"] for _, v in pair}) != 1:
            raise ValueError(f"expected two ordered trials in {parent}")
        task = suite.get_task(pair[0][1]["task_id"])
        states = initial_states(task)
        # Old evaluator reused one environment across a task. Keep its two trials in order.
        with environment(task) as env:
            for path, old in pair:
                initial = states[old["trial"]]
                state_hash = sha256(initial.tobytes()).hexdigest()
                if (
                    task.language != old["instruction"]
                    or old["error"]
                    or old.get("init_state_sha256", state_hash) != state_hash
                ):
                    raise ValueError(f"bad inputs {path.name}")
                records[path.name] = dict(reused=compare(reset(env, initial), old))
        for path, old in pair:
            record = records[path.name]
            for _ in range(2):
                with simulator(task, states[old["trial"]]) as world:
                    fresh = compare(world, old)
                if record.setdefault("fresh", fresh) != fresh:
                    raise ValueError(f"repeated fresh environment differed on {path.name}")
            record["fresh_repeats"] = 2
            print(
                path.name,
                record["reused"]["matching_images"],
                "vs",
                fresh["matching_images"],
                "of",
                fresh["image_hashes"],
                "logged images; two fresh runs identical",
                flush=True,
            )
    if len(records) != 8:
        raise ValueError("expected eight archived command streams")
    with args.out.open("x") as f:
        json.dump(records, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

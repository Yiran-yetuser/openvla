"""Linux smoke test for scene reconstruction. Does closing the environment release mesh file descriptors?"""

import argparse
import gc
import json
import os
import resource
from importlib.metadata import version
from pathlib import Path

from .libero import initial_states, setup, simulator
from .study import LAB


def open_files():
    """Count only live descriptors. Reading /proc/self/fd briefly opens its own directory."""
    targets = []
    for entry in Path("/proc/self/fd").iterdir():
        try:
            targets.append(os.readlink(entry))
        except FileNotFoundError:
            continue
    return {"total": len(targets), "obj": sum(s.endswith(".obj") for s in targets)}


def probe(lab):
    suite = setup(lab)
    task = suite.get_task(6)
    starts = initial_states(task)
    checks = []
    for trial in range(15):
        # Cycle only through development states. Exercise the real camera and settling actions.
        with simulator(task, starts[trial % 10]) as world:
            world.observe()
        del world
        gc.collect()
        checks.append(open_files())
        print(trial + 1, checks[-1], flush=True)
    return {
        "mujoco": version("mujoco"),
        "robosuite": version("robosuite"),
        "soft_limit": resource.getrlimit(resource.RLIMIT_NOFILE)[0],
        "after_close": checks,
        "mesh_descriptors_released": all(row["obj"] == 0 for row in checks),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab", type=Path, default=LAB)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = probe(args.lab)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    if not result["mesh_descriptors_released"]:
        raise SystemExit("mesh descriptors still present after close")


if __name__ == "__main__":
    main()

"""Check the unedited action path against upstream predict_action on two development images."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .libero import SUITE, Policy, initial_states, setup, simulator
from .study import LAB, manifest, verify_grid


def compare(policy, rgb, instruction):
    from experiments.robot.openvla_utils import get_vla_action
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action

    policy.instruction = instruction
    # Deliberately bypass the wrapper and all custom logits processors for the reference.
    action = get_vla_action(
        policy.net, policy.processor, "openvla-7b", {"full_image": rgb}, instruction, SUITE, center_crop=True
    )
    direct = invert_gripper_action(normalize_gripper_action(action, binarize=True)).tolist()
    wrapped = policy(rgb, "greedy", 0)
    sham = policy(rgb, "sham", 1)
    if direct != wrapped["action"] or wrapped != sham or wrapped["intervention"]:
        raise ValueError("instrumentation changed the greedy action")
    return dict(
        image_sha256=sha256(rgb.tobytes()).hexdigest(),
        tokens=wrapped["tokens"],
        unwrapped_command=direct,
        greedy_command=wrapped["action"],
        sham_command=sham["action"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab", type=Path, default=LAB)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    suite = setup(args.lab)
    verify_grid(suite, "dev")

    import torch

    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    task = suite.get_task(0)
    policy = Policy(args.lab / "checkpoint")
    rows = []
    for state, initial in enumerate(initial_states(task)[:2]):
        with simulator(task, initial) as world:
            rgb, _ = world.observe()
            record = compare(policy, rgb, task.language)
        print("identical direct, greedy and sham actions", 0, state, record["tokens"], flush=True)
        rows.append(dict(task=0, state=state, **record))
    result = dict(manifest=manifest("dev"), images=rows, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

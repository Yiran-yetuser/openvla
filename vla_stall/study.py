"""Run the paired OpenVLA study. Linux + pinned LIBERO + CUDA. See README for setup."""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
from time import perf_counter

from . import METHODS
from .libero import LIBERO_REV, PINS, Policy, digest, initial_states, setup, simulator
from .rollout import run, shared, validate

LAB = Path("cache/progress_lab")
GRID_SHA256 = {
    "dev": "97a72bc95247ebc1bfab138428b751b885508c041006268db50e359b80bb0c70",
    "test": "77b16293b62895250229bf1c417492e5e80cc92a795e3ef6a49bf4ee036015e8",
}


def keys(split):
    states = {"dev": range(10), "test": range(10, 50)}[split]
    return [(task, state) for task in range(10) for state in states]


def metadata(split, task, state, init, instruction):
    return dict(
        split=split,
        task=task,
        state=state,
        initial_sha256=hashlib.sha256(init.tobytes()).hexdigest(),
        instruction=instruction,
    )


def grid_digest(jobs):
    """Bind the ordered task instructions, split, and canonical state bytes before loading the policy."""
    raw = json.dumps(jobs, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def verify_grid(suite, split):
    tasks = [suite.get_task(i) for i in range(10)]
    states = [initial_states(t) for t in tasks]
    jobs = [metadata(split, i, j, states[i][j], tasks[i].language) for i, j in keys(split)]
    if grid_digest(jobs) != GRID_SHA256[split]:
        raise ValueError("unexpected task, instruction, or initial state")


def source_hashes():
    files = ["__init__.py", "decoder.py", "libero.py", "monitor.py", "rollout.py", "study.py", "weights.json"]
    root = Path(__file__).parent
    sources = (
        [root / f for f in files]
        + [
            root.parent / "experiments/robot" / f
            for f in ["openvla_utils.py", "robot_utils.py", "libero/libero_utils.py", "libero/action_contract.py"]
        ]
        + [root.parent / "prismatic/vla/__init__.py"]
        + sorted((root.parent / "prismatic/extern/hf").glob("*.py"))
    )
    return {str(p.relative_to(root.parent)): digest(p) for p in sources}


def manifest(split):
    import torch

    libraries = [
        "torch",
        "torchvision",
        "transformers",
        "timm",
        "tokenizers",
        "bitsandbytes",
        "accelerate",
        "peft",
        "numpy",
        "tensorflow-cpu",
        "opencv-python",
        "robosuite",
        "mujoco",
        "Pillow",
    ]
    return dict(
        split=split,
        grid_sha256=GRID_SHA256[split],
        seed=7,
        methods=list(METHODS),
        libero=LIBERO_REV,
        weights=PINS["revision"],
        precision="NF4/BF16, double quantization off, SDPA",
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        hash_seed=os.environ.get("PYTHONHASHSEED"),
        python=platform.python_version(),
        libraries={k: importlib.metadata.version(k) for k in libraries},
        sources=source_hashes(),
    )


def open_run(dst, spec):
    dst.mkdir(exist_ok=True, parents=True)
    p = dst / "manifest.json"
    if p.exists():
        if json.loads(p.read_text()) != spec:
            raise ValueError("run signature changed; do not mix different experiments")
    else:
        if any(dst.iterdir()):
            raise ValueError("nonempty run directory without manifest")
        with p.open("x") as f:
            json.dump(spec, f, indent=2, sort_keys=True)


def save_result(path, job, result):
    """Publish only a complete record. A stopped worker can leave at most an unscored temporary file."""
    raw = json.dumps(dict(job=job, result=result), separators=(",", ":"), allow_nan=False).encode()
    tmp = path.with_suffix(f".{os.getpid()}.part")
    try:
        tmp.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_result(path, job, method, base=None):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    if obj["job"] != job or obj["result"]["method"] != method:
        raise ValueError(f"trial identity mismatch: {path}")
    validate(obj["result"], base)
    return obj["result"]


def save_movie(folder, method, frames):
    import imageio.v2 as imageio

    path = folder / f"{method}.mp4"
    tmp = path.with_suffix(".part.mp4")
    with imageio.get_writer(tmp, fps=20, codec="libx264", quality=8, ffmpeg_log_level="error") as writer:
        for image in frames:
            writer.append_data(image)
    tmp.replace(path)
    return digest(path)


def trial(dst, suite, policy, split, task_id, state):
    task = suite.get_task(task_id)
    init = initial_states(task)[state]
    job = metadata(split, task_id, state, init, task.language)
    folder = dst / f"t{task_id:02d}-s{state:02d}"
    folder.mkdir(exist_ok=True)
    policy.instruction = task.language
    base = None
    for method in METHODS:
        path = folder / f"{method}.json.gz"
        if path.exists():
            result = load_result(path, job, method, base)
            if result["first"] is not None and method != "sham":
                if digest(folder / f"{method}.mp4") != result["movie_sha256"]:
                    raise ValueError("movie and action log no longer match")
        else:
            start = perf_counter()
            if base and base["first"] is None:
                result = shared(method, base)
            else:
                with simulator(task, init) as world:
                    result, images = run(world, policy, method, base)
                if result["first"] is not None and method != "sham":
                    result["movie_sha256"] = save_movie(folder, method, images)
            save_result(path, job, result)
            if not result["shared"]:
                print(
                    folder.name,
                    method,
                    int(result["success"]),
                    "first",
                    result["first"],
                    "steps",
                    result["steps"],
                    "calls",
                    result["calls"],
                    "elapsed",
                    round(perf_counter() - start, 2),
                    flush=True,
                )
        if method == "greedy":
            base = result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab", type=Path, default=LAB)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--range", type=int, nargs=2, metavar=("BEGIN", "END"), help="half-open slice of task-major grid")
    args = p.parse_args()
    grid = keys(args.split)
    start, end = args.range or (0, len(grid))
    if not 0 <= start < end <= len(grid):
        p.error("invalid grid slice")
    if os.environ.get("PYTHONHASHSEED") != "7":
        p.error("set PYTHONHASHSEED=7 before launching Python")
    suite = setup(args.lab)
    verify_grid(suite, args.split)
    import torch

    from experiments.robot.robot_utils import set_seed_everywhere

    set_seed_everywhere(7)
    spec = manifest(args.split)
    open_run(args.out, spec)
    print("Loading", spec["weights"], spec["gpu"], flush=True)
    policy = Policy(args.lab / "checkpoint")
    for task, state in grid[start:end]:
        trial(args.out, suite, policy, args.split, task, state)
    print("Finished grid slice", start, end, "peak CUDA allocation", torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()

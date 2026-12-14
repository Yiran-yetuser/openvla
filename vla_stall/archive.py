"""Rebuild derived, prefix-only measurements from the original private LIBERO recordings."""

import argparse
import hashlib
import json
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .monitor import Monitor, thumbnail

EVIDENCE = Path(__file__).resolve().parents[1] / "reproduction/results"
SOURCES = {"official": 500, "prior": 382, "completion_prefix": 125, "continuation": 25, "pilot": 100}
PILOT = {
    "path": "experiments/logs/EVAL-libero_spatial-openvla-2026_09_21-18_53_03--12ep_1000step_10trials.txt",
    "sha256": "72e18bc804c1896247f6eaf33730479e6941882a1f109d44d3d1870389b40e9f",
}
LINE = re.compile(
    r"^Task: (.+)\nStarting episode (\d+)\.\.\.\nSaved rollout MP4 at path \./(.+)\n"
    r"Success: (False|True)\n# episodes completed so far: (\d+)$",
    re.M,
)


@dataclass(frozen=True)
class Episode:
    id: tuple[str, int, int]
    success: bool
    path: Path


def segment(source, ordinal):
    """Map a 1-based log counter to the scored task/state. Superseded records have no owner."""
    if not 1 <= ordinal <= SOURCES[source]:
        raise ValueError("out-of-range rollout number")
    if source == "pilot":
        return "pilot", *divmod(ordinal - 1, 10)
    if source == "prior" and ordinal > 350:
        return None
    offset = {"official": 0, "prior": 0, "completion_prefix": 350, "continuation": 475}[source]
    return ("official" if source == "official" else "local"), *divmod(offset + ordinal - 1, 50)


def episodes(root):
    local = json.loads((EVIDENCE / "full_eval_merged_audit_v1.json").read_bytes())
    official = json.loads((EVIDENCE / "official_full_eval_audit_v1.json").read_bytes())
    sources = {k: v["source"] for k, v in local["source_runs"].items()}
    sources.update(official=official["source_log"], pilot=PILOT)
    tasks = {row["task_id"]: row["canonical_task"] for row in local["task_id_map"]}
    rows = {}
    for name, expected in SOURCES.items():
        source = sources[name]
        raw = (root / source["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != source["sha256"]:
            raise ValueError(f"{name}: original log changed")
        records = LINE.findall(raw.decode())
        if len(records) != expected:
            raise ValueError(f"incomplete log: {name}")
        for i, (task, trial, path, result, counter) in enumerate(records, 1):
            key = segment(name, i)
            if key is None:
                continue
            _, t, s = key
            suffix = f"--episode={i}--success={result}--task={tasks[t][:50]}.mp4"
            if (
                counter != str(i)
                or int(trial) != s + (1 if name != "continuation" else -24)
                or task.replace(" ", "_") != tasks[t]
                or not path.endswith(suffix)
                or key in rows
            ):
                raise ValueError(f"incorrect trial identity: {name}, {i}")
            rows[key] = Episode(key, result == "True", root / path)
    if len(rows) != 1100 or len({r.path for r in rows.values()}) != 1100:
        raise ValueError("incomplete or duplicate ledger")
    return [rows[key] for key in sorted(rows)]


def decode(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot read {path}")
        count = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            count += 1
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if count != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"short decode: {path}")
    finally:
        cap.release()


def features(frames):
    """Range score, rolling consecutive-frame MAD, and pre-update EMA distance. -1 = warm-up."""
    monitor = Monitor()
    past = deque(maxlen=20)
    ema = prev = None
    rows = []
    for frame in frames:
        gray = thumbnail(frame)
        span = monitor.observe(gray)
        if prev is None:
            ema = gray.astype(np.float32)
            delta = -1
        else:
            past.append(cv2.absdiff(gray, prev).mean())
            delta = float(np.abs(gray - ema).mean()) / 255
            cv2.accumulateWeighted(gray, ema, 0.1)
        prev = gray
        rows.append((-1 if span is None else span, -1 if len(past) < 20 else sum(past) / 20, delta))
    return np.asarray(rows, np.float32)


def measure(row):
    a = features(decode(row.path))
    if not 1 <= len(a) <= 220 or (not row.success and len(a) != 220):
        raise ValueError(f"unexpected episode duration at {row.id}: {len(a)}")
    return a, hashlib.sha256(row.path.read_bytes()).hexdigest()


def build(root, split, out, jobs):
    ledger = [r for r in episodes(root) if split == "all" or (r.id[2] < 10) == (split == "dev")]
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(jobs) as pool:
        items = list(pool.map(measure, ledger))
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            policy=[r.id[0] for r in ledger],
            task=[r.id[1] for r in ledger],
            state=[r.id[2] for r in ledger],
            success=[r.success for r in ledger],
            frames=[len(a) for a, _ in items],
            video_sha256=[h for _, h in items],
            signals=np.concatenate([a for a, _ in items]),
        )
    print(f"{len(ledger)} episodes measured, OpenCV {cv2.__version__}, {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    args = p.parse_args()
    build(args.root, args.split, args.out, args.jobs)

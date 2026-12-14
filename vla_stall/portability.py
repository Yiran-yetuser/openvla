"""Cross-check historical video decoding, including all disagreements in first alarm time."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .archive import decode, episodes, features
from .libero import digest
from .replay import THRESHOLD, alarm, load
from .score import RESULTS

FOLDER = RESULTS / "redecode"
SOURCES = {"mac": RESULTS / "archive.npz", "linux": FOLDER / "linux.npz"}


def first(span):
    t = alarm(-span[20:], -THRESHOLD)
    return t + 20 if t is not None else None


def compare(a, b):
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        for col in ("policy", "task", "state", "success", "frames", "video_sha256"):
            if not np.array_equal(x[col], y[col]):
                raise ValueError("different sources or trial identities")
        n_frames = int(x["frames"].sum())
    data = [load(a), load(b)]
    totals = Counter(episodes=len(data[0]), frames=n_frames, alert_disagreements=0, timing_disagreements=0)
    windows = []
    for key in data[0]:
        left, right = [first(d[key][1][:, 0]) for d in data]
        if (left is None) != (right is None):
            totals["alert_disagreements"] += 1
        elif left is not None:
            totals["alerted_both"] += 1
            if left != right:
                totals["timing_disagreements"] += 1
                windows.append((key, min(left, right) - 20, max(left, right) + 1, left, right))
    return data, dict(totals), windows


def capture(root, out):
    """Use on the original host with the matching decoder. This stores decoded RGB without extra loss."""
    _, _, windows = compare(*SOURCES.values())
    paths = {row.id: row.path for row in episodes(root)}
    series = {}
    for i, (key, start, stop, _, _) in enumerate(windows):
        rgb = np.stack(list(decode(paths[key]))[start:stop])
        if len(rgb) != stop - start:
            raise ValueError("missing observations")
        rgb[1:] = rgb[1:] ^ rgb[:-1]
        series[str(i)] = rgb
    with out.open("xb") as file:
        np.savez_compressed(file, **series)


def check_pixels(deltas, target, start, stop, index):
    if deltas.shape != (stop - start, 224, 224, 3) or deltas.dtype != np.uint8:
        raise ValueError("unexpected RGB window")
    rgb = np.bitwise_xor.accumulate(deltas, axis=0)
    span = features(rgb)[:, 0]
    if not np.array_equal(span[20:], target[start + 20 : stop]) or first(span) != index - start:
        raise ValueError("saved RGB does not reproduce the corresponding span scores")
    return rgb


def audit():
    data, counts, windows = compare(*SOURCES.values())
    rows = []
    paths = [FOLDER / f"{name}-windows.npz" for name in SOURCES]
    with np.load(paths[0], allow_pickle=False) as mac, np.load(paths[1], allow_pickle=False) as linux:
        if mac.files != linux.files or mac.files != list(map(str, range(len(windows)))):
            raise ValueError("incomplete or extra windows")
        for i, (key, x, y, left, right) in enumerate(windows):
            a = check_pixels(mac[str(i)], data[0][key][1][:, 0], x, y, left)
            b = check_pixels(linux[str(i)], data[1][key][1][:, 0], x, y, right)
            diff = np.abs(a.astype(np.int16) - b)
            p, task, state = key
            rows.append(
                dict(
                    policy=p,
                    task=task,
                    state=state,
                    mac=left,
                    linux=right,
                    start=x,
                    frames=y - x,
                    max_abs_channel_change=int(diff.max()),
                    unequal_channels=int(np.count_nonzero(diff)),
                )
            )
    return dict(
        counts=counts,
        threshold=THRESHOLD,
        sources={p.name: digest(p) for p in [*SOURCES.values(), *paths]},
        disagreements=rows,
        checked_frame_pairs=sum(r["frames"] for r in rows),
        max_abs_channel_change=max((r["max_abs_channel_change"] for r in rows), default=0),
    )


def verify():
    report = audit()
    if report != json.loads((FOLDER / "summary.json").read_text()):
        raise ValueError("historical portability measurements differ")
    return report["counts"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--capture", type=Path, help="extract disagreement windows from untracked MP4s")
    p.add_argument("--root", type=Path, default=Path("."))
    args = p.parse_args()
    if args.capture:
        capture(args.root, args.capture)
    else:
        print(json.dumps(verify() if args.check else audit(), indent=2, sort_keys=True))

"""Pack or replay a complete paired trace archive on CPU. No model, simulator, or extraction needed."""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo
from zipfile import Path as ZipPath

from . import METHODS
from .libero import LIBERO_REV, PINS
from .score import RESULTS, check, collect, read_csv, report
from .study import GRID_SHA256, keys, source_hashes


def names(split):
    yield "manifest.json"
    for task, state in keys(split):
        for method in METHODS:
            yield f"t{task:02d}-s{state:02d}/{method}.json.gz"


def verify(archive, results, split):
    summary = check(results, split)
    expected = read_csv(results / f"{split}.csv")
    metadata = json.loads((results / f"{split}.json").read_text())["manifest"]
    if (
        metadata["sources"] != source_hashes()
        or metadata["libero"] != LIBERO_REV
        or metadata["weights"] != PINS["revision"]
        or metadata["grid_sha256"] != GRID_SHA256[split]
    ):
        raise ValueError("runtime sources, task grid or reference weights differ from release")
    with ZipFile(archive) as bundle:
        if bundle.namelist() != list(names(split)):
            raise ValueError("incomplete, duplicate or unexpected archive members")
        rows, spec = collect(ZipPath(bundle))
    if spec != metadata or rows != expected or report(rows, split) != summary:
        raise ValueError("action logs disagree with release")
    return {
        "split": split,
        "starts": len(rows),
        "branch_records": len(rows) * len(METHODS),
        "first_alarm_frames": 21 * summary["triggered"],
        "generations": sum(summary["executed_calls"].values()),
        "logit_decisions": sum(summary[m]["active_decisions"] for m in ("mask", "mass")),
        "paired": summary["comparisons"]["mass_vs_greedy"],
    }


def pack(folder, results, split):
    """Store the original gzip bytes unchanged, with deterministic ZIP headers and ordering."""
    dest = results / f"{split}.zip"
    tmp = dest.with_suffix(f".{os.getpid()}.part")
    if dest.exists():
        raise FileExistsError(dest)
    try:
        with ZipFile(tmp, "x", compression=ZIP_STORED) as bundle:
            for name in names(split):
                bundle.writestr(ZipInfo(name), (folder / name).read_bytes())
        result = verify(tmp, results, split)
        os.link(tmp, dest)
        return result
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=list(GRID_SHA256), default="test")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--pack", type=Path, help="Raw run with an existing CSV and JSON release")
    args = parser.parse_args()
    if args.pack:
        result = pack(args.pack, args.results, args.split)
    else:
        result = verify(args.results / f"{args.split}.zip", args.results, args.split)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

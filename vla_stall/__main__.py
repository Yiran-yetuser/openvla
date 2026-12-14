"""Read the paired OpenVLA results on CPU. Default mode uses only the Python standard library."""

import argparse
import json
import sys
from pathlib import Path

from . import METHODS
from .card import LABELS, controls, episodes, explain, task_table, write_csv
from .score import RESULTS, check


def table(result, secondary=None):
    secondary = secondary or {}
    n, baseline = result["n"], result["baseline"]
    yield f"OpenVLA-7B   LIBERO-Spatial   {result['split']}   {n} paired starts"
    yield f"RGB alerts: {result['triggered']}   On original successes: {result['alerts_on_success']}"
    yield ""
    yield f"{'Policy':<19} {'Success':>8} {'Rate':>9} {'Rescued':>9} {'Lost':>6} {'Delta pp':>10}"
    for method in [*METHODS, *secondary]:
        if secondary and method == next(iter(secondary)):
            yield "Additional controls"
        comp = secondary.get(method) or result["comparisons"].get(method + "_vs_greedy")
        count = comp["intervention"] if comp else baseline
        detail = (
            f"{comp['rescued']:>9} {comp['harmed']:>6} {comp['delta_pp']:>+10.2f}"
            if comp
            else f"{'-':>9} {'-':>6} {'-':>10}"
        )
        yield f"{LABELS[method]:<19} {count:>8} {count / n:>9.2%} {detail}"
    main = result["comparisons"]["mass_vs_greedy"]
    lo, hi = main["leave_one_task_out_pp"]
    yield ""
    yield f"Mass vs greedy: exact paired p = {main['exact_p']:.4g}   Leave-one-task-out = [{lo:+.2f}, {hi:+.2f}] pp"
    yield "Fixed tasks, one seed. Untriggered trajectories are shared."


def deep_check(folder):
    from .commands import verify as verify_commands
    from .curve import svg
    from .evidence import verify
    from .portability import verify as verify_video
    from .probe import verify as verify_signed
    from .replay import replay
    from .sensors import analyze

    if svg() != (RESULTS / "training.svg").read_text():
        raise ValueError("historical monitoring chart differs")
    print("Verified historical training log summaries and plots.")
    archived = replay(RESULTS / "archive.npz", dev_only=False)
    if archived != json.loads((RESULTS / "archive.json").read_text()):
        raise ValueError("archive replay differs")
    print("Verified 1,100 historical trajectories from saved signals.")
    counts = verify_video()
    print(f"Verified lossless RGB windows for {counts['timing_disagreements']} video alarm-time differences.")
    for split in ("dev", "test"):
        info = verify(folder / f"{split}.zip", folder, split)
        probe = verify_signed(folder, split)
        command = verify_commands(folder, split)
        episodes(folder, split)
        print(
            f"Verified {info['starts']} {split} starts, {info['generations']:,} model calls and "
            f"{info['first_alarm_frames']:,} first-alarm frames."
        )
        print(f"Verified both single-edit arms at {probe['alarmed']} {split} alarms.")
        print(f"Verified {command['alarmed']} {split} command-triggered runs from reset.")
        if (folder / f"axis-{split}.json").exists():
            from .axis import verify as verify_axis

            axis = verify_axis(folder, split)
            print(f"Verified six unchanged components in {axis['edited']} {split} single-axis pairs.")
        if (folder / f"crossover-{split}.json").exists():
            from .crossover import verify as verify_switches

            switches = verify_switches(folder, split)
            print(f"Verified both crossed continuations at {switches['n']} {split} action disagreements.")
        if (folder / f"speed-{split}.json").exists():
            from .speed import verify as verify_speed

            timing = verify_speed(folder, split)
            print(f"Checked timings and reference hashes for {timing['matched_steps']:,} {split} decisions.")
    if analyze(folder) != json.loads((folder / "sensors.json").read_text()):
        raise ValueError("sensor comparison differs")
    print("Verified RGB, action-history and elapsed-time comparisons.")
    if (folder / "standalone.zip").exists():
        from .controller import verify_examples

        demos = verify_examples(folder)
        print(f"Verified {len(demos)} independent controller runs and their videos against the study arms.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--results", type=Path, default=RESULTS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--deep", action="store_true", help="Check all trace bundles and sensors with NumPy and OpenCV")
    mode.add_argument("--case", type=int, nargs=2, metavar=("TASK", "STATE"), help="Read a logged decision")
    mode.add_argument("--csv", action="store_true", help="Print one row per start and strategy to stdout")
    mode.add_argument("--tasks", action="store_true", help="Show success counts and paired wins and losses by task")
    args = p.parse_args()
    report = check(args.results, args.split)
    rows = episodes(args.results, args.split)
    if args.tasks:
        print("\n".join(task_table(rows)))
        return
    if args.csv:
        write_csv(rows, sys.stdout)
        return
    if args.case:
        found = next((r for r in rows if (r["task"], r["state"]) == tuple(args.case)), None)
        if found is None:
            p.error("use tasks 0-9 and states 0-9 for dev or 10-49 for test")
        print("\n".join(explain(args.results, args.split, found)))
        return
    if args.deep:
        deep_check(args.results)
    print(f"Verified {args.split} episode ledger and statistics.")
    print("\n".join(table(report, controls(rows))))


if __name__ == "__main__":
    main()

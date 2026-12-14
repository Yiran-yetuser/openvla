"""Join the paired outcomes for exploration. Standard library only, no model or simulator."""

import csv
import gzip
import hashlib
import json
from zipfile import ZipFile

from . import METHODS
from .score import paired, read_csv

LABELS = {
    "greedy": "Greedy",
    "sham": "Greedy replay",
    "crop": "Crop shift",
    "mask": "Zero-band mask",
    "mass": "Directional mass",
    "single": "One edit",
    "reverse": "Reversed edit",
    "command": "Command trigger",
}


def add_control(rows, payload, methods):
    """Fill an untriggered state from its greedy trajectory, never count a duplicate trial."""
    command = methods == ("command",)
    source, summary = payload["triggered"], payload["summary"]
    entries = {(r["task"], r["state"]): r for r in source}
    if len(entries) != len(source) or len(entries) != summary["alarmed"]:
        raise ValueError("missing or duplicate control trials")
    for row in rows:
        alt = entries.pop((row["task"], row["state"]), None)
        if not command and (alt is not None) != (row["first"] >= 0):
            raise ValueError("single-edit alarm mismatch")
        if alt and any(row[k] != alt[k] for k in ("greedy", "mass", "first")):
            raise ValueError("control references a different baseline")
        if command:
            row["command_first"] = alt["command_first"] if alt else -1
        first = row["command_first" if command else "first"]
        for k in methods:
            success = alt[k] if alt else row["greedy"]
            steps = alt[k + "_steps"] if alt else row["greedy_steps"]
            calls = alt[k + "_calls"] if alt else 0
            count = 0
            if alt:
                count = alt["command_edits"] if command else int(alt["pair"] is not None)
                if not (
                    20 <= first < min(steps, row["greedy_steps"])
                    and calls == (steps if command else steps - first)
                    and 0 <= count <= (15 if command else 1)
                ):
                    raise ValueError("inconsistent control accounting")
            if success not in (0, 1) or not 1 <= steps <= 220 or (not success and steps != 220):
                raise ValueError("invalid control outcome")
            if not count and (success, steps) != (row["greedy"], row["greedy_steps"]):
                raise ValueError("control changed outcome without an edit")
            row[k], row[k + "_steps"], row[k + "_calls"], row[k + "_edits"] = success, steps, calls, count
    if entries:
        raise ValueError("control state outside grid")
    expected = summary["all"] if command else summary["comparisons"]["all"]
    for k in methods:
        outcome = paired([(r["greedy"], r[k]) for r in rows])
        if outcome != expected[k + "_vs_greedy"]:
            raise ValueError("control scores differ")
        for suffix, field in [("_calls", "executed_calls"), ("_steps", "policy_steps")]:
            total = summary[field] if command else summary[field][k]
            if sum(r[k + suffix] for r in rows) != total:
                raise ValueError("control counts differ")
        edits = expected["direct_edits"][k] if command else summary["edited_per_arm"]
        if sum(r[k + "_edits"] for r in rows) != edits:
            raise ValueError("control edit totals differ")


def episodes(folder, split):
    """Call score.check first. A newly generated primary-only release can be inspected, too."""
    rows = read_csv(folder / f"{split}.csv")
    for name, methods in [("once", ("single", "reverse")), ("commands", ("command",))]:
        path = folder / f"{name}-{split}.json"
        if path.exists():
            add_control(rows, json.loads(path.read_text()), methods)
    return rows


def strategies(row):
    return [k for k in LABELS if k in row]


def controls(rows):
    return {k: paired([(r["greedy"], r[k]) for r in rows]) for k in strategies(rows[0]) if k not in METHODS}


def task_table(rows):
    """Recompute the task table from paired starts. Wins and losses refer to mass vs greedy."""
    methods = strategies(rows[0])
    widths = [max(5, len(k)) for k in methods]
    header = ["task", "n", *methods, "RGB", "won", "lost"]
    widths = [4, 3, *widths, 4, 4, 4]

    def line(values):
        return "  ".join(f"{value:>{width}}" for value, width in zip(values, widths))

    yield "Success counts by policy. RGB = alerted starts. Won/lost = directional mass vs greedy."
    yield line(header)
    groups = [(t, [r for r in rows if r["task"] == t]) for t in sorted({r["task"] for r in rows})]
    for task, group in [*groups, ("all", rows)]:
        totals = [sum(r[k] for r in group) for k in methods]
        alarms = sum(r["first"] >= 0 for r in group)
        outcome = paired([(r["greedy"], r["mass"]) for r in group])
        yield line([task, len(group), *totals, alarms, outcome["rescued"], outcome["harmed"]])


def write_csv(rows, stream):
    """One row per initial state AND strategy. The unit for comparisons is a paired start."""
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(["task", "state", "strategy", "success", "steps", "calls", "first_alarm", "direct_edits", "delta"])
    for row in rows:
        for k in strategies(row):
            first = row["command_first"] if k == "command" else row["first"]
            out.writerow(
                [
                    row["task"],
                    row["state"],
                    k,
                    row[k],
                    row[k + "_steps"],
                    row[k + "_calls"],
                    first,
                    row.get(k + "_edits", 0),
                    row[k] - row["greedy"],
                ]
            )


def explain(folder, split, r):
    """Show a real logged decision without needing Torch, OpenCV or even NumPy."""
    path = f"t{r['task']:02d}-s{r['state']:02d}"
    with ZipFile(folder / f"{split}.zip") as records:

        def read(method):
            raw = records.read(f"{path}/{method}.json.gz")
            if hashlib.sha256(raw).hexdigest() != r[method + "_sha256"]:
                raise ValueError("unexpected episode record")
            return json.loads(gzip.decompress(raw))

        base = read("greedy")
        yield f"{path}   {base['job']['instruction']}"
        yield f"{'Policy':<19} {'Result':>8} {'Steps':>7} {'New calls':>11} {'Token edits':>13}"
        for k in strategies(r):
            end = "success" if r[k] else "timeout"
            yield f"{LABELS[k]:<19} {end:>8} {r[k + '_steps']:>7} {r[k + '_calls']:>11} {r.get(k + '_edits', 0):>13}"
        first = r["first"]
        yield "First RGB alert: " + (
            "none" if first < 0 else f"t={first}, span={base['result']['trace'][first]['score']:.6f}"
        )
        if "command_first" in r:
            yield "First command alert: " + ("none" if r["command_first"] < 0 else f"t={r['command_first']}")
        if first >= 0:
            for i, f in enumerate(read("mass")["result"]["trace"]):
                for e in f["intervention"]:
                    if e["selected"] != e["greedy"]:
                        yield (
                            f"Mass t={i}, {'XYZ'[e['axis']]}   {e['greedy_value']:+.5f} -> {e['selected_value']:+.5f}"
                            f"   P(-)={e['negative']:.4%}   P(+)={e['positive']:.4%}"
                        )
            if not r["mass_edits"]:
                yield "The mass decoder abstained throughout."

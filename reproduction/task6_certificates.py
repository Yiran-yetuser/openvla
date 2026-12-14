"""Replay exact, worst-case ranking certificates for fixed historical teacher batches.

This measures the number of two-row predictions requested by a scoring algorithm.
The archive is already loaded. No GPU computation or file reads are saved.
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
from math import lcm

from reproduction.motion_evidence import require
from reproduction.task6_action_controls import ARCHIVES, CORR, EXPERT, bound_record, raw_control, verified_expert
from reproduction.task6_sampling import N, error_table
from reproduction.task6_sampling_transfer import PAIRS, aligned_steps
from reproduction.task6_token_controls import (
    AUDIT, CHECK, EPISODES, RESULTS, RUN, decode_bin, paired_data, read,
)

SNAPSHOT = RESULTS / "task6_certificates_v1.json"
SINGLE_SNAPSHOT = RESULTS / "task6_single_visit_v1.json"
STEPS = (0, 10, 25, 50)
COMPARISONS = (*PAIRS, *(("zero", step) for step in STEPS[1:]))
ORDERED_KEYS = tuple((e, t) for e in EPISODES for t in range(N))
BATCHES = tuple(ORDERED_KEYS[i:i + 2] for i in range(0, len(ORDERED_KEYS), 2))


def direction(before, after):
    """Compare possible total losses. Negative means the newer checkpoint wins."""
    a, b = before
    c, d = after
    require(0 <= a <= b and 0 <= c <= d, "invalid loss interval")
    if d < a:
        return -1
    if c > b:
        return 1
    if a == b == c == d:
        return 0
    return None


@dataclass(frozen=True)
class Grid:
    """An independent equal-spaced 255-centre grid per axis, in exact integer units."""
    first: tuple
    stride: tuple
    targets: tuple
    zero: tuple
    scale: int

    def loss(self, t, bins):
        require(len(bins) == 3 and all(type(x) is int and 0 <= x <= 254 for x in bins), "bad XYZ bins")
        return sum(abs(self.first[i] + self.stride[i] * bins[i] - y)
                   for i, y in enumerate(self.targets[t]))

    def bounds(self, t):
        low = high = 0
        for a, d, y in zip(self.first, self.stride, self.targets[t], strict=True):
            require(d > 0, "invalid grid stride")
            nearest = min(254, max(0, round(Fraction(y - a, d))))
            low += abs(a + d * nearest - y)
            high += max(abs(a - y), abs(a + 254 * d - y))
        return low, high

    def zero_loss(self):
        return sum(abs(z - y) for target in self.targets for z, y in zip(self.zero, target, strict=True))


def raw_grid(stats, labels):
    lo, hi = (tuple(map(Fraction, stats[name][:3])) for name in ("q01", "q99"))
    step = tuple((b - a) / 255 for a, b in zip(lo, hi))
    first = tuple(a + d / 2 for a, d in zip(lo, step))
    targets = tuple(tuple(map(Fraction, row[:3])) for row in labels)
    scale = lcm(*(v.denominator for row in (first, step, *targets) for v in row))

    def scaled(row):
        return tuple(int(x * scale) for x in row)

    return Grid(scaled(first), scaled(step), tuple(map(scaled, targets)), (0, 0, 0), scale)


def rank_batches(grids, batches, query, *, priority, checkpoint_order=None):
    """Only query() has access to predictions. All ordering information comes from target labels."""
    expected = {(e, t) for (e, _), grid in grids.items() for t in range(len(grid.targets))}
    seen = [k for batch in batches for k in batch]
    require(grids and all(len(batch) == 2 for batch in batches)
            and len(seen) == len(expected) and set(seen) == expected
            and all((e, "bins") in grids and len(grid.targets) == len(grids[e, "bins"].targets)
                    for (e, _), grid in grids.items()), "invalid batch coverage")
    bounds = {key: [grid.bounds(t) for t in range(len(grid.targets))] for key, grid in grids.items()}
    sums = {}
    for key, grid in grids.items():
        interval = tuple(map(sum, zip(*bounds[key])))
        sums[key] = {s: interval for s in STEPS}
        sums[key]["zero"] = (grid.zero_loss(),) * 2
    required = [(key, old, new) for key in grids for old, new in COMPARISONS]

    def priority_key(index):
        return -sum(bounds[(episode, "bins")][t][1] for episode, t in batches[index]), index

    order = sorted(range(len(batches)), key=priority_key) if priority else range(len(batches))
    log = []
    if checkpoint_order is None:
        visits = product(order, STEPS)
    else:
        checkpoint_order = tuple(checkpoint_order)
        require(all(type(step) is int for step in checkpoint_order) and tuple(sorted(checkpoint_order)) == STEPS,
                "expected one visit per checkpoint")
        visits = ((index, step) for step, index in product(checkpoint_order, order))
    for index, step in visits:
        batch = batches[index]
        touched = {e for e, _ in batch}
        if not any(key[0] in touched and step in (old, new)
                   and direction(sums[key][old], sums[key][new]) is None for key, old, new in required):
            continue
        observed = query(step, index)
        require(len(observed) == len(batch), "incomplete batch reveal")
        log.append((step, index))
        for (e, t), bins in zip(batch, observed):
            for key, grid in grids.items():
                if key[0] != e:
                    continue
                lo, hi = bounds[key][t]
                value = grid.loss(t, bins)
                require(lo <= value <= hi, "prediction outside loss bounds")
                a, b = sums[key][step]
                sums[key][step] = a + value - lo, b + value - hi
    signs = {(k, s, t): direction(sums[k][s], sums[k][t]) for k, s, t in required}
    require(None not in signs.values() and len(log) == len(set(log)), "unresolved rank or repeated query")
    return sums, signs, log


def dense_check(teachers, paired, labels, stats):
    """Separate full comparison using the earlier rational action-error scorer."""
    exact = {}
    for episode in EPISODES:
        for old, new in PAIRS:
            table = error_table((teachers[old], teachers[new], *paired[2:]), labels, stats, episode)
            for unit, (rows, _) in table.items():
                previous, current, zero = map(sum, zip(*rows))
                for k, loss in ((old, previous), ("zero", zero)):
                    exact[((episode, unit), k, new)] = (current > loss) - (current < loss)
    return exact


def report(grids, sums, signs, log):
    counts = Counter(s for s, _ in log)
    return {
        "queries_by_step": {str(step): counts[step] for step in STEPS},
        "queries": len(log),
        "skipped": len(BATCHES) * len(STEPS) - len(log),
        "order_sha256": sha256(json.dumps(log, separators=(",", ":")).encode()).hexdigest(),
        "certificates": {
            f"{episode}_{unit}": {
                "mae_denominator": grid.scale * 3 * len(grid.targets),
                "total_loss_bounds": {str(step): list(b) for step, b in sums[episode, unit].items()},
                "new_minus_old_signs": {f"{s}_to_{t}": signs[(episode, unit), s, t] for s, t in COMPARISONS},
            } for (episode, unit), grid in grids.items()
        },
    }


def prepare_replay():
    audit, run, check = read(AUDIT), read(RUN), read(CHECK)
    paired = paired_data(audit, run, check)
    teachers = aligned_steps(run, audit, paired)
    require(all(tuple(rows) == ORDERED_KEYS for rows in teachers.values()), "original batch order changed")
    corr, expert = (bound_record(k, ARCHIVES[k]) for k in (CORR, EXPERT))
    _, labels = verified_expert(394, "validation", audit, corr, expert)
    stats = audit["training_statistics"]["action"]
    raw_control(labels, paired, stats)
    grids = {(394, "raw"): raw_grid(stats, labels[:-1])}
    for episode in EPISODES:
        targets = tuple(tuple(map(decode_bin, teachers[0][episode, t]["target_tokens"][:3])) for t in range(N))
        grids[episode, "bins"] = Grid((0,) * 3, (1,) * 3, targets, tuple(map(decode_bin, paired[-1])), 1)

    def query(step, index):
        return [tuple(map(decode_bin, teachers[step][key]["predicted_tokens"][:3])) for key in BATCHES[index]]

    return grids, query, lambda: dense_check(teachers, paired, labels, stats)


def replay():
    grids, query, reference = prepare_replay()
    runs = {label: rank_batches(grids, BATCHES, query, priority=flag)
            for label, flag in (("target_first", True), ("chronological", False))}
    exact = reference()
    require(len(exact) == 21 and all(signs == exact for _, signs, _ in runs.values()),
            "certificate differs from dense reference")
    results = {name: report(grids, *data) for name, data in runs.items()}
    return {"lock": "17a2be59fce694adb7ac20b5d5f940ceb8302ce9",
            "scope": "Archived batch-query accounting, not GPU or wall-clock savings.",
            "dense_queries": len(BATCHES) * len(STEPS), "verified_signs_per_order": len(exact),
            "orders": results, "primary_pass": results["target_first"]["skipped"] >= 25}


def check_single_visit(permutation, log, batch_count):
    """Only a local maximum in the comparison cycle can omit a batch."""
    position = {step: i for i, step in enumerate(permutation)}
    visits = [position[step] for step, _ in log]
    require(visits == sorted(visits), "checkpoint revisited")
    counts = Counter(step for step, _ in log)
    skipping = {s for s in STEPS if counts[s] < batch_count}
    require(len(skipping) <= 2, "more than two local maxima")
    for a, b in PAIRS:
        earlier = a if position[a] < position[b] else b
        require(earlier not in skipping, "unvisited neighbor cannot be separated")
    return [counts[s] for s in STEPS]


def single_visit_replay():
    grids, query, reference = prepare_replay()
    primary = (0, 25, 10, 50)
    attempts = []
    for checkpoint_order in permutations(STEPS):
        for priority in (True, False):
            _, signs, log = rank_batches(grids, BATCHES, query, priority=priority, checkpoint_order=checkpoint_order)
            attempts.append((checkpoint_order, priority, signs, log))
    exact = reference()
    require(len(exact) == 21 and all(signs == exact for _, _, signs, _ in attempts), "wrong ranking")
    records = []
    for order, priority, _, log in attempts:
        counts = check_single_visit(order, log, len(BATCHES))
        records.append({
            "order": list(order), "target_first": priority,
            "calls_0_10_25_50": counts, "queries": len(log),
            "order_sha256": sha256(json.dumps(log, separators=(",", ":")).encode()).hexdigest(),
        })
    selected = next(r for r in records if tuple(r["order"]) == primary and r["target_first"])
    dense = len(BATCHES) * len(STEPS)
    return {
        "lock": "88df6aa5c0589e942e9231fe0784bc6ea1093277",
        "scope": "Archived two-row batches; no models were loaded. Not a timing result.",
        "verified_signs_per_order": len(exact),
        "dense_queries": dense,
        "primary_order": list(primary), "primary_queries": selected["queries"],
        "primary_pass": dense - selected["queries"] >= 25,
        "schedules": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print instead of comparing to snapshot")
    parser.add_argument("--single-visit", action="store_true", help="enumerate all one-visit orders")
    args = parser.parse_args()
    result = single_visit_replay() if args.single_visit else replay()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    expected = SINGLE_SNAPSHOT if args.single_visit else SNAPSHOT
    require(result == json.loads(expected.read_bytes()), "certificate snapshot mismatch")
    if args.single_visit:
        counts = [r["queries"] for r in result["schedules"]]
        print(f"One-visit primary: {result['primary_queries']}/{result['dense_queries']}. "
              f"Range across {len(counts)} schedules: {min(counts)} to {max(counts)}. "
              f"5% query gate: {result['primary_pass']}")
        return
    for name, row in result["orders"].items():
        print(f"{name}: {row['queries']}/{result['dense_queries']} batches; "
              f"{result['verified_signs_per_order']} comparisons certified.")
    print("Primary 5% query gate:", result["primary_pass"])


if __name__ == "__main__":
    main()

"""Enumerate task-6 sampling designs exactly, with no GPU and no model outputs generated."""

import argparse
import json
from fractions import Fraction
from itertools import combinations, product
from math import comb, lcm

from reproduction.motion_evidence import require
from reproduction.task6_action_controls import ARCHIVES, CORR, EXPERT, bound_record, raw_control, verified_expert
from reproduction.task6_token_controls import (
    AUDIT, CHECK, DIGESTS, EPISODES, RESULTS, RUN, decode_bin, paired_data, read,
)

SNAPSHOT = RESULTS / "task6_sampling_v1.json"
N = 123
BUDGETS = (3, 6, 12, 24)
LEGACY = (0, 61, 122)


def rotated_indices(n, count, phase):
    """Shared checkpoint indices. Caller draws phase uniformly from range(n), once per episode."""
    require(all(type(x) is int for x in (n, count, phase)) and 1 <= count <= n and 0 <= phase < n,
            "invalid population, budget or phase")
    return tuple(sorted((phase + j * n // count) % n for j in range(count)))


def grid_schedules(count):
    return (rotated_indices(N, count, phase) for phase in range(N))


def designs():
    yield "legacy", 3, 1, iter([LEGACY])
    yield "legacy_rotated", 3, N, (tuple((i + r) % N for i in LEGACY) for r in range(N))
    yield "uniform_three", 3, comb(N, 3), combinations(range(N), 3)
    yield "one_per_third", 3, 41 ** 3, product(range(41), range(41, 82), range(82, N))
    for k in BUDGETS:
        yield f"grid_{k}", k, N, grid_schedules(k)
    yield "census", N, 1, iter([tuple(range(N))])


def error_table(paired, raw, stats, episode):
    """Integer per-frame sums, ordered as step 0, step 50, zero; bin first and then raw if available."""
    a, b, _, _, zero = paired
    bin_rows, raw_rows = [], []
    for t in range(N):
        key = episode, t
        target = list(map(decode_bin, a[key]["target_tokens"][:3]))
        indices = [list(map(decode_bin, arm[key]["predicted_tokens"][:3])) for arm in (a, b)]
        null = list(map(decode_bin, zero))
        bin_rows.append(tuple(sum(abs(x - y) for x, y in zip(row, target)) for row in [*indices, null]))
        if episode == 394:
            def raw_loss(row):
                errors = []
                for i in range(3):
                    lo, hi = Fraction(stats["q01"][i]), Fraction(stats["q99"][i])
                    pred = 0 if row is None else lo + (hi - lo) * (2 * row[i] + 1) / 510
                    errors.append(abs(pred - Fraction(raw[t][i])))
                return sum(errors)
            raw_rows.append(tuple(raw_loss(row) for row in [*indices, None]))
    if not raw_rows:
        return {"bins": (bin_rows, 1)}
    scale = lcm(*(v.denominator for row in raw_rows for v in row))
    exact = [tuple(int(v * scale) for v in row) for row in raw_rows]
    return {"bins": (bin_rows, 1), "raw": (exact, scale)}


def counts_ok(initial, trained, zero, total, k, n):
    """Integer comparisons: an exact tie never wins; the 20% error boundary is inclusive."""
    rank = trained < initial and trained < zero
    precise = 5 * abs(trained * n - total * k) <= total * k
    return rank, rank and precise


def enumerate_design(table, name, k, expected, schedules):
    coverage = [0] * N
    tables = {unit: (rows, sum(v[1] for v in rows), scale) for unit, (rows, scale) in table.items()}
    totals = {unit: [0, 0, 0] for unit in tables}
    joint_rank = joint_precise = draws = 0
    for ids in schedules:
        require(len(ids) == len(set(ids)) == k and min(ids) >= 0 and max(ids) < N, "invalid schedule")
        for t in ids:
            coverage[t] += 1
        draws += 1
        good = accurate = True
        for unit, (rows, total, _) in tables.items():
            start = end = null = 0
            for t in ids:
                s, e, z = rows[t]
                start += s
                end += e
                null += z
            rank, precise = counts_ok(start, end, null, total, k, N)
            totals[unit][0] += rank
            totals[unit][1] += precise
            totals[unit][2] += end
            good &= rank
            accurate &= precise
        joint_rank += good
        joint_precise += accurate
    require(draws == expected and sum(coverage) == draws * k, "incomplete enumeration")
    if name != "legacy":
        require(min(coverage) == max(coverage), "nonuniform inclusion")
    units = {}
    for unit, (rows, total, scale) in tables.items():
        won, precise, observed = totals[unit]
        require(total < min(sum(v[0] for v in rows), sum(v[2] for v in rows)), "census ordering changed")
        bias = Fraction(observed, 3 * scale * draws * k) - Fraction(total, 3 * scale * N)
        require(name == "legacy" or bias == 0, "nonzero expected error bias")
        units[unit] = {"rank_misses": draws - won, "rank_or_precision_misses": draws - precise,
                       "step50_mean_bias": round(float(bias), 10)}
    return {
        "draws": draws,
        "coverage_min_max": [min(coverage), max(coverage)],
        "units": units,
        "rank_hits": joint_rank,
        "rank_and_precision_hits": joint_precise,
    }


def joint_result(first, second):
    denominator = first["draws"] * second["draws"]
    result = {"draw_pairs": denominator}
    for key in ("rank_hits", "rank_and_precision_hits"):
        hits = first[key] * second[key]
        result[key] = {"count": hits, "percent": round(100 * hits / denominator, 6),
                       "meets_95pct": hits * 20 >= denominator * 19}
    return result


def replay():
    audit = read(AUDIT)
    paired = paired_data(audit, read(RUN), read(CHECK))
    corr, expert = (bound_record(k, ARCHIVES[k]) for k in (CORR, EXPERT))
    _, raw = verified_expert(394, "validation", audit, corr, expert)
    stats = audit["training_statistics"]["action"]
    require(raw_control(raw, paired, stats)["all_eligible"]["beats_both"], "raw census changed")
    results = {}
    for episode in EPISODES:
        table = error_table(paired, raw, stats, episode)
        for name, k, expected, schedules in designs():
            entry = results.setdefault(name, {"frames_per_episode": k, "episodes": {}})
            entry["episodes"][str(episode)] = enumerate_design(table, name, k, expected, schedules)
    for entry in results.values():
        entry["joint"] = joint_result(*entry["episodes"].values())

    def smallest(metric):
        return next((k for k in BUDGETS if results[f"grid_{k}"]["joint"][metric]["meets_95pct"]), None)

    return {"lock": "dcf3db647db377e1dee85c999736cff75c039111",
            "scope": "Exact design frequencies on two fixed teacher trajectories; no AR or policy inference.",
            "input_sha256": {**DIGESTS, CORR: ARCHIVES[CORR], EXPERT: ARCHIVES[EXPERT]},
            "smallest_grid_per_episode": {"ranking": smallest("rank_hits"),
                                          "ranking_and_precision": smallest("rank_and_precision_hits")},
            "designs": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--indices", nargs=3, type=int, metavar=("N", "K", "PHASE"),
                         help="return a data-free schedule for an externally chosen phase")
    options.add_argument("--json", action="store_true", help="print instead of comparing to the snapshot")
    args = parser.parse_args()
    if args.indices is not None:
        try:
            print(json.dumps(rotated_indices(*args.indices)))
        except ValueError as exc:
            parser.error(str(exc))
        return
    result = replay()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    require(result == json.loads(SNAPSHOT.read_bytes()), "sampling snapshot mismatch")
    print("Exact paired design percentages: ranking, then ranking + error within 20%")
    for name, item in result["designs"].items():
        joint = item["joint"]
        print(f"{name:18s} {joint['rank_hits']['percent']:10.6f}% "
              f"{joint['rank_and_precision_hits']['percent']:10.6f}%")
    print("First qualifying budgets per episode:", result["smallest_grid_per_episode"])


if __name__ == "__main__":
    main()

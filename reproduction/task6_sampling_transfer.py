"""Stress-test frozen sampling budgets on adjacent training checkpoints."""

import argparse
import json
from math import prod

from reproduction.motion_evidence import require
from reproduction.task6_action_controls import ARCHIVES, CORR, EXPERT, bound_record, raw_control, verified_expert
from reproduction.task6_sampling import N, error_table, grid_schedules
from reproduction.task6_token_controls import (
    AUDIT, CHECK, EPISODES, KEYS, RESULTS, RUN, STAGES, keyed, paired_data, read, validate_step,
)

SNAPSHOT = RESULTS / "task6_sampling_transfer_v1.json"
PAIRS = ((0, 10), (10, 25), (25, 50), (0, 50))
REFERENCE = "0_to_50"


def aligned_steps(run, audit, paired):
    fixed = keyed(audit["fixed_frames"]["validation"], STAGES)
    stats = audit["training_statistics"]["action"]
    teachers = {0: paired[0], 50: paired[1]}
    for i, step in enumerate((10, 25), 1):
        teacher, _ = validate_step(run["evaluations"][i], step, fixed, stats)
        require(all(teacher[k][field] == teachers[0][k][field] for k in KEYS
                    for field in ("target_tokens", "image_sha256")), "intermediate frame mismatch")
        teachers[step] = teacher
    return teachers


def directions(rows, frames):
    old, new, zero = (sum(rows[t][i] for t in frames) for i in range(3))
    return tuple((new > other) - (new < other) for other in (old, zero))


def rank_flags(table, frames):
    exact = [directions(rows, range(N)) for rows, _ in table.values()]
    sampled = [directions(rows, frames) for rows, _ in table.values()]
    return all(a[0] == b[0] for a, b in zip(exact, sampled)), exact == sampled


def episode_scores(tables, count):
    hits = {label: [0, 0] for label in (*tables, "all_adjacent")}
    for indices in grid_schedules(count):
        flags = {label: rank_flags(table, indices) for label, table in tables.items()}
        flags["all_adjacent"] = [all(row[i] for label, row in flags.items() if label != REFERENCE)
                                 for i in (0, 1)]
        for label, row in flags.items():
            for i in (0, 1):
                hits[label][i] += row[i]
    return hits


def compare(tables, count):
    scores = [episode_scores(tables[e], count) for e in EPISODES]
    results = {}
    for name in scores[0]:
        pair_only, full = (prod(score[name][i] for score in scores) for i in (0, 1))
        results[name] = {"pair_only_hits": pair_only, "with_zero_hits": full,
                         "with_zero_by_episode": {str(e): score[name][1] for e, score in zip(EPISODES, scores)},
                         "meets_95pct": 20 * full >= 19 * N * N}
    require(results[REFERENCE]["with_zero_hits"] == N * N, "endpoint control changed")
    return results


def census(tables):
    metrics = {}
    for episode, pairs in tables.items():
        for start, end in PAIRS:
            for unit, (rows, scale) in pairs[f"{start}_to_{end}"].items():
                scores = metrics.setdefault(f"{episode}_{unit}", {})
                for i, name in enumerate((str(start), str(end), "zero")):
                    value = round(sum(row[i] for row in rows) / (scale * 3 * N), 8)
                    require(scores.setdefault(name, value) == value, "inconsistent checkpoint error")
    return metrics


def replay():
    audit, run, check = read(AUDIT), read(RUN), read(CHECK)
    paired = paired_data(audit, run, check)
    teachers = aligned_steps(run, audit, paired)
    corr, expert = (bound_record(k, ARCHIVES[k]) for k in (CORR, EXPERT))
    _, raw = verified_expert(394, "validation", audit, corr, expert)
    stats = audit["training_statistics"]["action"]
    raw_control(raw, paired, stats)
    tables = {
        e: {f"{s}_to_{t}": error_table((teachers[s], teachers[t], *paired[2:]), raw, stats, e)
            for s, t in PAIRS}
        for e in EPISODES
    }
    return {"lock": "43f7b56d992828fa2432d985af28e8de2fc3ae00",
            "scope": "Adjacent-checkpoint stress test on the same two teacher trajectories.",
            "phase_pairs": N ** 2, "full_xyz_mae": census(tables),
            "budgets": {str(k): compare(tables, k) for k in (6, 24)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print instead of comparing to the snapshot")
    args = parser.parse_args()
    result = replay()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    require(result == json.loads(SNAPSHOT.read_bytes()), "transfer snapshot mismatch")
    for count, scores in result["budgets"].items():
        print(f"{count} frames/episode: {scores['all_adjacent']['with_zero_hits']}/{result['phase_pairs']} "
              "phase pairs preserved all adjacent rankings and zero contrasts.")


if __name__ == "__main__":
    main()

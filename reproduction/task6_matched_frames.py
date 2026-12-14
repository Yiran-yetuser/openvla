"""Put the six archived task-6 generated commands and teacher predictions on one scale."""

import argparse
import json
from fractions import Fraction
from statistics import fmean

from reproduction.motion_evidence import require, vector
from reproduction.task6_token_controls import (
    AUDIT, CHECK, DIGESTS, EPISODES, KEYS, RESULTS, RUN, STAGES, decode_bin, paired_data, read,
)

SNAPSHOT = RESULTS / "task6_matched_frames_v1.json"


def bin_center(index, lo, hi):
    return lo + (index + 0.5) * (hi - lo) / 255


def recover_bin(action, lo, hi):
    """Recover a decoded *index* only; token IDs need not be identifiable."""
    require(lo < hi, "invalid scaling")
    index = round(255 * (action - lo) / (hi - lo) - 0.5)
    require(0 <= index <= 254 and abs(action - bin_center(index, lo, hi)) <= 1e-10, "off-grid AR command")
    return index


def matched_rows(teacher, ar, stats):
    rows = {}
    bounds = list(zip(stats["q01"][:3], stats["q99"][:3], strict=True))
    for key in sorted(STAGES):
        obs, record = ar[key], teacher[key]
        target = list(map(decode_bin, record["target_tokens"][:3]))
        forced = list(map(decode_bin, record["predicted_tokens"][:3]))
        raw = vector(obs["raw_action"], 7)
        gen = vector(obs["action"], 7)
        ar_bins = [recover_bin(gen[i], *bounds[i]) for i in range(3)]
        teacher_raw = [bin_center(forced[i], *bounds[i]) for i in range(3)]
        rows[key] = {
            "episode": key[0], "t": key[1],
            "teacher_abs_bins": [abs(forced[i] - target[i]) for i in range(3)],
            "ar_abs_bins": [abs(ar_bins[i] - target[i]) for i in range(3)],
            "teacher_raw_xyz_mae": fmean(abs(teacher_raw[i] - raw[i]) for i in range(3)),
            "ar_raw_xyz_mae": fmean(abs(gen[i] - raw[i]) for i in range(3)),
            "x_disagrees": forced[0] != ar_bins[0],
        }
    return rows


def summarize(teacher, matched, episodes):
    keys = sorted(k for k in KEYS if k[0] in episodes)
    absolute = sum(abs(decode_bin(teacher[k]["predicted_tokens"][i]) - decode_bin(teacher[k]["target_tokens"][i]))
                   for k in keys for i in range(3))
    subset = [matched[k] for k in keys if k in matched]
    return {
        "all_teacher": Fraction(absolute, 3 * len(keys)),
        "matched_teacher": Fraction(sum(sum(row["teacher_abs_bins"]) for row in subset), 3 * len(subset)),
        "matched_ar": Fraction(sum(sum(row["ar_abs_bins"]) for row in subset), 3 * len(subset)),
        "teacher_raw_xyz_mae": fmean(r["teacher_raw_xyz_mae"] for r in subset),
        "ar_raw_xyz_mae": fmean(r["ar_raw_xyz_mae"] for r in subset),
        "x_disagreements": sum(r["x_disagrees"] for r in subset),
    }


def decompose(before, after):
    """Arithmetic comparison, not causal effects. Compute before rounding."""
    a, matched, ar = (after[k] - before[k] for k in ("all_teacher", "matched_teacher", "matched_ar"))
    f, p = matched - a, ar - matched
    require(a + f + p == ar, "bin error accounting failed")
    return {
        "all_teacher_delta_A": a, "frame_subset_shift_F": f, "path_shift_P": p,
        "matched_teacher_delta": matched, "matched_ar_delta": ar,
        "reversal_on_teacher_subset": a < 0 < matched,
        "reversal_from_teacher_to_ar": matched < 0 < ar,
    }


def rounded(d):
    return {k: round(float(v), 8) if isinstance(v, (Fraction, float)) else v for k, v in d.items()}


def replay():
    audit = read(AUDIT)
    a, b, ar0, ar50, _ = paired_data(audit, read(RUN), read(CHECK))
    stats = audit["training_statistics"]["action"]
    first, last = matched_rows(a, ar0, stats), matched_rows(b, ar50, stats)

    def compare(episodes):
        x, y = summarize(a, first, episodes), summarize(b, last, episodes)
        return {"step0": rounded(x), "step50": rounded(y), "bin_changes": rounded(decompose(x, y))}

    return {
        "lock": "d15f1093659bb77619f6f8dde6b9c210c8786b08",
        "source_sha256": DIGESTS,
        "scope": "Post-hoc paired decoding comparison; not a causal attribution or a rollout.",
        "combined": compare(EPISODES),
        "by_episode": {str(e): compare([e]) for e in EPISODES},
        "frames": {label: [rounded(rows[k]) for k in sorted(rows)]
                   for label, rows in (("step0", first), ("step50", last))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print instead of comparing with the snapshot")
    args = parser.parse_args()
    result = replay()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    require(result == json.loads(SNAPSHOT.read_bytes()), "snapshot mismatch")
    print("Verified matched-frame diagnostic. XYZ mean absolute error in decoded bins:")
    for name in ("step0", "step50"):
        row = result["combined"][name]
        print(f"{name}: all teacher {row['all_teacher']:.3f}; six teacher {row['matched_teacher']:.3f}; "
              f"six AR {row['matched_ar']:.3f}; X disagreements {row['x_disagreements']}/6")


if __name__ == "__main__":
    main()

"""Recompute the locked Task 6 diagnostic using archived JSON and the standard library."""

import argparse
import json
import re
from bisect import bisect_right
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import fmean

from reproduction.motion_evidence import require, vector

RESULTS = Path(__file__).resolve().parent / "results"
SNAPSHOT = RESULTS / "task6_token_controls_v1.json"
AUDIT = "clean_task_split_audit_v1.json"
RUN = "clean_task_v1.json"
CHECK = "clean_task_verification_v1.json"
DIGESTS = {
    AUDIT: "ac28212331930ba991eabfb462f12558cc122e33d05d0145c8ac1fbcf906d41a",
    RUN: "6f50c115f7d0e01aff5d36dfe4c8bd984615348f8395c1aae9dffa20876dd25a",
    CHECK: "7643ffadef54d01a406bc342fab2fecfd3f3bb41ca31dc34dec682a11e5db1c4",
}
EPISODES = (394, 212)
KEYS = {(e, t) for e in EPISODES for t in range(123)}
STAGES = {(e, t) for e in EPISODES for t in (0, 61, 122)}
# Same 256 boundaries as ActionTokenizer; decode has only 255 centres.
EDGES = tuple(-1 + i * (2 / 255) for i in range(256))


def read(name):
    raw = (RESULTS / name).read_bytes()
    require(sha256(raw).hexdigest() == DIGESTS[name], f"archive changed: {name}")
    return json.loads(raw)


def encode(raw, stats):
    """Training normalization, not inverse prediction scaling. Gripper: -1=open."""
    vector(raw, 7)
    lo, hi = (vector(stats[k], 7) for k in ("q01", "q99"))
    require(all(a < b for a, b in zip(lo, hi)) and stats["mask"] == [True] * 6 + [False],
            "unexpected quantiles or mask")
    values = [2 * (raw[i] - lo[i]) / (hi[i] - lo[i] + 1e-8) - 1 for i in range(6)]
    values.append(1 - min(1, max(0, raw[-1])))
    return [32000 - bisect_right(EDGES, min(1, max(-1, v))) for v in values]


def decode_bin(token):
    return max(0, min(254, 32000 - token - 1))


def keyed(rows, expected):
    result = {}
    for r in rows:
        k = (r["episode_index"], r["timestep"])
        require(all(type(n) is int for n in k) and k not in result, "invalid or duplicate frame")
        result[k] = r
    require(result.keys() == expected, "missing or unexpected frame")
    return result


def validate_step(evaluation, step, fixed, stats):
    require(evaluation["step"] == step and evaluation["loader"] == "training_BF16_autocast"
            and evaluation["center_crop"] is False, "wrong checkpoint, loader or crop")
    v = evaluation["splits"]["validation"]
    teacher, ar = keyed(v["teacher_rows"], KEYS), keyed(v["autoregressive_rows"], STAGES)
    require(v["teacher_frames"] == len(teacher) and v["autoregressive_frames"] == len(ar),
            "inconsistent frame counts")
    for key, r in teacher.items():
        p, y = r["predicted_tokens"], r["target_tokens"]
        require(re.fullmatch("[0-9a-f]{64}", r["image_sha256"]), "bad frame hash")
        require(len(p) == len(y) == 7 and all(type(t) is int and t >= 0 for t in p + y)
                and all(31744 <= t < 32000 for t in y), "invalid action tokens")
        require(sum(a == b for a, b in zip(p, y)) / 7 == r["token_accuracy"], "bad row accuracy")
        if key in ar:
            obs = ar[key]
            vector(obs["action"], 7)
            require(obs["image_sha256"] == r["image_sha256"]
                    and obs["raw_action"] == fixed[key]["raw_action"]
                    and encode(obs["raw_action"], stats) == y, "mismatched AR frame or quantization")
    accuracy = fmean(r["token_accuracy"] for r in teacher.values())
    require(isclose(v["teacher_token_accuracy"], accuracy, rel_tol=0, abs_tol=1e-12), "bad accuracy")
    return teacher, ar


def paired_data(audit, run, check):
    spec = run["spec"]
    require(check["status"] == "verified_complete" and check["spec"] == spec
            and check["final_report_sha256"] == DIGESTS[RUN] and spec["audit_sha256"] == DIGESTS[AUDIT]
            and check["loss_records_verified"] == 50 and check["frame_identity_and_targets_verified"] is True
            and check["row_action_metrics_recomputed"] is True and check["evaluations"] == run["evaluations"],
            "archived verifier mismatch")
    require(spec["experiment"] == "clean_task_v1" and spec["optimizer_updates"] == 50
            and spec["center_crop"] is False and spec["nf4"] is True and spec["double_quant"] is False
            and spec["compute_dtype"] == "bfloat16" and spec["seed"] == 7, "pilot configuration mismatch")
    train, val = (audit["selection"][key] for key in ("train", "validation"))
    require(len(train) == 8 and [r["episode_index"] for r in train] == spec["train_episodes"]
            and [r["episode_index"] for r in val] == spec["validation_episodes"] == list(EPISODES)
            and all(r["eligible_frames"] == 123 for r in val)
            and len({r["content_sha256"] for r in train + val}) == 10
            and not set(spec["train_episodes"]).intersection(EPISODES)
            and audit["checks"]["train_only_statistics"] is True, "invalid episode split")
    fixed = keyed(audit["fixed_frames"]["validation"], STAGES)
    stats = audit["training_statistics"]["action"]
    evaluations = run["evaluations"]
    require([e["step"] for e in evaluations] == [0, 10, 25, 50], "unexpected checkpoints")
    a, ar0 = validate_step(evaluations[0], 0, fixed, stats)
    b, ar50 = validate_step(evaluations[-1], 50, fixed, stats)
    require(all(a[k][f] == b[k][f] for k in KEYS for f in ("target_tokens", "image_sha256")),
            "target or image changed across steps")
    zero = encode([0.0] * 6 + [-1.0], stats)[:3]
    return a, b, ar0, ar50, zero


def xyz_score(predictions, labels):
    """Exact IDs distinguish the two upper-end tokens even when bin loss is zero."""
    pairs = list(zip(predictions, labels, strict=True))
    errors = [sum(abs(decode_bin(p[i]) - decode_bin(y[i])) for p, y in pairs) for i in range(3)]
    hits = [sum(p[i] == y[i] for p, y in pairs) for i in range(3)]
    return {
        "frames": len(pairs),
        "xyz_exact_tokens": sum(hits),
        "xyz_exact_triples": sum(p[:3] == y[:3] for p, y in pairs),
        "xyz_abs_bin_sum": sum(errors),
        "xyz_bin_mae": round(sum(errors) / (3 * len(pairs)), 8),
        "x_exact_tokens": hits[0],
        "x_bin_mae": round(errors[0] / len(pairs), 8),
    }


def teacher_score(rows, keys):
    pred, target = ([rows[k][field] for k in keys] for field in ("predicted_tokens", "target_tokens"))
    correct = [sum(a[i] == b[i] for a, b in zip(pred, target)) for i in range(7)]
    return {
        **xyz_score(pred, target),
        "exact_per_axis": correct,
        "rotation_exact_tokens": sum(correct[3:6]),
        "gripper_exact_tokens": correct[6],
        "all_exact_tokens": sum(correct),
        "outside_action_vocabulary": sum(not 31744 <= t < 32000 for row in pred for t in row),
    }


def score_subset(data, keys):
    a, b, ar0, ar50, zero = data
    first, last = teacher_score(a, keys), teacher_score(b, keys)
    null = xyz_score([zero] * len(keys), [b[k]["target_tokens"] for k in keys])
    changes = {name: last[name] - first[name] for name in
               ("xyz_exact_tokens", "rotation_exact_tokens", "gripper_exact_tokens", "all_exact_tokens")}
    lag_keys = [(e, t) for e, t in keys if t > 0]
    y = [b[k]["target_tokens"] for k in lag_keys]
    prev = [b[e, t - 1]["target_tokens"] for e, t in lag_keys]
    current = [b[k]["predicted_tokens"] for k in lag_keys]
    stages = [k for k in keys if k in STAGES]

    def raw_mae(rows):
        return round(fmean(abs((rows[k]["action"][i] if rows else 0) - ar0[k]["raw_action"][i])
                           for k in stages for i in range(3)), 8)

    return {
        "teacher": {"step0": first, "step50": last, "zero": null, "net_correct": changes},
        "continuity": {"step50": xyz_score(current, y), "previous_expert": xyz_score(prev, y)},
        "ar_raw_xyz_mae": {"frames": len(stages), "step0": raw_mae(ar0),
                           "step50": raw_mae(ar50), "zero": raw_mae(None)},
    }


def passes(teacher):
    return all(teacher["step50"]["xyz_abs_bin_sum"] < teacher[other]["xyz_abs_bin_sum"]
               for other in ("step0", "zero"))


def replay():
    data = paired_data(read(AUDIT), read(RUN), read(CHECK))
    by_episode = {str(e): score_subset(data, [(e, t) for t in range(123)]) for e in EPISODES}
    decisions = {e: passes(row["teacher"]) for e, row in by_episode.items()}
    return {
        "lock": "b0841dbb3378a90178f5001b74814ff57e858892",
        "scope": "Task 6 fresh 50-update pilot; retrospective offline diagnostics, not policy success.",
        "source_sha256": DIGESTS,
        "zero_xyz_tokens": data[-1],
        "by_episode": by_episode,
        "combined": score_subset(data, sorted(KEYS)),
        "beats_both_per_episode": decisions,
        "primary_pass": all(decisions.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit recomputation instead of checking snapshot")
    args = parser.parse_args()
    result = replay()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    require(result == json.loads(SNAPSHOT.read_bytes()), "snapshot mismatch")
    print("Verified task 6 archival controls; primary pass:", result["primary_pass"])
    for episode, row in result["by_episode"].items():
        t = row["teacher"]
        print(f"Episode {episode}, teacher XYZ MAE (bins): step 0 {t['step0']['xyz_bin_mae']:.3f}, "
              f"step 50 {t['step50']['xyz_bin_mae']:.3f}, zero {t['zero']['xyz_bin_mae']:.3f}")
    print("Correct-token changes:", result["combined"]["teacher"]["net_correct"])
    print("Autoregressive raw XYZ MAE:", result["combined"]["ar_raw_xyz_mae"])


if __name__ == "__main__":
    main()

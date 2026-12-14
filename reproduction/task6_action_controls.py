"""CPU-only controls for archived continuous labels and measured gripper responses."""

import argparse
import json
from hashlib import sha256
from statistics import fmean
from struct import Struct

from reproduction.motion_evidence import require, vector
from reproduction.task6_matched_frames import bin_center, recover_bin
from reproduction.task6_token_controls import (
    AUDIT, CHECK, DIGESTS, RESULTS, RUN, decode_bin, encode, paired_data, read,
)

SNAPSHOT = RESULTS / "task6_action_controls_v1.json"
CORR = "expert_correspondence_v1.json"
EXPERT = "expert_replay_v1.json"
PILOT = "clean_task_closed_loop_v1.json"
ARCHIVES = {
    CORR: "f0f2a852e0f1fb11e7bade60e6366f525cbe23b21e851727874911a74f8b0272",
    EXPERT: "b6e0471cb57f7dd547592629020e859907cb941d94e3da0309d799e98bc5924a",
    PILOT: "02e978ab2fec3feaeaf07d5e7d1e8ef7b1421441f149f8e11bb84eba83473ea2",
}
PACK = Struct("<7f")
GAP_EPS = 0.001


def bound_record(path, digest):
    """Only the tracked child records identified by the pinned parent reports."""
    file = RESULTS / path
    require(file.resolve().is_relative_to(RESULTS.resolve()), "unrelated path")
    raw = file.read_bytes()
    require(sha256(raw).hexdigest() == digest, f"digest mismatch: {path}")
    return json.loads(raw)


def trace_file(path, digest):
    require(path.startswith("reproduction/results/"), "unexpected trace location")
    return bound_record(path.removeprefix("reproduction/results/"), digest)


def one(rows, **query):
    matches = [r for r in rows if all(r[k] == v for k, v in query.items())]
    require(len(matches) == 1, "missing or duplicated manifest entry")
    return matches[0]


def check_sequence(rows, count):
    require(len(rows) == count and all(type(r["step"]) is int and r["step"] == t for t, r in enumerate(rows)),
            "trace length or step mismatch")
    for row in rows:
        require(vector(row["simulator_action"], 7)[-1] in (-1, 1), "invalid gripper sign")
        vector(row["gripper_qpos"], 2)


def verified_expert(eid, split, audit, correspondence, report):
    entry = one(report["results"], episode_index=eid)
    match = one(correspondence["matches"], episode_index=eid)
    source = one(audit["selection"][split], episode_index=eid)
    trace = trace_file(entry["trace_file"], entry["trace_sha256"])
    require(match["exact_unique_full_action_match"] is True
            and match["tfds_content_sha256"] == source["content_sha256"]
            and match["partition"] == entry["partition"] == split and trace["episode_index"] == eid
            and trace["success"] is entry["success_at_end"] is True
            and all(trace[k] == entry[k] == match[k] for k in ("demo_name", "initial_state_sha256")),
            "expert correspondence mismatch")
    rows = trace["actions"]
    check_sequence(rows, entry["action_count"])
    require(len(rows) == source["total_frames"] == match["tfds_action_count"] == source["eligible_frames"] + 1
            and [r["original_action_index"] for r in rows] == match["kept_original_indices"],
            "expert order mismatch")
    packed = b"".join(PACK.pack(*r["simulator_action"]) for r in rows)
    require(sha256(packed).hexdigest() == entry["action_sha256_f32"] == match["action_sha256_f32"],
            "expert command sequence mismatch")
    return rows, [list(v) for v in PACK.iter_unpack(packed)]


def raw_control(raw, paired, stats):
    """Attach labels only, never reconstructed images, to validation demonstration 394."""
    a, b, ar0, ar50, _ = paired
    require(len(raw) == 124, "need the full action sequence including terminal")
    labels = raw[:-1]
    for t, label in enumerate(labels):
        k = (394, t)
        require(encode(label, stats) == a[k]["target_tokens"] == b[k]["target_tokens"],
                f"token mismatch at t={t}")
        if k in ar0:
            require(ar0[k]["raw_action"] == ar50[k]["raw_action"] == label, "raw stage mismatch")
    lo, hi = stats["q01"], stats["q99"]

    def loss(rows, field, times):
        def error(t, i):
            prediction = 0
            if rows is not None:
                token = rows[394, t][field][i]
                prediction = bin_center(decode_bin(token), lo[i], hi[i])
            return abs(prediction - labels[t][i])

        return fmean(error(t, i) for t in times for i in range(3))

    def score(times):
        results = {
            "step0": loss(a, "predicted_tokens", times),
            "step50": loss(b, "predicted_tokens", times),
            "zero": loss(None, None, times),
            "decoded_label": loss(a, "target_tokens", times),
        }
        return {
            "frames": len(times),
            "outside_training_quantiles_xyz": [sum(not lo[i] <= labels[t][i] <= hi[i] for t in times)
                                               for i in range(3)],
            "mae": {key: round(value, 8) for key, value in results.items()},
            "beats_both": results["step50"] < min(results["step0"], results["zero"]),
        }

    return {"all_eligible": score(range(123)), "fixed_stages": score((0, 61, 122))}


def policy_conversion(rows, stats):
    """Require all seven decoded values to lie on the correct grid before sign conversion."""
    wrong_sign_matches = 0
    for row in rows:
        p, sim = (vector(row[k], 7) for k in ("policy_action", "simulator_action"))
        require(p[:6] == sim[:6], "motion changed between policy and simulator")
        for i in range(6):
            recover_bin(p[i], stats["q01"][i], stats["q99"][i])
        recover_bin(p[6], -1, 1)
        require(p[6] != 0.5, "ambiguous gripper command")
        expected = -1 if p[6] > 0.5 else 1
        require(sim[6] == expected, "gripper polarity mismatch")
        wrong_sign_matches += sim[6] == -expected
    return {"checked": len(rows), "reversed_sign_matches": wrong_sign_matches}


def response(rows):
    """Gap is a joint-coordinate proxy from observations BEFORE each command."""
    signs = [r["simulator_action"][-1] for r in rows]
    gap = [abs(r["gripper_qpos"][0] - r["gripper_qpos"][1]) for r in rows]
    events = []
    for t in range(1, len(rows)):
        sign = signs[t]
        if sign == signs[t - 1]:
            continue
        event = {"step": t, "direction": "open" if sign == -1 else "close"}
        if (t < 3 or t + 3 >= len(rows) or signs[t - 3:t] != [-sign] * 3
                or signs[t:t + 3] != [sign] * 3):
            event["response"] = "excluded"
        else:
            aligned = -sign * (gap[t + 3] - gap[t])
            event["aligned_gap_delta"] = round(aligned, 8)
            event["response"] = "agree" if aligned > GAP_EPS else "oppose" if aligned < -GAP_EPS else "flat"
        events.append(event)
    counts = {label: sum(e["response"] == label for e in events)
              for label in ("agree", "oppose", "flat", "excluded")}
    directions = {e["direction"] for e in events if e["response"] == "agree"}
    eligible = len(events) - counts["excluded"]
    return {"events": events, "counts": counts, "eligible": eligible,
            "both_directions_no_opposition": len(directions) == 2 and counts["oppose"] == 0,
            "strict_majority": eligible > 0 and counts["agree"] * 2 > eligible}


def policy_controls(pilot, audit, check):
    require(pilot["status"] == "bounded_comparison_complete"
            and pilot["snapshot_sha256"] == check["snapshots"]["50"]["sha256"]
            and pilot["task_id"] == 6 and pilot["instruction"] == audit["task_instruction"]
            and pilot["rollouts"] == 4 and pilot["optimizer_updates"] == 0, "wrong pilot")
    controls, states = {}, {}
    for arm in ("default", "compatible"):
        for trial in (0, 1):
            entry = one(pilot["paths"][arm]["rows"], trial=trial)
            trace = trace_file(entry["file"], entry["sha256"])
            require(trace["task_id"] == 6 and trace["trial"] == trial and trace["error"] is None
                    and trace["success"] is entry["success"] and trace["seed"] == 7
                    and trace["checkpoint"] == pilot["checkpoint"] and trace["instruction"] == pilot["instruction"]
                    and trace["center_crop"] is trace["double_quant"] is False
                    and trace["prepare_for_kbit_inference"] is trace["bf16_autocast"] is (arm == "compatible"),
                    "pilot setup mismatch")
            rows = trace["actions"]
            check_sequence(rows, 220)
            initial = (trace["init_state_sha256"], rows[0]["image_sha256"])
            require(initial == (entry["init_state_sha256"], entry["first_image_sha256"])
                    and states.setdefault(trial, initial) == initial, "unpaired initial condition")
            controls[f"{arm}_{trial}"] = {
                "conversion": policy_conversion(rows, audit["training_statistics"]["action"]),
                "response": response(rows),
            }
    return controls


def replay():
    audit, run, check = read(AUDIT), read(RUN), read(CHECK)
    paired = paired_data(audit, run, check)
    correspondence, report, pilot = (bound_record(k, ARCHIVES[k]) for k in (CORR, EXPERT, PILOT))
    require(correspondence["status"] == "verified_unique_full_action_correspondence"
            and correspondence["split_audit_sha256"] == DIGESTS[AUDIT]
            and report["correspondence_sha256"] == ARCHIVES[CORR]
            and report["hdf5_sha256"] == correspondence["source_hdf5_sha256"]
            and report["task_id"] == 6 and report["instruction"] == audit["task_instruction"],
            "wrong expert source")
    expert = {}
    for eid, split in ((185, "train"), (394, "validation")):
        rows, labels = verified_expert(eid, split, audit, correspondence, report)
        expert[str(eid)] = response(rows)
        if eid == 394:
            raw = raw_control(labels, paired, audit["training_statistics"]["action"])
    policies = policy_controls(pilot, audit, check)
    positive = all(row["both_directions_no_opposition"] for row in expert.values())
    enough = all(row["response"]["eligible"] for row in policies.values())
    majority = all(row["response"]["strict_majority"] for row in policies.values())
    return {
        "lock": "73febd046c8dd6ca35b83ae43faca187739cad1d",
        "scope": "Archived action-only checks. No model execution, new images or simulator runs.",
        "input_sha256": {**DIGESTS, **ARCHIVES},
        "episode394_raw_xyz": raw,
        "expert_controls": expert,
        "pilot": policies,
        "expert_direction_check": positive,
        "response_support": "insufficient" if not (positive and enough) else "pass" if majority else "fail",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print instead of comparing to snapshot")
    args = parser.parse_args()
    result = replay()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    require(result == json.loads(SNAPSHOT.read_bytes()), "action snapshot mismatch")
    print("Episode 394, teacher raw XYZ MAE:", result["episode394_raw_xyz"]["all_eligible"]["mae"])
    print("Expert positive controls:", result["expert_direction_check"])
    for key, pilot in result["pilot"].items():
        print(key, pilot["conversion"], pilot["response"]["counts"])
    print("Joint response support:", result["response_support"])


if __name__ == "__main__":
    main()

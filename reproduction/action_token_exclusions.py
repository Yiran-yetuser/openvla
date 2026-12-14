"""Conditional exclusions, not detections, for four pinned task-6 action traces."""

import argparse
import json
import math
from hashlib import sha256

from reproduction.action_token_witnesses import PIN, ROOT, SOURCE_SHA, numeric_contract, source_method
from reproduction.motion_evidence import require
from reproduction.task6_action_controls import ARCHIVES, PILOT, bound_record, policy_controls
from reproduction.task6_matched_frames import recover_bin
from reproduction.task6_token_controls import AUDIT, CHECK, DIGESTS, RESULTS, RUN, paired_data, read

SNAPSHOT = RESULTS / "action_token_exclusions_v1.json"
TOKENIZER_SHA = "fdc98fcbf5b0926ef2181db71946d23ffbfa052cf8443dc933d52c42a191352c"


def parse_trace(raw):
    def finite(text):
        value = float(text)
        require(math.isfinite(value), "non-finite JSON number")
        return value

    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    return json.loads(raw, parse_constant=finite, parse_float=finite, object_pairs_hook=unique)


def decoded_indices(row, contract):
    """Recover grid positions, not token IDs, from PRE-conversion policy commands."""
    policy = row["policy_action"]
    contract.verify_simulator(contract.expected_simulator(policy), row["simulator_action"])
    limits = list(zip(contract.low[:6], contract.high[:6])) + [(-1., 1.)]
    return tuple(recover_bin(x, lo, hi) for x, (lo, hi) in zip(policy, limits, strict=True))


def necessary(indices):
    require(len(indices) == 7 and all(type(i) is int and 0 <= i <= 254 for i in indices), "invalid decoded bins")
    top_grip = indices[6] == 254
    ks = [k for k in range(1, 7) if top_grip and indices[6 - k] == 254]
    return {
        "possible_short_lengths": ks,
        "short_stop": bool(ks),
        "top_gripper": top_grip,
        "motion_boundary": any(i in (0, 254) for i in indices[:6]),
        "any_boundary": any(i in (0, 254) for i in indices),
    }


def counts(rows):
    def split(n):
        return {"not_excluded": n, "excluded": len(rows) - n}
    return {
        "commands": len(rows),
        "short_stop": split(sum(r["short_stop"] for r in rows)),
        "short_by_k_not_disjoint": {str(k): sum(k in r["possible_short_lengths"] for r in rows)
                                    for k in range(1, 7)},
        "terminal_low_id": split(sum(r["top_gripper"] for r in rows)),
        "any_selected_non_action_id": split(sum(r["any_boundary"] for r in rows)),
        "any_selected_non_action_motion_id": split(sum(r["motion_boundary"] for r in rows)),
    }


def replay():
    source_method()
    require(sha256((ROOT / "prismatic/vla/action_tokenizer.py").read_bytes()).hexdigest() == TOKENIZER_SHA,
            "tokenizer source mismatch")
    audit, run, check = read(AUDIT), read(RUN), read(CHECK)
    teacher, _, ar0, _, _ = paired_data(audit, run, check)
    # A raw open label becomes exactly 1; digitization against 256 inclusive edges is 256.
    open_ids = [teacher[key]["target_tokens"][-1] for key in ar0 if ar0[key]["raw_action"][-1] == -1]
    require(open_ids and {t + 256 for t in open_ids} == {32000}, "training tokenizer convention mismatch")
    contract = numeric_contract()
    pilot = bound_record(PILOT, ARCHIVES[PILOT])
    policy_controls(pilot, audit, check)
    reports, all_rows, first_rows, digests = {}, [], [], {}
    for arm in ("default", "compatible"):
        entries = pilot["paths"][arm]["rows"]
        require(len(entries) == 2, "wrong number of trials")
        for meta in entries:
            path = meta["file"].removeprefix("reproduction/results/")
            raw = (RESULTS / path).read_bytes()
            require(sha256(raw).hexdigest() == meta["sha256"], "trace digest mismatch")
            digests[path] = meta["sha256"]
            trace = parse_trace(raw)
            key = f"{arm}_{trace['trial']}"
            require(key not in reports and len(trace["actions"]) == 220, "bad trace coverage")
            rows = [necessary(decoded_indices(row, contract)) for row in trace["actions"]]
            reports[key] = {"summary": counts(rows), "first_command": rows[0]}
            all_rows.extend(rows)
            first_rows.append(rows[0])
    require(len(all_rows) == 880 and len(first_rows) == 4 and len(digests) == 4, "bad cohort")
    return {
        "lock": "8370f6ca805fc69c3608a0e36421651cf4f6d862",
        "scope": "Necessary-condition counts only. No observed token stream, EOS, or causal conclusion.",
        "historical_short_stop_count": None,
        "short_stop_assumptions": [
            "Effective decoder vocabulary 32000, 256 edges, recorded LIBERO action mapping.",
            "One prompt ending in 29871 plus 1 through 6 fresh IDs; no padding or generation postprocessing.",
            "A low EOS ID (<31744) at the end of the returned sequence.",
        ],
        "training_vocab_from_open_labels": 32000,
        "input_sha256": {**DIGESTS, PILOT: ARCHIVES[PILOT], **digests,
                         "modeling_prismatic.py": SOURCE_SHA, "action_tokenizer.py": TOKENIZER_SHA},
        "action_contract": PIN, "traces": reports,
        "all_commands": counts(all_rows), "first_commands_only": counts(first_rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = replay()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    require(result == json.loads(SNAPSHOT.read_bytes()), "exclusion snapshot mismatch")
    print("Conditional checks only; no generated IDs available, no detections.")
    for name, row in result["traces"].items():
        print(name, row["summary"]["short_stop"], "first command not excluded:", row["first_command"]["short_stop"])
    print("All policy commands:", result["all_commands"]["short_stop"])


if __name__ == "__main__":
    main()

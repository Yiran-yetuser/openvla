"""Replay an archived experiment on the CPU. No training, weights or simulator.

Run from the repository root: python3 -m reproduction.replay_libero_evidence
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from reproduction.motion_evidence import NEAR_ZERO, compare_frames, compare_traces, require

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reproduction" / "results"
SNAPSHOT = RESULTS / "libero_replay_v1.json"
TASKS = range(10)
STATES = range(50)
TRACE_PREFIX = {
    "adapter": "sim_local_full3500/EVAL-libero_spatial-openvla-2026_10_01-02_04_18--diagnostic_full3500_task0",
    "official": "sim_official/EVAL-libero_spatial-openvla-2026_10_01-03_01_26--diagnostic_official_task0",
}


def check_parser(report, names, counts):
    """Validate a per-process summary, without trusting its final success rate."""
    rows = report["tasks"]
    require(report["suite"] == "libero_spatial" and not report["runtime_errors"]
            and report["pending_trial"] is None and not report["pending_total_summary"],
            "unfinished record or simulator error")
    require([r["task"].lower().replace(" ", "_") for r in rows] == names, "task identity mismatch")
    require([r["episodes"] for r in rows] == counts, "per-task counts changed")
    for row in rows:
        n, wins = row["episodes"], row["successes"]
        require(type(wins) is int and 0 <= wins <= n, "invalid success count")
        full = n == report["trials_per_task"]
        require(row["summary_verified"] is full and (not full or row["success_rate"] == wins / n),
                "inconsistent task summary")
    require(report["episodes"] == sum(counts) and report["successes"] == sum(r["successes"] for r in rows),
            "inconsistent process totals")
    summaries = sum(row["summary_verified"] for row in rows)
    complete = report["expected_tasks"] == summaries == len(rows)
    rate = report["successes"] / report["episodes"]
    require(report["completed_task_summaries"] == summaries
            and report["status"] == ("complete" if complete else "incomplete")
            and report["interim_success_rate"] == rate
            and report["final_success_rate"] == (rate if complete else None), "invalid process summary")
    return [r["successes"] for r in rows]


def check_metric(metric, names, wins):
    """Compare recomputed per-task counts with the published suite metric."""
    rows = metric["per_task"]
    require([row["task_id"] for row in rows] == list(TASKS)
            and [row["canonical_task"] for row in rows] == names, "misaligned metric rows")
    for row, count in zip(rows, wins, strict=True):
        require(row["episodes"] == 50 and row["successes"] == count and row["success_rate"] == count / 50,
                "wrong task score")
    require(metric["suite"] == "libero_spatial" and metric.get("episodes", metric.get("score_episodes")) == 500
            and metric["successes"] == sum(wins) and metric["success_rate"] == sum(wins) / 500,
            "wrong suite score")


def verify_coverage(segments):
    """Exactly one owner per (task, state). Lengths alone cannot detect overlap."""
    seen = Counter()
    for task, start, stop in segments:
        require(all(type(x) is int for x in (task, start, stop)) and task in TASKS
                and 0 <= start < stop <= 50, "invalid task or half-open state range")
        seen.update((task, state) for state in range(start, stop))
    expected = {(task, state) for task in TASKS for state in STATES}
    require(set(seen) == expected and all(n == 1 for n in seen.values()), "state overlap or missing state")
    return len(seen)


def local_ledger(merged, provenance, names):
    sources = merged["source_runs"]
    before, prefix, tail = (sources[k]["parser_report"] for k in ("prior", "completion_prefix", "continuation"))
    before_wins = check_parser(before, names[:8], [50] * 7 + [32])
    prefix_wins = check_parser(prefix, names[7:], [50, 50, 25])
    tail_wins = check_parser(tail, names[9:], [25])

    # Only whole tasks from the first process count. Exclusion is independent
    # of the number of successes in the superseded task-7 prefix.
    wins = before_wins[:7] + prefix_wins[:2] + [prefix_wins[2] + tail_wins[0]]
    ledger = merged["rollout_ledger"]
    p, t = ledger["completion_process_segments"]
    ranges = [p["task_9_state_range"], t["task_9_state_range"]]
    segments = [(i, 0, 50) for i in range(7)]
    segments.extend((i, *p[f"task_{i}_state_range"]) for i in (7, 8, 9))
    segments.append((9, *ranges[1]))
    scored = verify_coverage(segments)
    require([stop - start for _, start, stop in segments[-4:]] == [50, 50, 25, 25],
            "segment sizes do not match parsed rows")
    cfg = sources["continuation"]["run_config"]
    require(cfg["task_ids"] == [9] and cfg["initial_state_offset"] == ranges[1][0]
            and cfg["num_trials_per_task"] == 25 and cfg["bnb_double_quant"] is True
            and cfg["pretrained_checkpoint"] == provenance["checkpoint"]["adapter_path"],
            "continuation does not match the recorded adapter or state offset")
    require(ranges == merged["metric"]["per_task"][-1]["state_index_ranges"]
            and ranges[1] == provenance["continuation_run"]["initial_state_index_range"]
            and all(p[f"task_{i}_state_range"] == provenance["completion_run"]["initial_state_index_ranges"][str(i)]
                    for i in (7, 8, 9)), "conflicting range records")
    executed = sum(r["episodes"] for r in (before, prefix, tail))
    excluded = before["tasks"][-1]["episodes"]
    require(executed == ledger["actual_rollouts_executed"] == scored + excluded
            and scored == ledger["valid_unique_score_rollouts"]
            and excluded == ledger["excluded_partial_rollouts"]
            and [p["rollouts"], t["rollouts"]] == [prefix["episodes"], tail["episodes"]],
            "wrong execution budget")
    check_metric(merged["metric"], names, wins)
    archive = provenance["local_full_eval"]
    require(archive["metric"] == merged["metric"] and archive["rollout_ledger"] == ledger
            and archive["source_runs"] == {k: v["source"] for k, v in sources.items()},
            "local provenance drift")
    return {"executed": executed, "excluded": excluded, "scored": scored,
            "successes": sum(wins), "per_task_successes": wins, "task9_ranges": ranges}


def paired_outcomes(paired, names):
    labels = Counter()
    rows = paired["per_task"]
    for i, row in zip(TASKS, rows, strict=True):
        require(row["task_id"] == i and row["canonical_task"] == names[i] and row["initial_state_index"] == 0,
                "unmatched paired state")
        off, on = row["double_quant_false_success"], row["double_quant_true_success"]
        require(type(off) is bool and type(on) is bool, "invalid paired outcome")
        label = ("both_success" if off and on else "false_only_success" if off else
                 "true_only_success" if on else "both_failure")
        require(row["outcome"] == label, "invalid outcome label")
        labels[label] += 1
    totals = {"paired_states": len(rows),
              "double_quant_false_successes": labels["both_success"] + labels["false_only_success"],
              "double_quant_true_successes": labels["both_success"] + labels["true_only_success"],
              **{k: labels[k] for k in ("both_success", "both_failure", "false_only_success", "true_only_success")}}
    require(totals == paired["totals"], "paired outcomes disagree with the totals")
    return totals


def audit_suites(official, merged, paired, provenance, manifest):
    names = [r["canonical_task"] for r in merged["task_id_map"]]
    require(len(set(names)) == len(names) == len(TASKS)
            and [r["task_id"] for r in merged["task_id_map"]] == list(TASKS), "bad task map")
    require(official["task_map_source"] == paired["task_map_source"]
            and official["task_map_source"]["sha256"] == merged["task_map_source"]["file_sha256"],
            "task map hashes disagree")
    control = provenance["official_checkpoint_control"]
    cfg = official["run_config"]
    train, local = provenance["local_training_run"], provenance["evaluation_configuration"]
    requested = control["requested_configuration"]
    require(requested["quant_type"] == local["quant_type"] == "nf4"
            and requested["compute_dtype"] == local["compute_dtype"] == "bfloat16"
            and requested["double_quant"] is False and cfg["seed"] == local["seed"] == 7
            and cfg["center_crop"] is local["center_crop"] is True
            and cfg["load_in_4bit"] is local["load_in_4bit"] is True
            and cfg["initial_state_offset"] == 0 and cfg["num_trials_per_task"] == 50
            and cfg["task_ids"] is None and cfg["bnb_double_quant"] is False
            and train["double_quant"] is False and local["double_quant"] is True, "configuration drift")
    require(manifest["revision"] == control["revision"] == paired["checkpoint"]["revision"]
            == official["checkpoint_manifest"]["revision"]
            and cfg["pretrained_checkpoint"] == control["checkpoint_path"] == paired["checkpoint"]["path"]
            and sum(f["bytes"] for f in manifest["files"]) == manifest["total_bytes"] == control["manifest_bytes"],
            "official checkpoint metadata mismatch")
    require(official["source_log"] == paired["source_logs"]["double_quant_false_full_suite"]
            and official["source_log"]["sha256"] == control["eval_log_sha256"]
            and control["metric"] == official["metric"]
            and control["paired_quantization_followup"]["per_task"] == paired["per_task"],
            "official source or provenance drift")
    wins = check_parser(official["parser_report"], names, [50] * 10)
    check_metric(official["metric"], names, wins)
    return {
        "seed": cfg["seed"],
        "official_dq_off": {"successes": sum(wins), "scored": 500, "per_task_successes": wins},
        "adapter_dq_on": local_ledger(merged, provenance, names),
        "adapter_training_dq_off": {k: train[k] for k in ("dataset_trajectories", "optimizer_updates")},
        "official_state0_dq_pairs": paired_outcomes(paired, names),
    }


def replay():
    fingerprints = {}

    def read(name):
        raw = (RESULTS / name).read_bytes()
        fingerprints[name] = sha256(raw).hexdigest()
        return json.loads(raw)

    local = read("full3500_diagnostic_v1.json")
    official = read("official_diagnostic_v1.json")
    frames = compare_frames(local, official)
    traces = {(arm, i): read(f"{prefix}--task0-trial{i}.json")
              for arm, prefix in TRACE_PREFIX.items() for i in (0, 1)}
    checkpoints = {"adapter": local["checkpoint"], "official": official["checkpoint"]}
    paired = compare_traces(traces, checkpoints, frames["adapter_mode"]["xyz"])
    require({r["instruction"] for r in local["rows"]}.isdisjoint(t["instruction"] for t in traces.values()),
            "trace instruction overlaps the sampled training instructions")
    suites = audit_suites(*(read(name + ".json") for name in (
        "official_full_eval_audit_v1", "full_eval_merged_audit_v1", "official_dq_pair_audit_v1",
        "full_eval_provenance_v1", "official_checkpoint_manifest")))
    return {"schema": 1, "scope": "Archived diagnostics + suite summaries; no new rollouts or causal estimate.",
            "near_zero_strictly_below": NEAR_ZERO, "training_frames": frames,
            "diagnostic_task0_dq_off": paired, "suite_summaries": suites, "input_sha256": fingerprints}


def verify_official_logs(directory):
    """Optional: replay the two completed official logs, not the interrupted runs."""
    from reproduction.audit_official_double_quant_pair import (
        config_from, first_trial_outcomes, normalize, selected_ids,
    )
    from reproduction.libero_eval_results import parse_eval_text

    audit = json.loads((RESULTS / "official_full_eval_audit_v1.json").read_bytes())
    paired = json.loads((RESULTS / "official_dq_pair_audit_v1.json").read_bytes())
    for arm, n in (("double_quant_false_full_suite", 50), ("double_quant_true_paired", 1)):
        meta = paired["source_logs"][arm]
        path = directory / Path(meta["path"]).name
        require(path.is_file(), f"original log not available: {path.name}")
        raw = path.read_bytes()
        require(len(raw) == meta["bytes"] and sha256(raw).hexdigest() == meta["sha256"],
                f"{arm}: log hash mismatch")
        text = raw.decode("utf-8")
        parsed = parse_eval_text(text, expected_tasks=10, trials_per_task=n)
        require(parsed["status"] == "complete" and selected_ids(text, n, arm) == list(TASKS),
                f"{arm}: incomplete suite")
        if n == 50:
            require(parsed == audit["parser_report"], "raw control log disagrees with published counts")
        expected = dict(audit["run_config"])
        if n == 1:
            expected.update({k: v["double_quant_true"] for k, v in paired["observed_config_differences"].items()})
        require(config_from(text, arm) == expected, f"{arm}: config mismatch")
        outcomes = first_trial_outcomes(text, arm)
        field = "double_quant_false_success" if n == 50 else "double_quant_true_success"
        require(len(outcomes) == 10 * n and all(
            outcomes[normalize(r["canonical_task"]), 1] == r[field] for r in paired["per_task"]
        ), f"{arm}: paired outcomes disagree")
    loader = ROOT / "experiments" / "robot" / "openvla_utils.py"
    require(sha256(loader.read_bytes()).hexdigest() == paired["evaluator_code"]["nf4_bf16_loader_sha256"],
            "NF4 loader differs from the audited source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a fresh calculation instead of checking the snapshot")
    parser.add_argument("--official-logs", type=Path, metavar="DIR",
                        help="also validate the original official control and pilot logs, if available")
    args = parser.parse_args()
    result = replay()
    if args.official_logs is not None:
        verify_official_logs(args.official_logs)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    require(result == json.loads(SNAPSHOT.read_bytes()), "evidence differs from the tracked snapshot")
    frames, suites = result["training_frames"], result["suite_summaries"]
    if args.official_logs is not None:
        print("Reparsed official control (500 trials) and paired pilot (10 trials); loader SHA-256 matched.")
    print(f"Verified {len(result['input_sha256'])} files; replay only (no simulation).")
    for key in ("official_dq_off", "adapter_dq_on"):
        arm = suites[key]
        print(f"{key}: {arm['successes']}/{arm['scored']} scored")
    a = frames["arms"]["adapter"]
    print(f"Training frames: adapter XYZ MAE {a['xyz_mae']:.4f}, zero {frames['zero_xyz_mae']:.4f}; "
          f"adapter beats zero on {a['beats_zero_frames']}/{frames['frames']}.")
    print(f"Exact repeated XYZ: {frames['adapter_mode']['frames']}/{frames['frames']} training frames.")
    for row in result["diagnostic_task0_dq_off"]:
        t = row["adapter"]
        print(f"Task 0 diagnostic state {row['initial_state']}: same XYZ {t['exact_offline_mode']}/{t['commands']}; "
              f"max sampled excursion {t['max_sampled_eef_excursion_mm']:.2f} mm.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(f"Evidence check failed: {exc}") from exc

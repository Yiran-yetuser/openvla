"""CPU-only regressions and synthetic negative controls for the evidence replay."""

import json
import unittest

from reproduction.motion_evidence import compare_frames, compare_traces, trace_summary
from reproduction.replay_libero_evidence import (
    RESULTS, SNAPSHOT, TASKS, TRACE_PREFIX, audit_suites, local_ledger, paired_outcomes, replay, verify_coverage,
)


def load(name):
    return json.loads((RESULTS / (name + ".json")).read_bytes())


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.local = load("full3500_diagnostic_v1")
        self.official = load("official_diagnostic_v1")

    def test_reordering_does_not_change_matching(self):
        expected = compare_frames(self.local, self.official)
        self.official["rows"].reverse()
        self.assertEqual(expected, compare_frames(self.local, self.official))
        self.assertEqual(expected["adapter_mode"]["frames"], 16)
        self.assertEqual(expected["arms"]["adapter"]["beats_zero_frames"], 10)

    def test_duplicate_key_rejected_even_with_different_images(self):
        self.official["rows"][1]["t"] = 0
        with self.assertRaisesRegex(ValueError, "duplicate frame"):
            compare_frames(self.local, self.official)

    def test_wrong_pair_rejected(self):
        for field, value in (("image_sha256", "0" * 64), ("raw_target", [0] * 7)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"unmatched {field}"):
                other = load("official_diagnostic_v1")
                other["rows"][0][field] = value
                compare_frames(self.local, other)

    def test_mixed_quantization_rejected(self):
        self.local["quantization"]["double_quant"] = True
        with self.assertRaisesRegex(ValueError, "quantization"):
            compare_frames(self.local, self.official)

    def test_invalid_command_rejected(self):
        for value in (float("nan"), True, 100.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.local["rows"][0]["adapter"]["action"][1] = value
                compare_frames(self.local, self.official)


def toy_trace():
    return {
        "error": None, "success": False,
        "actions": [{"step": i, "simulator_action": [v] + [0] * 6, "eef_pos": [0, 0, i / 1000]}
                    for i, v in enumerate([0, 0.01, 0.02, 0])],
    }


class TraceTests(unittest.TestCase):
    def test_threshold_exact_mode_and_position_are_distinct(self):
        row = trace_summary(toy_trace(), (0, 0, 0))
        self.assertEqual(row["exact_offline_mode"], 2)
        self.assertEqual(row["near_zero"], 3)
        self.assertEqual(row["longest_near_zero_run"], 2)
        self.assertEqual(row["max_sampled_eef_excursion_mm"], 3)

    def test_missing_step(self):
        trace = toy_trace()
        trace["actions"].pop(1)
        with self.assertRaisesRegex(ValueError, "missing or duplicated"):
            trace_summary(trace, None)

    def test_runtime_error_is_not_a_policy_failure(self):
        trace = toy_trace()
        trace["error"] = "synthetic exception"
        with self.assertRaisesRegex(ValueError, "simulator error"):
            trace_summary(trace, None)

    def test_incompatible_first_observation(self):
        traces = {(name, i): load(f"{prefix}--task0-trial{i}")
                  for name, prefix in TRACE_PREFIX.items() for i in (0, 1)}
        checkpoints = {name: traces[name, 0]["checkpoint"] for name in TRACE_PREFIX}
        traces["official", 0]["actions"][0]["eef_pos"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "initial observations"):
            compare_traces(traces, checkpoints, (0, 0, 0))


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.merged = load("full_eval_merged_audit_v1")
        self.provenance = load("full_eval_provenance_v1")
        self.names = [t["canonical_task"] for t in self.merged["task_id_map"]]

    def test_five_hundred_rows_can_mask_one_overlap_and_one_gap(self):
        good = [(i, 0, 50) for i in TASKS if i != 9] + [(9, 0, 25), (9, 25, 50)]
        self.assertEqual(verify_coverage(good), 500)
        with self.assertRaisesRegex(ValueError, "overlap"):
            verify_coverage(good[:-1] + [(9, 24, 49)])

    def test_superseded_success_is_not_counted(self):
        # Synthetic mutation in memory only: the excluded launch did not
        # actually have this success. Exclusion must not depend on outcome.
        report = self.merged["source_runs"]["prior"]["parser_report"]
        report["tasks"][-1]["successes"] += 1
        report["successes"] += 1
        report["interim_success_rate"] = report["successes"] / report["episodes"]
        result = local_ledger(self.merged, self.provenance, self.names)
        self.assertEqual((result["executed"], result["scored"], result["successes"]), (532, 500, 5))

    def test_wrong_resume_offset(self):
        self.merged["source_runs"]["continuation"]["run_config"]["initial_state_offset"] = 0
        with self.assertRaisesRegex(ValueError, "state offset"):
            local_ledger(self.merged, self.provenance, self.names)

    def test_pilot_cannot_borrow_another_state(self):
        paired = load("official_dq_pair_audit_v1")
        paired["per_task"][0]["initial_state_index"] = 1
        with self.assertRaisesRegex(ValueError, "unmatched paired state"):
            paired_outcomes(paired, self.names)

    def test_relabelled_control_is_rejected(self):
        official = load("official_full_eval_audit_v1")
        official["run_config"]["bnb_double_quant"] = True
        with self.assertRaisesRegex(ValueError, "configuration"):
            audit_suites(official, self.merged, load("official_dq_pair_audit_v1"),
                         self.provenance, load("official_checkpoint_manifest"))

    def test_archived_snapshot(self):
        self.assertEqual(replay(), json.loads(SNAPSHOT.read_bytes()))


if __name__ == "__main__":
    unittest.main()

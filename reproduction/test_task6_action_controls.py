"""Recorded and synthetic controls for the task-6 action and gripper checks."""

import json
import unittest

from reproduction.task6_action_controls import (
    ARCHIVES, CORR, EXPERT, PILOT, SNAPSHOT, bound_record, check_sequence, policy_conversion, raw_control,
    replay, response, trace_file, verified_expert,
)
from reproduction.task6_token_controls import AUDIT, CHECK, RUN, paired_data, read


def synthetic(signs, gap):
    return [{"step": t, "simulator_action": [0.] * 6 + [s], "gripper_qpos": [d / 2, -d / 2]}
            for t, (s, d) in enumerate(zip(signs, gap, strict=True))]


class ResponseTests(unittest.TestCase):
    def test_pre_action_window_and_reversed_sign(self):
        # At the switch the jaws are still open. At t+3 they have closed.
        signs = [-1] * 3 + [1] * 4
        gap = [0.06] * 4 + [0.05, 0.04, 0.03]
        natural = response(synthetic(signs, gap))
        inverted = response(synthetic([-s for s in signs], gap))
        self.assertEqual(natural["counts"]["agree"], 1)
        self.assertEqual(inverted["counts"]["oppose"], 1)
        self.assertFalse(natural["both_directions_no_opposition"])
        self.assertAlmostEqual(natural["events"][0]["aligned_gap_delta"], 0.03)

    def test_no_forward_sample_is_not_success(self):
        result = response(synthetic([-1] * 3 + [1] * 3, [0.05] * 6))
        self.assertEqual(result["counts"]["excluded"], 1)
        self.assertFalse(result["strict_majority"])

    def test_reversal_too_brief(self):
        result = response(synthetic([-1] * 3 + [1] + [-1] * 4, [0.04] * 8))
        self.assertEqual(result["counts"]["excluded"], 2)
        self.assertEqual(result["eligible"], 0)

    def test_exact_deadband_is_flat(self):
        result = response(synthetic([1] * 3 + [-1] * 4, [0.] * 6 + [0.001]))
        self.assertEqual(result["counts"]["flat"], 1)
        self.assertFalse(result["strict_majority"])

    def test_step_gap_invalidates_timing(self):
        rows = synthetic([1] * 3 + [-1] * 4, [0.] * 7)
        rows[4]["step"] = 8
        with self.assertRaisesRegex(ValueError, "step"):
            check_sequence(rows, 7)


class ArchivedTests(unittest.TestCase):
    def test_snapshot_and_failed_support_remain_visible(self):
        result = replay()
        self.assertEqual(result, json.loads(SNAPSHOT.read_bytes()))
        control = result["episode394_raw_xyz"]
        self.assertTrue(control["all_eligible"]["beats_both"])
        self.assertFalse(control["fixed_stages"]["beats_both"])
        self.assertEqual(control["all_eligible"]["mae"]["step50"], 0.18680852)
        self.assertEqual(control["all_eligible"]["outside_training_quantiles_xyz"], [6, 0, 7])
        self.assertTrue(result["expert_direction_check"])
        self.assertEqual(result["response_support"], "insufficient")
        policy = result["pilot"]
        self.assertEqual(policy["compatible_0"]["response"]["eligible"], 0)
        self.assertFalse(policy["default_1"]["response"]["strict_majority"])
        totals = {key: sum(p["response"]["counts"][key] for p in policy.values())
                  for key in ("agree", "oppose", "flat", "excluded")}
        self.assertEqual(totals, {"agree": 7, "oppose": 5, "flat": 2, "excluded": 58})
        self.assertEqual(sum(p["conversion"]["checked"] for p in policy.values()), 880)

    def test_wrong_gripper_polarity_and_motion_change_rejected(self):
        entry = bound_record(PILOT, ARCHIVES[PILOT])["paths"]["default"]["rows"][0]
        row = trace_file(entry["file"], entry["sha256"])["actions"][0]
        stats = read(AUDIT)["training_statistics"]["action"]
        row["simulator_action"][-1] *= -1
        with self.assertRaisesRegex(ValueError, "polarity"):
            policy_conversion([row], stats)
        row["simulator_action"][-1] *= -1
        row["simulator_action"][2] += 0.004
        with self.assertRaisesRegex(ValueError, "motion"):
            policy_conversion([row], stats)

    def test_incorrect_calibration_rejected(self):
        entry = bound_record(PILOT, ARCHIVES[PILOT])["paths"]["compatible"]["rows"][1]
        row = trace_file(entry["file"], entry["sha256"])["actions"][0]
        stats = read(AUDIT)["training_statistics"]["action"]
        stats["q01"][0] -= 0.001
        with self.assertRaisesRegex(ValueError, "off-grid"):
            policy_conversion([row], stats)

    def test_phase_shifted_labels_rejected(self):
        audit = read(AUDIT)
        corr, report = [bound_record(k, ARCHIVES[k]) for k in (CORR, EXPERT)]
        _, labels = verified_expert(394, "validation", audit, corr, report)
        data = paired_data(audit, read(RUN), read(CHECK))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            raw_control(labels[1:] + labels[:1], data, audit["training_statistics"]["action"])

    def test_expert_order_cannot_be_changed(self):
        corr, report = [bound_record(k, ARCHIVES[k]) for k in (CORR, EXPERT)]
        match = next(r for r in corr["matches"] if r["episode_index"] == 394)
        match["kept_original_indices"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            verified_expert(394, "validation", read(AUDIT), corr, report)

    def test_no_child_outside_result_directory(self):
        with self.assertRaisesRegex(ValueError, "unrelated"):
            bound_record("../README.md", "0" * 64)


if __name__ == "__main__":
    unittest.main()

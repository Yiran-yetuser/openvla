"""Necessary conditions only: no live token IDs are recovered from archived commands."""

import json
import math
import unittest

from reproduction.action_token_exclusions import (
    SNAPSHOT, counts, decoded_indices, necessary, parse_trace, replay,
)
from reproduction.action_token_witnesses import PROMPT, legacy_arithmetic, numeric_contract
from reproduction.test_action_token_witnesses import pinned_function, source_decode


class ExclusionTests(unittest.TestCase):
    def test_short_stop_includes_actual_k_for_every_length(self):
        predict = pinned_function()
        contract = numeric_contract()
        for k in range(1, 7):
            suffix = (31872,) * (k - 1) + (2,)
            action = source_decode(predict, suffix)
            indices = decoded_indices({"policy_action": action,
                                       "simulator_action": contract.expected_simulator(action)}, contract)
            check = necessary(indices)
            self.assertIn(k, check["possible_short_lengths"])
            self.assertTrue(check["short_stop"])
            self.assertEqual(indices[6 - k], 254)
            self.assertEqual(indices[-1], 254)

    def test_full_length_eos_may_have_no_prompt_leak(self):
        _, indices, _ = legacy_arithmetic(PROMPT + (31872,) * 6 + (2,), numeric_contract())
        row = necessary(indices)
        self.assertTrue(row["top_gripper"])
        self.assertFalse(row["short_stop"])

    def test_legal_tokens_also_meet_the_necessary_condition(self):
        _, indices, _ = legacy_arithmetic(PROMPT + (31745,) * 7, numeric_contract())
        row = necessary(indices)
        self.assertEqual(len(row["possible_short_lengths"]), 6)
        summary = counts([row])
        self.assertEqual(summary["short_stop"]["not_excluded"], 1)
        self.assertEqual(sum(summary["short_by_k_not_disjoint"].values()), 6)

    def test_boundary_claim_does_not_need_specific_eos_id(self):
        for vocab in (32000, 32064, 48000):
            for token in (0, vocab - 257, vocab, vocab + 40):
                index = min(254, max(0, vocab - token - 1))
                self.assertIn(index, (0, 254))
        self.assertFalse(necessary((127,) * 7)["any_boundary"])

    def test_bad_json_rejected_before_scoring(self):
        for value in ('[NaN]', '[-Infinity]', '[Infinity]', '[1e1000]', '{"a":1,"a":2}', '[0,]'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_trace(value.encode())

    def test_grid_failure_and_converted_gripper_as_input_rejected(self):
        contract = numeric_contract()
        _, _, policy = legacy_arithmetic(PROMPT + (31872,) * 7, contract)
        sim = contract.expected_simulator(policy)
        for bad in ([math.nan] + list(policy[1:]), [42.] + list(policy[1:]), sim, policy[:6]):
            with self.assertRaises(ValueError):
                decoded_indices({"policy_action": bad, "simulator_action": sim}, contract)
        for bad in ((255,) * 7, (0,) * 6, (False,) * 7):
            with self.assertRaises(ValueError):
                necessary(bad)

    def test_traces_only_and_first_commands_remain_unresolved(self):
        result = replay()
        self.assertEqual(result, json.loads(SNAPSHOT.read_bytes()))
        self.assertIsNone(result["historical_short_stop_count"])
        self.assertEqual(set(result["traces"]), {"default_0", "default_1", "compatible_0", "compatible_1"})
        first = result["first_commands_only"]
        self.assertEqual(first["short_stop"], {"not_excluded": 4, "excluded": 0})
        self.assertEqual(first["short_by_k_not_disjoint"]["6"], 4)
        total = result["all_commands"]
        self.assertEqual(total["commands"], 880)
        self.assertEqual(total["short_stop"], {"not_excluded": 142, "excluded": 738})
        self.assertEqual(total["any_selected_non_action_id"], {"not_excluded": 351, "excluded": 529})
        self.assertEqual(total["any_selected_non_action_motion_id"], {"not_excluded": 275, "excluded": 605})
        self.assertEqual(sum(t["summary"]["commands"] for t in result["traces"].values()), 880)


if __name__ == "__main__":
    unittest.main()

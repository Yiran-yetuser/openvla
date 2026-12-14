"""Regression checks for the fixed adjacent-checkpoint comparison."""

import json
import unittest

from reproduction.task6_sampling import N
from reproduction.task6_sampling_transfer import (
    SNAPSHOT, aligned_steps, directions, episode_scores, rank_flags, replay,
)
from reproduction.task6_token_controls import AUDIT, CHECK, RUN, paired_data, read


class TransferTests(unittest.TestCase):
    def test_zero_contrast_is_separate_from_checkpoint_order(self):
        table = {"bins": ([(8, 4, 2)] + [(10, 4, 7)] * (N - 1), 1)}
        self.assertEqual(rank_flags(table, [0]), (True, False))
        self.assertEqual(rank_flags(table, [1]), (True, True))

    def test_sample_tie_is_not_an_improvement(self):
        rows = [(5, 5, 8)] + [(6, 5, 8)] * (N - 1)
        self.assertEqual(directions(rows, [0]), (0, -1))
        self.assertEqual(rank_flags({"bins": (rows, 1)}, [0]), (False, False))

    def test_adjacent_comparisons_share_one_sample(self):
        a = [(5, 4, 8)] * N
        b = a.copy()
        a[0] = (3, 4, 8)
        b[1] = (3, 4, 8)
        counts = episode_scores({"first": {"bins": (a, 1)}, "second": {"bins": (b, 1)}}, 1)
        self.assertEqual(counts["first"][0], N - 1)
        self.assertEqual(counts["second"][0], N - 1)
        self.assertEqual(counts["all_adjacent"][0], N - 2)

    def test_changed_intermediate_image_rejected(self):
        run, audit = read(RUN), read(AUDIT)
        paired = paired_data(audit, run, read(CHECK))
        run["evaluations"][1]["splits"]["validation"]["teacher_rows"][2]["image_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "intermediate"):
            aligned_steps(run, audit, paired)

    def test_both_transfer_gates_fail_despite_reference_success(self):
        result = replay()
        self.assertEqual(result, json.loads(SNAPSHOT.read_bytes()))
        for k, hits, pair_only in (("6", 1620, 6156), ("24", 7749, 14391)):
            budget = result["budgets"][k]
            self.assertEqual(budget["0_to_50"]["with_zero_hits"], N ** 2)
            self.assertEqual(budget["all_adjacent"]["with_zero_hits"], hits)
            self.assertEqual(budget["all_adjacent"]["pair_only_hits"], pair_only)
            self.assertFalse(budget["all_adjacent"]["meets_95pct"])


if __name__ == "__main__":
    unittest.main()

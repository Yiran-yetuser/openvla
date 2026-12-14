"""Design invariants and independent checks of exact sampling frequencies."""

import json
import unittest
from collections import Counter
from itertools import product

from reproduction.task6_sampling import (
    BUDGETS, N, SNAPSHOT, counts_ok, designs, enumerate_design, joint_result, replay, rotated_indices,
)


class ScheduleTests(unittest.TestCase):
    def test_any_population_equal_coverage(self):
        for n in range(1, 16):
            for k in range(1, n + 1):
                included = Counter()
                for phase in range(n):
                    frame_ids = rotated_indices(n, k, phase)
                    self.assertEqual(len(frame_ids), k)
                    self.assertEqual(frame_ids, tuple(sorted(set(frame_ids))))
                    self.assertTrue(all(0 <= x < n for x in frame_ids))
                    included.update(frame_ids)
                self.assertEqual(included, Counter({i: k for i in range(n)}))

    def test_phase_is_explicit_and_invalid_requests_fail(self):
        for args in ((123, 0, 0), (4, 5, 1), (9, 2, -1), (15, 2, 15), (8, True, 3)):
            with self.assertRaisesRegex(ValueError, "invalid"):
                rotated_indices(*args)
        self.assertEqual(rotated_indices(123, 3, 122), (40, 81, 122))

    def test_enumeration_keeps_each_budget_after_generator_is_materialized(self):
        for name, count, draws, schedules in list(designs()):
            if name.startswith("grid_"):
                self.assertEqual(len(next(iter(schedules))), count)
                self.assertEqual(draws, N)

    def test_rank_strict_and_precision_boundary_inclusive(self):
        self.assertEqual(counts_ok(8, 6, 9, 10, 1, 2), (True, True))
        self.assertEqual(counts_ok(8, 7, 9, 10, 1, 2), (True, False))
        self.assertEqual(counts_ok(6, 6, 9, 10, 1, 2), (False, False))
        self.assertEqual(counts_ok(8, 6, 6, 10, 1, 2), (False, False))

    def test_incomplete_or_unequal_coverage(self):
        table = {"bins": ([(8, 1, 5)] * N, 1)}
        with self.assertRaisesRegex(ValueError, "incomplete"):
            enumerate_design(table, "grid_3", 3, N, [(0, 1, 2)])
        with self.assertRaisesRegex(ValueError, "nonuniform"):
            enumerate_design(table, "grid_3", 3, N, [(0, 1, 2)] * N)
        with self.assertRaisesRegex(ValueError, "invalid"):
            enumerate_design(table, "grid_3", 3, 1, [(0, 1, 1)])

    def test_joint_frequency_matches_explicit_pairs(self):
        flags_a, flags_b = (1, 1, 0, 1), (1, 1, 1, 1, 0)
        def summary(flags):
            return {"draws": len(flags), "rank_hits": sum(flags), "rank_and_precision_hits": 0}
        joint = joint_result(summary(flags_a), summary(flags_b))
        self.assertEqual(joint["rank_hits"]["count"], sum(a and b for a, b in product(flags_a, flags_b)))
        self.assertFalse(joint["rank_hits"]["meets_95pct"])
        self.assertTrue(joint_result(summary([1] * 19 + [0]), summary([1]))["rank_hits"]["meets_95pct"])

    def test_raw_and_bin_must_pass_on_same_selection(self):
        # A different single bad row for each metric; the joint failure union has size two.
        rows = {"bins": ([(2, 1, 4)] * N, 1), "raw": ([(2, 1, 4)] * N, 1)}
        rows["bins"][0][0] = (1, 1, 4)
        rows["raw"][0][1] = (1, 1, 4)
        result = enumerate_design(rows, "fixture", 1, N, [(i,) for i in range(N)])
        self.assertEqual(result["rank_hits"], N - 2)

    def test_archive_exact_counts(self):
        result = replay()
        self.assertEqual(result, json.loads(SNAPSHOT.read_bytes()))
        self.assertEqual(result["smallest_grid_per_episode"], {"ranking": 6, "ranking_and_precision": 24})
        expected = ((14022, 1152), (15129, 6480), (15129, 11970), (15129, 15129))
        for k, (rank, both) in zip(BUDGETS, expected):
            row = result["designs"][f"grid_{k}"]
            self.assertEqual(row["joint"]["rank_hits"]["count"], rank)
            self.assertEqual(row["joint"]["rank_and_precision_hits"]["count"], both)
            for episode in row["episodes"].values():
                self.assertEqual(episode["coverage_min_max"], [k, k])
        self.assertEqual(result["designs"]["uniform_three"]["joint"]["draw_pairs"], 302621 ** 2)
        self.assertEqual(result["designs"]["one_per_third"]["joint"]["draw_pairs"], 41 ** 6)


if __name__ == "__main__":
    unittest.main()

"""Stress the certificate with missing rows, interval ties and hostile completions."""

import json
import unittest
from itertools import product

from reproduction.task6_certificates import (
    BATCHES, COMPARISONS, SINGLE_SNAPSHOT, SNAPSHOT, STEPS, Grid, check_single_visit, direction,
    rank_batches, replay, single_visit_replay,
)


def toy():
    # The middle batch contains one row from each trajectory.
    keys = [(eid, t) for eid in (1, 2) for t in range(21)]
    batches = [keys[i:i + 2] for i in range(0, len(keys), 2)]
    grid = Grid((0,) * 3, (1,) * 3, ((0, 0, 0),) * 21, (170,) * 3, 1)
    return {(eid, "bins"): grid for eid in (1, 2)}, batches


class CertificateTests(unittest.TestCase):
    def test_touching_and_overlapping_intervals_must_continue(self):
        self.assertIsNone(direction((4, 9), (1, 4)))
        self.assertIsNone(direction((1, 8), (3, 6)))
        self.assertIsNone(direction((1, 1), (1, 2)))
        self.assertEqual(direction((4, 4), (4, 4)), 0)
        self.assertEqual(direction((4, 9), (1, 3)), -1)
        self.assertEqual(direction((4, 9), (10, 10)), 1)
        with self.assertRaises(ValueError):
            direction((4, 3), (9, 9))

    def test_grid_extrema_match_brute_force_even_outside_quantiles(self):
        grid = Grid((-5, 10, 30), (3, 4, 9), ((-17, 762, 5000), (376, 11, 30)), (0, 0, 0), 1)
        for t, target in enumerate(grid.targets):
            losses = [[abs(grid.first[i] + grid.stride[i] * k - y) for k in range(255)]
                      for i, y in enumerate(target)]
            self.assertEqual(grid.bounds(t), (sum(map(min, losses)), sum(map(max, losses))))

    def test_all_extreme_completions_keep_the_original_signs(self):
        grids, batches = toy()
        known = {0: 230, 10: 185, 25: 115, 50: 60}
        called = set()

        def oracle(step, index):
            self.assertNotIn((step, index), called)
            called.add((step, index))
            return [(known[step],) * 3] * 2

        bounds, signs, log = rank_batches(grids, batches, oracle, priority=True)
        self.assertEqual(called, set(log))
        self.assertLess(len(log), len(STEPS) * len(batches))
        for pattern in product((0, 254), repeat=len(STEPS)):
            hidden = dict(zip(STEPS, pattern))
            for key, grid in grids.items():
                actual = {"zero": grid.zero_loss()}
                for step in STEPS:
                    actual[step] = sum(3 * (known[step] if (step, j) in called else hidden[step])
                                       for j, batch in enumerate(batches) for e, _ in batch if e == key[0])
                    low, high = bounds[key][step]
                    self.assertLessEqual(low, actual[step])
                    self.assertLessEqual(actual[step], high)
                for old, new in COMPARISONS:
                    delta = actual[new] - actual[old]
                    self.assertEqual(signs[key, old, new], (delta > 0) - (delta < 0))

    def test_exact_ties_can_require_every_batch(self):
        grids, batches = toy()
        _, signs, log = rank_batches(grids, batches, lambda s, i: [(170,) * 3] * 2, priority=False)
        self.assertEqual(len(log), len(STEPS) * len(batches))
        self.assertEqual(set(signs.values()), {0})

    def test_duplicate_schedule_invalidates_proof(self):
        grids, batches = toy()
        batches[1] = batches[0]
        with self.assertRaisesRegex(ValueError, "coverage"):
            rank_batches(grids, batches, lambda s, i: [(170,) * 3] * 2, priority=False)

    def test_invalid_reveals(self):
        grids, batches = toy()
        for values in ([(1, 2, 3)], [(255, 0, 1)] * 2, [(0, 0, True)] * 2):
            with self.assertRaises(ValueError):
                rank_batches(grids, batches, lambda s, i: values, priority=False)

    def test_archived_boundary_and_proofs(self):
        self.assertEqual(BATCHES[61], ((394, 122), (212, 0)))
        result = replay()
        self.assertEqual(result, json.loads(SNAPSHOT.read_bytes()))
        self.assertEqual(result["verified_signs_per_order"], 21)
        self.assertTrue(result["primary_pass"])
        for name, expected in (("target_first", 463), ("chronological", 465)):
            run = result["orders"][name]
            self.assertEqual(run["queries"], expected)
            for proof in run["certificates"].values():
                spans = proof["total_loss_bounds"]
                for key, sign in proof["new_minus_old_signs"].items():
                    old, new = key.split("_to_")
                    self.assertEqual(direction(spans[old], spans[new]), sign)


class SingleVisitTests(unittest.TestCase):
    def test_invalid_permutation_is_rejected(self):
        grids, batches = toy()
        for order in ((0, 10, 10, 50), (0, 10, 25), (False, 10, 25, 50)):
            with self.assertRaisesRegex(ValueError, "one visit"):
                rank_batches(grids, batches, lambda s, i: (), priority=False, checkpoint_order=order)

    def test_earlier_neighbor_must_be_fully_revealed(self):
        with self.assertRaisesRegex(ValueError, "neighbor"):
            check_single_visit(STEPS, [(10, 0), (25, 0), (50, 0)], 1)
        with self.assertRaisesRegex(ValueError, "revisited"):
            check_single_visit(STEPS, [(0, 0), (10, 0), (0, 1)], 2)

    def test_every_permutation_kept_and_prespecified_order_fails(self):
        result = single_visit_replay()
        self.assertEqual(result, json.loads(SINGLE_SNAPSHOT.read_bytes()))
        records = result["schedules"]
        self.assertEqual(len(records), 48)
        self.assertEqual(len({(tuple(r["order"]), r["target_first"]) for r in records}), 48)
        self.assertEqual(result["primary_queries"], 469)
        self.assertFalse(result["primary_pass"])
        counts = [row["queries"] for row in records]
        self.assertEqual((min(counts), max(counts)), (452, 485))
        for row in records:
            order = row["order"]
            first = STEPS.index(order[0])
            self.assertEqual(row["calls_0_10_25_50"][first], 123)
            self.assertEqual(sum(row["calls_0_10_25_50"]), row["queries"])


if __name__ == "__main__":
    unittest.main()

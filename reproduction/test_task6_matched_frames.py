"""Checks for paired decoding, unit conversion, and reversal accounting."""

import json
import unittest
from fractions import Fraction

from reproduction.task6_matched_frames import SNAPSHOT, bin_center, decompose, recover_bin, replay
from reproduction.task6_token_controls import AUDIT, read, replay as controls


class MatchedTests(unittest.TestCase):
    def test_reconstruct_entire_xyz_grid(self):
        stats = read(AUDIT)["training_statistics"]["action"]
        for lo, hi in zip(stats["q01"][:3], stats["q99"][:3]):
            for index in range(255):
                self.assertEqual(recover_bin(bin_center(index, lo, hi), lo, hi), index)

    def test_off_grid_or_invalid_bounds(self):
        for action, lo, hi in ((0., 0., 1.), (1., 0., 1.), (0.5, 1., 1.), (0.9, 1., 0.)):
            with self.assertRaises(ValueError):
                recover_bin(action, lo, hi)

    def test_reversal_direction_and_strict_boundary(self):
        def row(a, b, c):
            return dict(all_teacher=Fraction(a), matched_teacher=Fraction(b), matched_ar=Fraction(c))

        initial = row(2, 1, 2)
        changes = decompose(initial, row(1, 1, 3))
        self.assertFalse(changes["reversal_on_teacher_subset"])
        self.assertFalse(changes["reversal_from_teacher_to_ar"])
        changes = decompose(initial, row(1, 0, 3))
        self.assertTrue(changes["reversal_from_teacher_to_ar"])

    def test_snapshot_and_independent_aggregation(self):
        result = replay()
        self.assertEqual(result, json.loads(SNAPSHOT.read_bytes()))
        reference = controls()
        for k in ("step0", "step50"):
            row, base = result["combined"][k], reference["combined"]
            self.assertEqual(row["all_teacher"], base["teacher"][k]["xyz_bin_mae"])
            self.assertEqual(row["ar_raw_xyz_mae"], base["ar_raw_xyz_mae"][k])
            self.assertEqual(row["x_disagreements"], 0)
            for metric in ("matched_teacher", "matched_ar"):
                prefix = metric.removeprefix("matched_")
                summed = sum(sum(r[prefix + "_abs_bins"]) for r in result["frames"][k])
                self.assertEqual(row[metric], round(summed / 18, 8))
        self.assertEqual(result["combined"]["step0"]["matched_ar"], round(692 / 18, 8))
        self.assertEqual(result["combined"]["step50"]["matched_ar"], round(655 / 18, 8))
        for row in result["by_episode"].values():
            self.assertTrue(row["bin_changes"]["reversal_on_teacher_subset"])
            self.assertFalse(row["bin_changes"]["reversal_from_teacher_to_ar"])

    def test_ar_axis_weighting_explains_sign_flip(self):
        result = replay()
        stats = read(AUDIT)["training_statistics"]["action"]

        def totals(label):
            return [sum(r["ar_abs_bins"][i] for r in result["frames"][label]) for i in range(3)]

        delta = [b - a for a, b in zip(totals("step0"), totals("step50"))]
        widths = [(stats["q99"][i] - stats["q01"][i]) / 255 for i in range(3)]
        weighted = sum(d * w for d, w in zip(delta, widths)) / 18
        combined = result["combined"]
        raw = combined["step50"]["ar_raw_xyz_mae"] - combined["step0"]["ar_raw_xyz_mae"]
        self.assertEqual(delta, [158, -274, 79])
        self.assertAlmostEqual(weighted, 0.009434021875749227, places=12)
        self.assertAlmostEqual(raw - weighted, 0.00003702, places=7)


if __name__ == "__main__":
    unittest.main()

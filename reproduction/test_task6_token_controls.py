"""Adversarial input tests for the archived task-6 token comparison."""

import json
import unittest

from reproduction.task6_token_controls import (
    AUDIT, CHECK, RUN, SNAPSHOT, STAGES, decode_bin, encode, keyed, paired_data, passes,
    read, replay, validate_step, xyz_score,
)


class ControlTests(unittest.TestCase):
    def test_top_tokens_alias_but_not_exact(self):
        score = xyz_score([[31744, 31999, 31999]], [[31745, 31999, 31999]])
        self.assertEqual(score["xyz_bin_mae"], 0)
        self.assertEqual(score["xyz_exact_tokens"], 2)
        self.assertEqual(score["xyz_exact_triples"], 0)
        self.assertEqual(decode_bin(0), 254)
        self.assertEqual(decode_bin(32000), 0)

    def test_raw_zero_is_not_normalized_zero(self):
        stats = read(AUDIT)["training_statistics"]["action"]
        self.assertEqual(encode([0.] * 6 + [-1], stats)[:3], [31903, 31918, 31868])
        self.assertEqual(encode([0.] * 6 + [-1], stats)[6], 31744)
        self.assertEqual(encode([0.] * 6 + [1], stats)[6], 31872)

    def test_tie_with_baseline_does_not_pass(self):
        for other in ("zero", "step0"):
            teacher = {k: {"xyz_abs_bin_sum": n} for k, n in zip(("step0", "step50", "zero"), (9, 2, 7))}
            self.assertTrue(passes(teacher))
            teacher[other]["xyz_abs_bin_sum"] = 2
            self.assertFalse(passes(teacher))

    def test_published_totals_and_episode_boundaries(self):
        result = replay()
        self.assertEqual(result, json.loads(SNAPSHOT.read_bytes()))
        teacher = result["combined"]["teacher"]
        self.assertEqual([teacher[k]["all_exact_tokens"] for k in ("step0", "step50")], [201, 563])
        self.assertEqual([teacher[k]["xyz_abs_bin_sum"] for k in ("step0", "step50", "zero")],
                         [50842, 19368, 39875])
        oracle = result["combined"]["continuity"]["previous_expert"]
        self.assertEqual((oracle["frames"], oracle["xyz_abs_bin_sum"]), (244, 4723))
        self.assertEqual(oracle["xyz_abs_bin_sum"], sum(
            s["continuity"]["previous_expert"]["xyz_abs_bin_sum"] for s in result["by_episode"].values()))


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.audit = read(AUDIT)
        self.run = read(RUN)
        self.ev = self.run["evaluations"][-1]
        self.val = self.ev["splits"]["validation"]
        self.fixed = keyed(self.audit["fixed_frames"]["validation"], STAGES)
        self.stats = self.audit["training_statistics"]["action"]

    def validate(self):
        return validate_step(self.ev, 50, self.fixed, self.stats)

    def test_reordering_is_safe(self):
        expected = self.validate()
        self.val["teacher_rows"].reverse()
        self.val["autoregressive_rows"].reverse()
        self.assertEqual(expected, self.validate())

    def test_duplicate_does_not_replace_missing(self):
        self.val["teacher_rows"][1] = self.val["teacher_rows"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.validate()

    def test_no_production_loader_substitution(self):
        self.ev["loader"] = "production_no_autocast"
        with self.assertRaisesRegex(ValueError, "loader"):
            self.validate()

    def test_frame_key_alone_is_insufficient(self):
        self.val["autoregressive_rows"][0]["image_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "mismatched AR"):
            self.validate()

    def test_wrong_quantiles_rejected(self):
        self.stats["q01"][0] = -8.
        with self.assertRaisesRegex(ValueError, "quantization"):
            self.validate()

    def test_changed_nonstage_frame_across_steps(self):
        self.val["teacher_rows"][1]["image_sha256"] = "0" * 64
        verifier = read(CHECK)
        verifier["evaluations"] = self.run["evaluations"]
        with self.assertRaisesRegex(ValueError, "changed across steps"):
            paired_data(self.audit, self.run, verifier)

    def test_verification_record_disagreement(self):
        self.val["teacher_rows"][7]["image_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "verifier"):
            paired_data(self.audit, self.run, read(CHECK))

    def test_nonfinite_raw_prediction_rejected(self):
        self.val["autoregressive_rows"][1]["action"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.validate()


if __name__ == "__main__":
    unittest.main()

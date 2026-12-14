"""Exercise the opt-in LIBERO boundary on the CPU without importing an ML runtime."""

import copy
import io
import json
import math
import os
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.robot.libero.action_contract import ActionContract, select_key, validate_pin
from reproduction.task6_action_controls import ARCHIVES, PILOT, bound_record, trace_file
from reproduction.task6_token_controls import AUDIT, read

ROOT = Path(__file__).resolve().parents[1]
SUITE, KEY = "libero_spatial", "libero_spatial_no_noops"
PIN = "badcb7bf0b4ca5376543a313a460b2ebea4a47dfc7de8c36b44fb1d71c28bf0a"


class Decoder:
    def __init__(self):
        self.norm_stats = {KEY: read(AUDIT)["training_statistics"]}
        self.bin_centers = [(2 * j + 1) / 255 - 1 for j in range(255)]
        self.dim = 7

    def predict_action(self):
        raise AssertionError("tests must not generate predictions")

    def get_action_stats(self, key):
        return self.norm_stats[key]["action"]

    def get_action_dim(self, key):
        return self.dim


def sample(grip=254):
    stats = read(AUDIT)["training_statistics"]["action"]
    return [lo + (i + .5) / 255 * (hi - lo)
            for i, lo, hi in zip((0, 1, 127, 128, 253, 254), stats["q01"], stats["q99"])] + [
                (2 * grip + 1) / 255 - 1]


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.model = Decoder()
        self.stats = self.model.get_action_stats(KEY)
        self.contract = ActionContract.bind(self.model, SUITE, KEY, PIN)

    def test_exact_key_and_semantic_identity(self):
        self.assertEqual(self.contract.sha256, PIN)
        self.assertEqual(select_key(self.model.norm_stats, SUITE), KEY)
        self.model.norm_stats[SUITE] = self.model.norm_stats[KEY]
        self.assertEqual(select_key(self.model.norm_stats, SUITE), SUITE)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            ActionContract.bind(self.model, SUITE, SUITE, PIN)
        with self.assertRaises(ValueError):
            select_key(self.model.norm_stats, "libero_object")

    def test_malformed_pin(self):
        for pin in (None, "", PIN[:-1], PIN.upper(), "z" * 64):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                validate_pin(pin)

    def test_boolean_mask_is_not_optional_or_broadcastable(self):
        for mask in (None, [], [True] * 7, [1] * 6 + [0], [False] + [True] * 6):
            with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "mask"):
                stats = dict(self.stats, mask=mask)
                if mask is None:
                    del stats["mask"]
                ActionContract.from_stats(SUITE, KEY, stats)

    def test_bad_quantiles(self):
        for change in ({"q01": []}, {"q99": [1] * 6}, {"q99": self.stats["q01"]},
                       {"q01": [math.nan] * 7}, {"q01": [False] * 7},
                       {"q99": [1] * 6 + [2]}, {"q01": [-1] * 6 + [0.1]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ActionContract.from_stats(SUITE, KEY, {**self.stats, **change})

    def test_mismatched_wrapped_decoder_rejected(self):
        wrapper = SimpleNamespace(norm_stats=copy.deepcopy(self.model.norm_stats),
                                  predict_action=self.model.predict_action)
        self.assertEqual(ActionContract.bind(wrapper, SUITE, KEY, PIN), self.contract)
        self.stats["q01"][1] -= 0.01
        with self.assertRaisesRegex(ValueError, "decoder stats"):
            ActionContract.bind(wrapper, SUITE, KEY, PIN)

    def test_wrong_dimension_or_grid(self):
        self.model.dim = 8
        with self.assertRaisesRegex(ValueError, "seven-axis"):
            ActionContract.bind(self.model, SUITE, KEY, PIN)
        self.model.dim = 7
        self.model.bin_centers[100] += 0.01
        with self.assertRaisesRegex(ValueError, "decoder grid"):
            ActionContract.bind(self.model, SUITE, KEY, PIN)

    def test_command_failures(self):
        p = sample()
        for bad in (p[:-1], p + [1], [p], [math.inf] + p[1:], [False] + p[1:],
                    [p[0] + 0.001] + p[1:], p[:-1] + [.5], sample(0), [math.nan] * 7):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.contract.expected_simulator(bad)
        expected = self.contract.expected_simulator(p)
        for bad in (p, p[:6] + [1], [0.] * 6 + [-1]):
            with self.assertRaisesRegex(ValueError, "motion changed"):
                self.contract.verify_simulator(expected, bad)

    def test_all_archived_pilot_commands(self):
        total = 0
        for group in bound_record(PILOT, ARCHIVES[PILOT])["paths"].values():
            for record in group["rows"]:
                trace = trace_file(record["file"], record["sha256"])
                for row in trace["actions"]:
                    expected = self.contract.expected_simulator(row["policy_action"])
                    self.contract.verify_simulator(expected, row["simulator_action"])
                    total += 1
        self.assertEqual(total, 880)


class Array(list):
    """The subset of array semantics used by get_action and the actual in-place gripper helpers."""

    @property
    def shape(self):
        return (len(self),)

    def __getitem__(self, key):
        return super().__getitem__(-1 if key == (Ellipsis, -1) else key)

    def __setitem__(self, key, value):
        super().__setitem__(-1 if key == (Ellipsis, -1) else key, value)

    dtype = "float64"

    def tobytes(self):
        return repr(self).encode("ascii")

    def tolist(self):
        return list(self)

    def copy(self):
        return Array(self)


class LoopTests(unittest.TestCase):
    """Real eval_libero and robot_utils, substituted CLI decorator, model, array library and simulator."""

    def setUp(self):
        self.model = Decoder()
        self.prediction = Array(sample())
        self.env = Mock()
        self.env.set_init_state.return_value = {
            "robot0_eef_pos": Array([0.] * 3), "robot0_eef_quat": [0.] * 4, "robot0_gripper_qpos": Array([0.] * 2),
        }
        self.env.step.return_value = ({}, 1, True, {})
        self.make_env = Mock(return_value=(self.env, "prepare a test observation"))
        suite = SimpleNamespace(n_tasks=1, get_task=lambda i: i, get_task_init_states=lambda _: [[0.] * 92])
        benchmark = SimpleNamespace(get_benchmark_dict=lambda: {SUITE: lambda: suite})
        numpy = SimpleNamespace(sign=lambda x: (x > 0) - (x < 0), set_printoptions=lambda **kw: None,
                                concatenate=lambda x: x, asarray=lambda x: Array(x))
        loader = SimpleNamespace(get_processor=lambda cfg: None, get_vla=lambda cfg: self.model,
                                 get_vla_action=lambda *a, **kw: self.prediction)
        libero = SimpleNamespace(get_libero_dummy_action=None, get_libero_env=self.make_env,
                                 get_libero_image=lambda *a: [0], quat2axisangle=lambda q: q,
                                 save_rollout_video=lambda *a, **kw: None)
        mock_modules = {
            "draccus": SimpleNamespace(wrap=lambda: lambda fn: fn),
            "numpy": numpy, "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), device=str),
            "libero.libero": SimpleNamespace(benchmark=benchmark), "wandb": SimpleNamespace(),
            "tqdm": SimpleNamespace(tqdm=lambda seq: seq),
            "experiments.robot.openvla_utils": loader, "experiments.robot.libero.libero_utils": libero,
            "resource": SimpleNamespace(RLIMIT_NOFILE=0, getrlimit=lambda x: (100, 100)),
        }
        with patch.dict(sys.modules, mock_modules), patch.object(sys, "path", sys.path.copy()):
            sys.modules.pop("experiments.robot.robot_utils", None)
            code = runpy.run_path(str(ROOT / "experiments/robot/libero/run_libero_eval.py"))
        self.evaluate = code["eval_libero"]
        self.cfg = code["GenerateConfig"](pretrained_checkpoint="synthetic", num_steps_wait=0,
                                          num_trials_per_task=1, expected_action_contract_sha256=PIN)
        self.log = io.StringIO()
        self.log.close = Mock()
        self.evaluate.__globals__.update(set_seed_everywhere=lambda _: None,
                                         os=SimpleNamespace(path=os.path, makedirs=Mock()),
                                         open=Mock(return_value=self.log))

    def run_loop(self):
        with redirect_stdout(io.StringIO()):
            self.evaluate(self.cfg)

    def test_actual_conversion_both_directions(self):
        for grip, sign in ((127, 1), (254, -1)):
            self.prediction = Array(sample(grip))
            self.run_loop()
            self.env.step.assert_called_once_with(sample(grip)[:6] + [sign])
            self.env.step.reset_mock()
        self.assertIn(PIN, self.log.getvalue())

    def test_reject_before_environment_open(self):
        self.model.get_action_stats(KEY)["q01"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.run_loop()
        self.make_env.assert_not_called()

    def test_invalid_action_is_neither_executed_nor_scored(self):
        self.assertFalse(self.cfg.fail_fast)
        for values in (sample()[:-1], [math.nan] + sample()[1:], sample()[:-1] + [0.5]):
            self.prediction = Array(values)
            with self.assertRaises((ValueError, AssertionError)):
                self.run_loop()
            self.env.step.assert_not_called()
            self.assertNotIn("# episodes completed", self.log.getvalue())
        self.assertEqual(self.env.close.call_count, 3)

    def test_reverse_polarity_bug_stops_before_step(self):
        self.evaluate.__globals__["invert_gripper_action"] = lambda a: a
        with self.assertRaisesRegex(ValueError, "gripper sign"):
            self.run_loop()
        self.env.step.assert_not_called()

    def test_trace_keeps_pin_and_unmodified_policy(self):
        self.cfg.trace_actions = True
        stream = io.StringIO()
        stream.close = Mock()
        with patch.object(Path, "open", return_value=stream):
            self.run_loop()
        data = json.loads(stream.getvalue())
        self.assertEqual(data["action_contract_sha256"], PIN)
        self.assertEqual(data["actions"][0]["policy_action"], sample())
        self.assertEqual(data["actions"][0]["simulator_action"], sample()[:6] + [-1])

    def test_default_config_omits_pin(self):
        self.cfg.expected_action_contract_sha256 = None
        self.run_loop()
        line = next(s for s in self.log.getvalue().splitlines() if s.startswith("Evaluation config: "))
        self.assertNotIn("expected_action_contract_sha256", json.loads(line.split(": ", 1)[1]))
        self.env.step.assert_called_once_with(sample()[:6] + [-1])


if __name__ == "__main__":
    unittest.main()

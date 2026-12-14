"""CPU integration: real runner and pinned function bodies; no real models or rollouts."""

import io
import json
import os
import sys
import unittest
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path
from types import CodeType, FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

from reproduction import action_token_capture as capture
from reproduction import test_libero_action_contract as loop
from reproduction.action_token_witnesses import CASES, PROMPT
from reproduction.test_action_token_witnesses import Row, Vec, pinned_function

GOOD = (31999, 31998, 31872, 31871, 31746, 31745, 31744)


def function(path, qualified, namespace):
    # Compile only. Do not import the real ML runtime or execute module-level source.
    code = compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    for name in qualified.split("."):
        code, = (item for item in code.co_consts if isinstance(item, CodeType) and item.co_name == name)
    return FunctionType(code, namespace)


class Tensor(Row):
    dtype, ndim, device = "long", 2, "cpu"

    def __init__(self, ids):
        super().__init__(tuple(ids))
        self.shape = (1, len(self.data))

    def long(self):
        return self

    def to(self, device):
        return self

    def tolist(self):
        return [list(self.data)]


class Inputs(dict):
    def to(self, device, dtype):
        return self


class Processor:
    tokenizer = SimpleNamespace(eos_token_id=2, vocab_size=32000)
    ids = PROMPT
    pixels = object()

    def __call__(self, text, image):
        self.text = text
        return Inputs(input_ids=Tensor(self.ids), pixel_values=self.pixels)


class GenerationMixin:
    def generate(self, input_ids, **kwargs):
        self.calls.append((input_ids.data, kwargs))
        suffix = self.outputs.pop(0)
        return Tensor(input_ids.data + suffix) if isinstance(suffix, tuple) else suffix


class Inner(loop.Decoder, GenerationMixin):
    training, vocab_size = False, 32000
    config = SimpleNamespace(n_action_bins=256)


class PeftModel:
    @classmethod
    def from_pretrained(cls, model, checkpoint, is_trainable):
        wrapper = cls()
        wrapper.base_model = SimpleNamespace(model=model)
        wrapper.predict_action = model.predict_action
        return wrapper

    def eval(self):
        return self


class CaptureTests(unittest.TestCase):
    def setUp(self):
        loop.LoopTests.setUp(self)
        self.globals = self.evaluate.__globals__
        self.pilot = capture.bound_record(capture.PILOT, capture.ARCHIVES[capture.PILOT])
        self.cfg.__dict__.update(
            pretrained_checkpoint=self.pilot["checkpoint"], base_model_path=capture.read(capture.AUDIT)["base"]["path"],
            capture_action_tokens=True, trace_actions=True, fail_fast=True, num_steps_wait=10, task_ids=[6],
            load_in_4bit=True, bnb_double_quant=False, center_crop=False,
        )
        # Matching fixture identity, not historical identities or image observations.
        self.make_env.return_value = (self.env, self.pilot["instruction"])
        suite = self.globals["benchmark"].get_benchmark_dict()[loop.SUITE]()
        suite.n_tasks = 7
        for path in self.pilot["paths"].values():
            row = path["rows"][0]
            row["init_state_sha256"] = sha256(loop.Array([0.] * 92).tobytes()).hexdigest()
            row["first_image_sha256"] = sha256(loop.Array([0]).tobytes()).hexdigest()
        self.globals["get_libero_dummy_action"] = lambda _: "wait"
        self.processor = Processor()
        self.inner = Inner()
        self.inner.calls = []
        self.inner.generation_config = SimpleNamespace(eos_token_id=2)
        self.inner.bin_centers = Vec(self.inner.bin_centers)
        torch = SimpleNamespace(
            all=bool, Tensor=Tensor, long="long", unsqueeze=lambda x, dim: x,
            cat=lambda xs, dim: Tensor(xs[0].data + xs[1].data),
            inference_mode=nullcontext, autocast=lambda *a, **kw: nullcontext(), bfloat16="bf16",
        )
        namespace = pinned_function().__globals__
        namespace["torch"] = torch
        where = namespace["np"].where
        namespace["np"].where = lambda *args: loop.Array(where(*args))
        body = function(capture.DECODER, "OpenVLAForActionPrediction.predict_action", namespace)
        self.inner.predict_action = MethodType(body, self.inner)
        self.load = Mock(return_value=self.inner)
        autotype = Mock()
        adapter = Mock()
        adapter.__truediv__ = Mock(return_value=SimpleNamespace(is_file=lambda: True))
        loader = dict(
            AutoConfig=autotype, AutoImageProcessor=autotype, AutoProcessor=autotype, OpenVLAConfig=object,
            PrismaticImageProcessor=object, PrismaticProcessor=object, OpenVLAForActionPrediction=object,
            AutoModelForVision2Seq=SimpleNamespace(register=Mock(), from_pretrained=self.load),
            BitsAndBytesConfig=lambda **kw: kw, Path=lambda _: adapter, PeftModel=PeftModel,
            os=SimpleNamespace(path=SimpleNamespace(join=os.path.join, isfile=lambda _: True)),
            open=lambda *a: io.StringIO(json.dumps(self.inner.norm_stats)), json=json,
            Image=SimpleNamespace(fromarray=lambda x: SimpleNamespace(convert=lambda _: x)),
            DEVICE="cpu", torch=torch, nullcontext=nullcontext,
        )
        autotype.from_pretrained.return_value = self.processor
        for name in ("get_vla", "get_processor", "get_vla_action", "prepare_vla_for_kbit_inference"):
            loader[name] = function(capture.LOADER, name, loader)
        self.globals["get_processor"] = loader["get_processor"]
        self.robot = self.globals["get_model"].__globals__
        self.robot.update(get_vla=loader["get_vla"], get_vla_action=loader["get_vla_action"])
        self.modules = {
            "torch": torch, "transformers": SimpleNamespace(__version__="4.40.1"),
            "transformers.generation.utils": SimpleNamespace(GenerationMixin=GenerationMixin),
            "peft": SimpleNamespace(__version__="0.11.1", PeftModel=PeftModel,
                                    prepare_model_for_kbit_training=lambda obj, **kw: obj),
        }

    def run_fixture(self, *outputs, fake_files=True, offline="1"):
        self.inner.calls.clear()
        self.inner.outputs = list(outputs)
        self.log.seek(0)
        self.log.truncate()
        self.env.step.reset_mock()
        obs = self.env.set_init_state.return_value
        self.env.step.side_effect = ([(obs, 0, False, {})] * (9 + len(outputs)) + [(obs, 1, True, {})])
        stream = io.StringIO()
        stream.close = Mock()
        real_open = Path.open

        def redirect(file, mode="r", *args, **kwargs):
            return stream if mode == "x" else real_open(file, mode, *args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, self.modules))
            stack.enter_context(patch.dict(os.environ, HF_HUB_OFFLINE=offline, TRANSFORMERS_OFFLINE="1"))
            stack.enter_context(patch.object(capture, "bound_record", return_value=self.pilot))
            stack.enter_context(patch.object(Path, "open", redirect))
            if fake_files:
                stack.enter_context(patch.object(capture, "verify_files"))
            loop.LoopTests.run_loop(self)
        return json.loads(stream.getvalue())

    def test_exact_legal_commands_and_arguments_for_both_paths(self):
        for prepare in (False, True):
            self.cfg.prepare_for_kbit_inference = prepare
            self.cfg.capture_action_tokens = False
            ordinary = self.run_fixture(GOOD)
            self.assertNotIn("capture_action_tokens", self.log.getvalue())
            self.assertNotIn("token_capture", ordinary)
            self.assertNotIn("token_evidence", ordinary["actions"][0])
            request = [(PROMPT, dict(max_new_tokens=7, pixel_values=self.processor.pixels, do_sample=False))]
            self.assertEqual(self.inner.calls, request)
            self.cfg.capture_action_tokens = True
            traced = self.run_fixture(GOOD)
            self.assertEqual(self.inner.calls, request)
            self.assertEqual(self.processor.text, f"In: What action should the robot take to {self.pilot['instruction']}?\nOut:")
            self.assertEqual(self.env.step.call_args.args[0], ordinary["actions"][0]["simulator_action"])
            evidence = traced["actions"][0].pop("token_evidence")
            self.assertEqual(evidence["prepared_prompt"], list(PROMPT))
            self.assertEqual(evidence["full_sequence"], list(PROMPT + GOOD))
            self.assertEqual(traced.pop("token_capture")["path"], "compatible" if prepare else "default")
            self.assertEqual(traced, ordinary)

    def test_inserted_tail_and_two_indistinguishable_aliases(self):
        self.processor.ids = PROMPT[:-1]
        twin = GOOD[:-1] + (31745,)
        rows = self.run_fixture(GOOD, twin)["actions"]
        self.assertEqual(len(self.inner.calls), 2)
        self.assertEqual(rows[0]["policy_action"], rows[1]["policy_action"])
        self.assertEqual([r["token_evidence"]["full_sequence"] for r in rows],
                         [list(PROMPT + GOOD), list(PROMPT + twin)])
        self.assertEqual([r["step"] for r in rows], [0, 1])

    def test_rejected_ids_never_reach_policy_step_or_score(self):
        for value in (*CASES.values(), GOOD[:-1] + (2,), Tensor((1, 100) + GOOD), None, object()):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.run_fixture(value)
            self.assertEqual(len(self.inner.calls), 1)
            self.assertEqual([x.args for x in self.env.step.call_args_list], [("wait",)] * 10)
            self.assertNotIn("# episodes completed", self.log.getvalue())
            line = next(x for x in self.log.getvalue().splitlines() if x.startswith("Rejected before policy step: "))
            rejected = json.loads(line.split(": ", 1)[1])
            self.assertEqual((rejected["trial"], rejected["step"]), (0, 0))
            self.assertEqual(rejected["prepared_prompt"], list(PROMPT))
            if isinstance(value, tuple):
                self.assertEqual(rejected["full_sequence"], list(PROMPT + value))

    def test_second_call_truncation_retains_first_step_without_scoring_episode(self):
        with self.assertRaisesRegex(ValueError, "got 3"):
            self.run_fixture(GOOD, CASES["short_eos"])
        self.assertEqual(len(self.inner.calls), 2)
        self.assertEqual(self.env.step.call_count, 11)  # Ten settling steps and one legal policy action.
        self.assertNotIn("# episodes completed", self.log.getvalue())
        line = next(x for x in self.log.getvalue().splitlines() if x.startswith("Rejected before policy step: "))
        rejected = json.loads(line.split(": ", 1)[1])
        first, = rejected["accepted_prefix"]
        self.assertEqual(first["token_evidence"]["full_sequence"], list(PROMPT + GOOD))
        self.assertEqual(first["simulator_action"], self.env.step.call_args.args[0])
        self.assertEqual((first["step"], rejected["step"]), (0, 1))
        self.assertEqual(rejected["full_sequence"], list(PROMPT + CASES["short_eos"]))

    def test_offline_and_version_gate_precedes_model_loading(self):
        with self.assertRaisesRegex(ValueError, "offline"):
            self.run_fixture(GOOD, offline="0")
        for package in ("peft", "transformers"):
            with patch.object(self.modules[package], "__version__", "other"), self.assertRaisesRegex(ValueError, "versions"):
                self.run_fixture(GOOD)
        self.load.assert_not_called()

    def test_unrecognized_backend_or_decoder_rejected_before_environment(self):
        for target, field, replacement in (
            (self.inner, "generate", lambda *a, **kw: None),
            (self.inner, "predict_action", MethodType(lambda obj, **kw: None, self.inner)),
            (self.inner.generation_config, "eos_token_id", 3),
        ):
            with patch.object(target, field, replacement), self.assertRaises(ValueError):
                self.run_fixture(GOOD)
            self.make_env.assert_not_called()
            self.assertEqual(self.inner.calls, [])

    def test_wrong_first_frame_or_initial_state_is_not_comparable(self):
        row = self.pilot["paths"]["default"]["rows"][0]
        for field in ("first_image_sha256", "init_state_sha256", "init_state_shape", "init_state_dtype"):
            with patch.dict(row, {field: "other"}), self.assertRaisesRegex(ValueError, "mismatch"):
                self.run_fixture(GOOD)
            self.assertEqual(self.inner.calls, [])

    def test_loader_drift_or_wrong_request_prevents_loading(self):
        for name, value in (("expected_action_contract_sha256", None), ("trace_actions", False), ("use_wandb", True),
                            ("fail_fast", False), ("bnb_double_quant", True), ("seed", 8), ("task_ids", [5]),
                            ("pretrained_checkpoint", "elsewhere"), ("num_trials_per_task", 3)):
            with patch.object(self.cfg, name, value), self.assertRaises(ValueError):
                self.run_fixture(GOOD)
        with patch.dict(self.robot, get_vla_action=lambda *a: None), self.assertRaisesRegex(ValueError, "implementation"):
            self.run_fixture(GOOD)
        self.load.assert_not_called()

    def test_rebound_function_with_matching_filename_is_not_the_recorded_code(self):
        def different():
            return None

        different.__code__ = different.__code__.replace(co_filename=str(capture.LOADER))
        with patch.dict(self.robot, get_vla_action=different), self.assertRaisesRegex(ValueError, "runtime code differs"):
            self.run_fixture(GOOD)
        self.load.assert_not_called()

    def test_absent_asset_blocks_loader_even_if_other_assets_exist(self):
        with patch.object(Path, "is_file", lambda path: path.name != "adapter_model.safetensors"):
            with self.assertRaisesRegex(ValueError, "missing local inputs: .*adapter_model.safetensors"):
                self.run_fixture(GOOD, fake_files=False)
        self.load.assert_not_called()
        self.make_env.assert_not_called()

    def test_digest_mismatch_and_override(self):
        base = {"path": "."}
        manifest = {capture.DECODER: capture.HASHES[capture.DECODER]}
        with patch.object(capture, "inputs", return_value=manifest), patch.object(Path, "exists", return_value=False):
            capture.verify_files(base, {})
            manifest[capture.DECODER] = "0" * 64
            with self.assertRaisesRegex(ValueError, "changed inference input"):
                capture.verify_files(base, {})
            with patch.object(Path, "exists", return_value=True), self.assertRaisesRegex(ValueError, "unmanifested"):
                capture.verify_files(base, {})


if __name__ == "__main__":
    unittest.main()

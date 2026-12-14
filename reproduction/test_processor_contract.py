"""Synthetic metadata and byte fixtures only. No transformers, weights, archived results or simulator."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace
from unittest.mock import Mock

from experiments.robot.libero.processor_contract import FirstImageProbe, ProcessorManifest, checked_first_action

ROOT = Path(__file__).resolve().parents[1] / "experiments/robot"
HASHES = {"openvla_utils.py": "df4b4a4a54896825be3cb0500a02f1fa2afe98d39f9f4b9c9f7d25a8ed049b5e",
          "robot_utils.py": "d513c071fb8eaade42a5bc591a48022c11b63bfd58380d0cf319dcc3bdabb976"}


def body(file, name, **namespace):
    raw = (ROOT / file).read_bytes()
    if sha256(raw).hexdigest() != HASHES[file]:
        raise ValueError("review changed loader source")
    module = compile(raw, file, "exec", dont_inherit=True)
    code, = (c for c in module.co_consts if isinstance(c, CodeType) and c.co_name == name)
    return FunctionType(code, namespace)


class Frame:
    dtype, shape, size, mode, palette = "uint8", (1, 2, 3), (2, 1), "RGB", None

    def __init__(self, raw):
        self.raw = raw

    def convert(self, mode):
        return self

    def tobytes(self):
        return self.raw

    def numpy(self):
        return self


class Pixels:
    dtype, shape = "torch.bfloat16", (1, 3, 1, 2)

    def detach(self):
        return self

    cpu = contiguous = clone = detach

    def untyped_storage(self):
        return bytes(range(12))


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.full, self.adapter = (Path(temp.name) / part for part in ("base", "adapter"))
        self.full.mkdir()
        self.adapter.mkdir()
        self.marker = self.adapter / "adapter_config.json"
        self.marker.write_text(json.dumps({"base_model_name_or_path": "synthetic/base"}))
        self.config = self.full / "preprocessor_config.json"
        raw = b'{"means":[[0.5,0.5,0.5]]}'
        self.config.write_bytes(raw)
        self.cfg = SimpleNamespace(pretrained_checkpoint=str(self.adapter), base_model_path=str(self.full),
                                   model_family="openvla", center_crop=True, unnorm_key="synthetic")
        self.manifest = ProcessorManifest("adapter", str(self.full), sha256(raw).hexdigest(), "synthetic/base")
        self.raw = Frame(bytes(range(6)))
        self.load = Mock()

    def test_both_modes_match_actual_loader_and_missing_marker_cannot_fall_back(self):
        legacy = body("openvla_utils.py", "get_processor", Path=Path,
                      AutoProcessor=SimpleNamespace(from_pretrained=lambda path, **kw: path))
        full = replace(self.manifest, mode="full", adapter_base_id=None)
        other = SimpleNamespace(pretrained_checkpoint=str(self.full))
        self.assertEqual(legacy(other), full.check(other)["source"])
        self.assertEqual(legacy(self.cfg), self.manifest.check(self.cfg)["source"])
        with self.assertRaisesRegex(ValueError, "marker"):
            full.check(self.cfg)
        self.marker.rename(self.adapter / "held.synthetic")
        self.assertEqual(legacy(self.cfg), str(self.adapter))  # silent legacy route change
        with self.assertRaisesRegex(ValueError, "marker"):
            FirstImageProbe(self.cfg, self.manifest, self.load, self.raw)
        self.load.assert_not_called()

    def test_changed_source_id_or_bytes_fail_before_loading(self):
        for change in ({"source": str(self.adapter)}, {"adapter_base_id": "other"}, {"mode": ""}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                FirstImageProbe(self.cfg, replace(self.manifest, **change), self.load, self.raw)
        self.config.write_text('{"means":[[0,0,0]]}')
        with self.assertRaisesRegex(ValueError, "metadata digest"):
            FirstImageProbe(self.cfg, self.manifest, self.load, self.raw)
        self.load.assert_not_called()

    def test_real_action_call_separates_pre_crop_rgb_and_post_transfer(self):
        cropped = Frame(bytes(reversed(range(6))))

        def cast(x, *args, **kw):
            return x

        tf = SimpleNamespace(convert_to_tensor=cast, float32="float32", clip_by_value=cast,
                             image=SimpleNamespace(convert_image_dtype=cast))
        action_fn = body("openvla_utils.py", "get_vla_action", Image=SimpleNamespace(fromarray=cast),
                         tf=tf, np=SimpleNamespace(array=cast), crop_and_resize=lambda *a: cropped,
                         torch=SimpleNamespace(inference_mode=nullcontext, bfloat16="bf16"),
                         nullcontext=nullcontext, DEVICE="cpu")
        get_action = body("robot_utils.py", "get_action", get_vla_action=action_fn, ACTION_DIM=7)
        processor, batch = self.load.return_value, self.load.return_value.return_value
        moved = Pixels()
        batch.to.return_value = {"pixel_values": moved}
        model = SimpleNamespace(predict_action=Mock(return_value=SimpleNamespace(shape=(7,))))
        actual, record = checked_first_action(self.cfg, model, {"full_image": self.raw}, "Test",
                                               manifest=self.manifest, local_factory=self.load, get_action=get_action,
                                               capture_tensor=True, versions={"transformers": "stand-in"})
        self.load.assert_called_once_with(str(self.full), local_files_only=True)
        processor.assert_called_once_with("In: What action should the robot take to test?\nOut:", cropped)
        batch.to.assert_called_once_with("cpu", dtype="bf16")
        model.predict_action.assert_called_once_with(pixel_values=moved, unnorm_key="synthetic", do_sample=False)
        self.assertIs(actual, model.predict_action.return_value)
        self.assertEqual(record["preprocessor_input"]["sha256"], sha256(self.raw.raw).hexdigest())
        self.assertEqual(record["processor_input"]["sha256"], sha256(cropped.raw).hexdigest())
        self.assertIsNone(record["processor_input"]["palette"])
        self.assertEqual(record["declared_versions"], {"transformers": "stand-in"})
        data = record["pixel_values_after_to"]
        self.assertEqual((data["dtype"], data["shape"], data["bytes"]), ("torch.bfloat16", [1, 3, 1, 2], 12))
        self.assertEqual(data["sha256"], sha256(bytes(range(12))).hexdigest())
        json.dumps(record, allow_nan=False)
        # Identical RGB bytes cannot certify a downstream tensor. Change the stand-in transfer only.
        moved.untyped_storage = lambda: bytes(reversed(range(12)))
        _, changed = checked_first_action(self.cfg, model, {"full_image": self.raw}, "Test",
                                          manifest=self.manifest, local_factory=self.load, get_action=get_action,
                                          capture_tensor=True, versions={"transformers": "stand-in"})
        self.assertNotEqual(changed.pop("pixel_values_after_to"), record.pop("pixel_values_after_to"))
        self.assertEqual(changed, record)

    def test_tensor_capture_is_opt_in_and_one_shot(self):
        payload = {"pixel_values": object()}
        self.load.return_value.return_value.to.return_value = payload
        probe = FirstImageProbe(self.cfg, self.manifest, self.load, self.raw)
        with self.assertRaisesRegex(ValueError, "completed"):
            probe.record()
        self.assertIs(probe("text", self.raw).to("cpu"), payload)
        self.assertNotIn("pixel_values_after_to", probe.record())
        with self.assertRaisesRegex(ValueError, "reuse"):
            probe("text", self.raw)

    def test_missing_or_malformed_tensor_cannot_produce_record(self):
        malformed = Pixels()
        malformed.shape = (1, 3, 2, 2)
        for payload in ({}, {"pixel_values": malformed}):
            self.load.return_value.return_value.to.return_value = payload
            probe = FirstImageProbe(self.cfg, self.manifest, self.load, self.raw, capture_tensor=True)
            with self.assertRaises(ValueError):
                probe("text", self.raw).to("cpu")
            with self.assertRaisesRegex(ValueError, "completed"):
                probe.record()


if __name__ == "__main__":
    unittest.main()

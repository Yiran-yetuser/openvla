"""Source-pinned first-query integration with synthetic files, pixels, processor, decoder and arithmetic."""

import io
import os
import unittest
from collections.abc import Mapping
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import CodeType, FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock

from reproduction import test_processor_contract as fixture
from reproduction.action_token_capture import DECODER, HASHES
from reproduction.first_image_generation import checked_first_generation
from reproduction.test_action_token_witnesses import Row, Vec


def prediction(torch):
    # Load only the function's code, never the external ML stack or archived numeric fixtures.
    raw = DECODER.read_bytes()
    if sha256(raw).hexdigest() != HASHES[DECODER]:
        raise ValueError("review changed decoder")
    code = compile(raw, str(DECODER), "exec", dont_inherit=True)
    for name in ("OpenVLAForActionPrediction", "predict_action"):
        code, = (c for c in code.co_consts if isinstance(c, CodeType) and c.co_name == name)
    np = SimpleNamespace(array=Vec, ones_like=lambda x, dtype: [True] * len(x),
                         clip=lambda x, a_min, a_max: Vec(max(a_min, min(a_max, t)) for t in x),
                         where=lambda mask, x, y: Vec(a if flag else b for flag, a, b in zip(mask, x, y)))
    return FunctionType(code, {"torch": torch, "np": np})


class Batch(Mapping):
    """Model .to() returning a different batch; optionally rebuild a tensor during ** expansion."""

    def __init__(self):
        self.values_by_key = {"input_ids": Row((1, 29871)), "pixel_values": fixture.Pixels()}
        self.rebuild = False
        self.reads = 0

    def __getitem__(self, key):
        if key == "pixel_values":
            self.reads += 1
            if self.rebuild and self.reads > 1:
                return fixture.Pixels()  # distinct object, identical dtype, shape and bytes
        return self.values_by_key[key]

    def __iter__(self):
        return iter(self.values_by_key)

    def __len__(self):
        return len(self.values_by_key)


class Decoder:
    training, vocab_size = False, 32000
    bin_centers = Vec((2 * k + 1) / 255 - 1 for k in range(255))

    def __init__(self, torch):
        self.predict_action = MethodType(prediction(torch), self)
        self.calls = []
        self.before_generate = self.inside_generate = None

    def get_action_dim(self, key):
        hook, self.before_generate = self.before_generate, None
        if hook:
            hook()  # The pinned decoder evaluates its dimension immediately before self.generate.
        return 7

    def get_action_stats(self, key):
        return {"q01": [-1.] * 7, "q99": [1.] * 7}

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        if self.inside_generate:
            self.inside_generate(kwargs["pixel_values"])
        return Row(prompt.data + (31872,) * 7)

    def eval(self):
        return self


class GenerationTests(unittest.TestCase):
    def setUp(self):
        fixture.Tests.setUp(self)
        self.cfg.__dict__.update(load_in_4bit=True, load_in_8bit=False, bnb_double_quant=True,
                                 prepare_for_kbit_inference=False)
        self.off = self.full.parent / "official"
        self.off.mkdir()
        (self.off / self.config.name).write_bytes(self.config.read_bytes())
        self.full_manifest = replace(self.manifest, mode="full", source=str(self.off), adapter_base_id=None)
        self.batch = Batch()
        self.transfer = Mock(return_value=self.batch)
        self.processor = Mock(return_value=SimpleNamespace(to=self.transfer))
        self.auto = Mock()
        self.auto.from_pretrained.return_value = self.processor
        self.select = fixture.body("openvla_utils.py", "get_processor", Path=Path, AutoProcessor=self.auto)
        self.torch = SimpleNamespace(inference_mode=nullcontext, bfloat16="bf16", all=bool)

        def identity(x, *a, **kw):
            return x

        tf = SimpleNamespace(convert_to_tensor=identity, clip_by_value=identity, float32="fp32",
                             image=SimpleNamespace(convert_image_dtype=identity))
        vla_action = fixture.body("openvla_utils.py", "get_vla_action", Image=SimpleNamespace(fromarray=identity),
                                  tf=tf, torch=self.torch, np=SimpleNamespace(array=identity), DEVICE="cpu",
                                  nullcontext=nullcontext, crop_and_resize=lambda image, scale, n: image)
        self.action = fixture.body("robot_utils.py", "get_action", get_vla_action=vla_action, ACTION_DIM=7)
        self.obs = {"full_image": self.raw}

    def load_model(self, full=False):
        self.cfg.pretrained_checkpoint = str(self.off if full else self.adapter)
        self.cfg.bnb_double_quant = not full
        self.inner = Decoder(self.torch)
        auto_model, adapter = Mock(), Mock()
        auto_model.from_pretrained.return_value = self.inner
        adapter.from_pretrained.return_value = SimpleNamespace(
            base_model=SimpleNamespace(model=self.inner), predict_action=self.inner.predict_action, eval=Mock())
        load = fixture.body("openvla_utils.py", "get_vla", Path=Path, os=os, torch=self.torch,
                            AutoImageProcessor=Mock(), PrismaticImageProcessor=object, PrismaticProcessor=object,
                            AutoConfig=Mock(), OpenVLAConfig=object, OpenVLAForActionPrediction=object,
                            AutoModelForVision2Seq=auto_model, AutoProcessor=self.auto, PeftModel=adapter,
                            BitsAndBytesConfig=lambda **opts: opts)
        with redirect_stdout(io.StringIO()):
            self.model = fixture.body("robot_utils.py", "get_model", get_vla=load)(self.cfg, False)
        self.assertEqual(auto_model.from_pretrained.call_args.args, (str(self.off if full else self.full),))
        self.assertEqual(adapter.from_pretrained.call_count, int(not full))

    def guarded(self, manifest):
        return checked_first_generation(self.cfg, self.model, self.obs, "Test", manifest=manifest,
                                        get_processor=self.select, get_action=self.action)

    def test_real_loader_paths_one_transfer_and_one_generation(self):
        for full, manifest in ((False, self.manifest), (True, self.full_manifest)):
            self.load_model(full)
            ordinary = self.action(self.cfg, self.model, self.obs, "Test", processor=self.select(self.cfg))
            self.assertEqual(self.auto.from_pretrained.call_args.args, (manifest.source,))
            old_call, = self.inner.calls
            self.inner.calls.clear()
            self.auto.reset_mock()
            self.processor.reset_mock()
            self.transfer.reset_mock()
            action, receipt = self.guarded(manifest)
            self.assertEqual(action, ordinary)
            self.auto.from_pretrained.assert_called_once_with(
                manifest.source, local_files_only=True, trust_remote_code=True)
            self.processor.assert_called_once()
            self.transfer.assert_called_once_with("cpu", dtype="bf16")
            self.assertEqual(self.inner.calls, [old_call])
            self.assertIs(self.inner.calls[0][1]["pixel_values"], self.batch.values_by_key["pixel_values"])
            self.assertEqual(receipt["processor"]["mode"], manifest.mode)
            self.assertTrue(receipt["same_pixel_object_at_generate"])
            self.assertEqual(receipt["pixel_values_after_to"], receipt["pixel_values_at_generate"])
            self.assertIs(self.select.__globals__["AutoProcessor"], self.auto)

    def test_mode_or_source_drift_never_reaches_processor(self):
        self.load_model()
        for change in ({"mode": "full"}, {"source": str(self.off)}, {"preprocessor_sha256": "0" * 64},
                       {"adapter_base_id": "wrong"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.guarded(replace(self.manifest, **change))
        self.marker.rename(self.adapter / "missing.synthetic")
        with self.assertRaisesRegex(ValueError, "marker"):
            self.guarded(self.manifest)
        self.auto.from_pretrained.assert_not_called()
        self.assertEqual(self.inner.calls, [])

    def test_full_receiver_cannot_masquerade_as_adapter(self):
        self.load_model(full=True)
        self.cfg.pretrained_checkpoint = str(self.adapter)
        with self.assertRaisesRegex(ValueError, "receiver"):
            self.guarded(self.manifest)
        self.assertEqual(self.inner.calls, [])

    def test_equal_byte_rebuild_is_not_same_object_evidence(self):
        self.load_model()
        self.batch.rebuild = True
        with self.assertRaisesRegex(ValueError, "replaced"):
            self.guarded(self.manifest)
        self.assertEqual(self.batch.reads, 2)
        self.assertEqual(self.inner.calls, [])

    def test_same_object_in_place_change_inside_predict_action(self):
        self.load_model(full=True)
        pixels = self.batch.values_by_key["pixel_values"]
        self.inner.before_generate = lambda: setattr(pixels, "untyped_storage", lambda: bytes(reversed(range(12))))
        with self.assertRaisesRegex(ValueError, "changed before generate"):
            self.guarded(self.full_manifest)
        self.assertEqual(self.inner.calls, [])

    def test_shape_drift_with_identical_raw_bytes(self):
        self.load_model()
        pixels = self.batch.values_by_key["pixel_values"]
        self.inner.before_generate = lambda: setattr(pixels, "shape", (1, 3, 2, 1))
        with self.assertRaisesRegex(ValueError, "changed before generate"):
            self.guarded(self.manifest)
        self.assertEqual(self.inner.calls, [])

    def test_record_describes_entry_not_backend_consumption(self):
        self.load_model(full=True)
        # A change made INSIDE generate is deliberately outside the claimed boundary.
        self.inner.inside_generate = lambda p: setattr(p, "untyped_storage", lambda: bytes(12))
        _, receipt = self.guarded(self.full_manifest)
        self.assertEqual(len(self.inner.calls), 1)
        self.assertEqual(receipt["pixel_values_at_generate"]["sha256"], sha256(bytes(range(12))).hexdigest())
        self.assertEqual(self.batch.values_by_key["pixel_values"].untyped_storage(), bytes(12))

    def test_adapter_marker_removed_during_query(self):
        self.load_model()
        self.inner.before_generate = lambda: self.marker.rename(self.adapter / "missing.synthetic")
        with self.assertRaisesRegex(ValueError, "marker"):
            self.guarded(self.manifest)
        self.processor.assert_called_once()
        self.assertEqual(self.inner.calls, [])


if __name__ == "__main__":
    unittest.main()

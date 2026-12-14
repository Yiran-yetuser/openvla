"""Opt-in, one-shot OpenVLA image evidence through the entry to decoder.generate.

Pass a preloaded full or PEFT model, a trusted ProcessorManifest, and the
project's get_processor and get_action. No model/processor imports or loads at
module import. This is not an evaluation launcher or a replacement token gate.
The trusted loader implementation and local dependencies remain prerequisites.
The receipt covers the original generate call boundary, not a forward kernel,
concurrent changes after inspection, checkpoint identity, or task performance.

Synthetic tests only: python3 -B -S -m unittest reproduction.test_first_image_generation
Future paired check: use one shared pre-crop frame and instruction, one call
per already-qualified model, and compare both RGB digests before typed tensor
digests. No simulator steps or additional generation calls are required.
"""

from functools import partial
from types import FunctionType, MethodType, SimpleNamespace

from experiments.robot.libero.processor_contract import FirstImageProbe, require, tensor_summary
from reproduction.action_token_capture import DECODER, LOADER, ROBOT, check_source


def _local_processor(loader, cfg, expected_path, *, local_files_only):
    """Execute the pinned selector with a private factory; do not patch any module or class."""
    factory = loader.__globals__["AutoProcessor"]

    def checked(path, **options):
        require(str(path) == expected_path and local_files_only is True, "unexpected processor dispatch")
        return factory.from_pretrained(path, local_files_only=True, **options)

    namespace = dict(loader.__globals__, AutoProcessor=SimpleNamespace(from_pretrained=checked))
    return FunctionType(loader.__code__, namespace)(cfg)


class _GenerationProbe(FirstImageProbe):
    """A private receiver for the pinned prediction function, never the backend's generate method."""

    def __init__(self, cfg, model, frame, manifest, get_processor, versions):
        method = getattr(model, "predict_action", None)
        require(isinstance(method, MethodType), "opaque action decoder")
        decoder = method.__self__
        if manifest.mode == "adapter":
            inner = getattr(getattr(model, "base_model", None), "model", None)
            require(decoder is inner and decoder is not model, "adapter receiver mismatch")
        else:
            require(manifest.mode == "full" and decoder is model, "full receiver mismatch")
        check_source(method.__func__, DECODER, "OpenVLAForActionPrediction.predict_action")
        self._generate = getattr(decoder, "generate", None)
        require(isinstance(self._generate, MethodType) and self._generate.__self__ is decoder
                and decoder.training is False, "need an evaluation decoder with a bound generate")
        self._predict = method.__func__
        self._openvla_kbit_inference_prepared = getattr(model, "_openvla_kbit_inference_prepared", False)
        self.get_action_dim, self.get_action_stats = decoder.get_action_dim, decoder.get_action_stats
        self.bin_centers, self.vocab_size = decoder.bin_centers, decoder.vocab_size
        self._cfg, self._manifest = cfg, manifest
        self._pixels = None
        # Capture from a single mapping lookup below, not two possibly distinct __getitem__ results.
        super().__init__(cfg, manifest, partial(_local_processor, get_processor, cfg), frame,
                         capture_tensor=False, versions=versions)

    def to(self, *args, **kwargs):
        batch = super().to(*args, **kwargs)
        try:
            pixels = batch["pixel_values"]
        except (KeyError, TypeError) as exc:
            raise ValueError("missing pixel_values after transfer") from exc
        self._record["pixel_values_after_to"] = tensor_summary(pixels)
        self._pixels = pixels
        return batch

    def predict_action(self, **kwargs):
        require(self._pixels is not None and kwargs.get("unnorm_key") == self._cfg.unnorm_key,
                "unexpected first-action request")
        return self._predict(self, **kwargs)

    def generate(self, input_ids, **kwargs):
        expected, self._pixels = self._pixels, None
        require(expected is not None and kwargs.get("pixel_values") is expected,
                "pixel_values replaced or missing before generate")
        require(kwargs.get("do_sample") is False and kwargs.get("max_new_tokens") == 7, "unexpected generation")
        require(self._manifest.check(self._cfg) == self._record["processor"]
                and self._cfg.center_crop is self._record["center_crop"], "processor route changed before generate")
        current = tensor_summary(expected)
        require(current == self._record["pixel_values_after_to"], "pixel_values changed before generate")
        self._record["pixel_values_at_generate"] = current
        return self._generate(input_ids, **kwargs)


def checked_first_generation(cfg, model, observation, task, *, manifest, get_processor, get_action, versions=None):
    """Require identity AND equal typed bytes. A valid copy is still outside this strict evidence contract."""
    check_source(get_processor, LOADER, "get_processor")
    check_source(get_action, ROBOT, "get_action")
    check_source(get_action.__globals__.get("get_vla_action"), LOADER, "get_vla_action")
    probe = _GenerationProbe(cfg, model, observation["full_image"], manifest, get_processor, versions)
    action = get_action(cfg, probe, observation, task, processor=probe)
    receipt = probe.record()
    require("pixel_values_at_generate" in receipt and probe._pixels is None, "missing generation boundary")
    receipt["same_pixel_object_at_generate"] = True
    return action, receipt

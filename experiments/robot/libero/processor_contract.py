"""Opt-in, one-query LIBERO processor check; not imported by the historical evaluator.

Use manifest.check(cfg) for a CPU-only metadata check. For a future first call,
use checked_first_action with the project's get_action. The factory receives
one verified local source, not the checkpoint selector. Supply only a trusted
factory and local metadata. Neither path equality nor one image establishes
model, processor-code, historical-input or behavioral equivalence. Version
strings are caller-declared. Run just the synthetic tests with:
python3 -B -S -m unittest reproduction.test_processor_contract
"""

import sys
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from json import loads
from math import prod
from pathlib import Path
from typing import Optional


def require(ok, message):
    if not ok:
        raise ValueError("processor contract: " + message)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate metadata field")
    return result


@dataclass(frozen=True)
class ProcessorManifest:
    mode: str                          # explicitly "full" or "adapter"
    source: str                        # expected absolute local processor directory
    preprocessor_sha256: str           # trusted preprocessor_config.json digest, not a model digest
    adapter_base_id: Optional[str] = None  # exact base_model_name_or_path, independent of local path

    def check(self, cfg):
        require(self.mode in ("full", "adapter"), "missing or invalid checkpoint mode")
        checkpoint = Path(cfg.pretrained_checkpoint)
        require(checkpoint.is_absolute() and checkpoint.is_dir(), "need a local checkpoint directory")
        marker = checkpoint / "adapter_config.json"
        adapter = marker.is_file()  # Same discriminator as experiments.robot.openvla_utils.get_processor.
        require(adapter == (self.mode == "adapter"), "adapter marker disagrees with declared mode")
        require(adapter or not (marker.exists() or marker.is_symlink()), "ambiguous adapter marker")
        selected = Path(cfg.base_model_path) if adapter else checkpoint
        require(selected.is_absolute() and ".." not in selected.parts and str(selected) == self.source
                and selected.is_dir(), "processor source path mismatch")
        marker_digest = None
        if adapter:
            raw = marker.read_bytes()
            marker_digest = sha256(raw).hexdigest()
            cfg_json = loads(raw, object_pairs_hook=unique)
            require(isinstance(cfg_json, dict) and isinstance(self.adapter_base_id, str)
                    and self.adapter_base_id.strip() and cfg_json.get("base_model_name_or_path") == self.adapter_base_id,
                    "adapter base ID mismatch")
        else:
            require(self.adapter_base_id is None, "full checkpoint must not declare adapter base ID")
        digest = sha256((selected / "preprocessor_config.json").read_bytes()).hexdigest()
        require(digest == self.preprocessor_sha256, "preprocessor metadata digest mismatch")
        return {"mode": self.mode, "source": str(selected), "preprocessor_config_sha256": digest,
                "adapter_base_id": self.adapter_base_id, "adapter_config_sha256": marker_digest}


def summary(raw, dtype, shape, width):
    require(all(type(n) is int and n > 0 for n in shape) and len(raw) == prod(shape) * width,
            "shape or byte length mismatch")
    return {"dtype": dtype, "shape": list(shape), "bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def tensor_summary(tensor):
    """Hash the post-.to() tensor, not a recast float view or a larger backing allocation."""
    widths = {"torch.bfloat16": 2, "torch.float16": 2, "torch.float32": 4}
    dtype, shape = str(tensor.dtype), tuple(tensor.shape)
    require(dtype in widths and len(shape) == 4 and shape[0] == 1, "need batch-one floating pixel_values")
    isolated = tensor.detach().cpu().contiguous().clone()
    return {**summary(bytes(isolated.untyped_storage()), dtype, shape, widths[dtype]), "byteorder": sys.byteorder}


class FirstImageProbe:
    """Only the processor(prompt, PIL_image).to(...) protocol, one image and one call."""

    def __init__(self, cfg, manifest, local_factory, frame, *, capture_tensor=False, versions=None):
        source = manifest.check(cfg)
        require(type(cfg.center_crop) is bool and type(capture_tensor) is bool, "ambiguous crop or capture flag")
        require(len(frame.shape) == 3 and frame.shape[-1] == 3 and str(frame.dtype) == "uint8", "need HWC uint8 RGB")
        versions = {} if versions is None else versions
        require(type(versions) is dict and all(type(k) is str and type(v) is str for k, v in versions.items()),
                "versions must be declared strings")
        self._record = {"processor": source, "center_crop": cfg.center_crop, "declared_versions": versions.copy(),
                        "preprocessor_input": {"stage": "resized_before_center_crop",
                                               **summary(frame.tobytes(), "uint8", frame.shape, 1)}}
        self._processor = local_factory(source["source"], local_files_only=True)
        self._record["processor_class"] = f"{type(self._processor).__module__}.{type(self._processor).__qualname__}"
        self._capture = capture_tensor
        self._batch = None
        self._done = False

    def __call__(self, prompt, image):
        require("processor_input" not in self._record, "cannot reuse a first-image probe")
        require(image.mode == "RGB" and image.palette is None, "expected RGB image without a palette")
        w, h = image.size
        self._record["processor_input"] = {"stage": "PIL_after_optional_crop", "mode": image.mode,
                                           "palette": None, **summary(image.tobytes(), "uint8", (h, w, 3), 1)}
        self._batch = self._processor(prompt, image)
        return self

    def to(self, *args, **kwargs):
        require(self._batch is not None, "missing or consumed processor batch")
        batch, self._batch = self._batch, None
        moved = batch.to(*args, **kwargs)
        if self._capture:
            require("pixel_values" in moved, "no pixel_values after transfer")
            self._record["pixel_values_after_to"] = tensor_summary(moved["pixel_values"])
        self._done = True
        return moved

    def record(self):
        require(self._done, "no completed processor call")
        return deepcopy(self._record)


def checked_first_action(cfg, model, observation, task, *, manifest, local_factory, get_action,
                         capture_tensor=False, versions=None):
    """Use the same observation/config for the record and the unmodified project action call."""
    probe = FirstImageProbe(cfg, manifest, local_factory, observation["full_image"],
                            capture_tensor=capture_tensor, versions=versions)
    action = get_action(cfg, model, observation, task, processor=probe)
    return action, probe.record()

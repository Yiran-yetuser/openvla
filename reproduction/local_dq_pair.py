"""One fresh, fixed-input local-3500 DQ pair. An opt-in audit, NOT a launcher.

Before either load, seal independent input/asset pins and an external prior-use
ledger with Pair(...). Call observe on each active PEFT model, off then on;
release each model separately. Pass the qualified backend's Linear4bit class.
No imports of ML code, model I/O, seed reservation, generation or scoring here.
The caller must authenticate the ledger, manifest measurements, loader and
backend; this checks consistency, not their origin or the kernel actually run.
Even a later one-call difference would apply only to this input, not success.

Digests cover the whole base inventory (including tokenizer), actual adapter
and metadata, both resolved processor sources, input stages, template and
prepared prompt, environment and hardware identity. statistics is the canonical
JSON digest of effective norm_stats, typed_pixels includes dtype and shape.
"""
import json
from copy import deepcopy
from hashlib import sha256

from experiments.robot.libero.action_contract import ActionContract, require, validate_pin
from reproduction.first_image_preflight import BASE, LOCAL

PINS = ("base_inventory", "adapter_3500", "adapter_config", "processor_config", "processor_sources",
        "statistics", "source_rgb", "resized_rgb", "cropped_rgb", "typed_pixels", "prompt_ids",
        "template", "environment", "device_identity")
FIXED = {"resize": "agentview-rot180-jpeg-lanczos3-aa-224", "crop_area": 0.9, "greedy": True,
         "queries": 1, "new_tokens": 7, "score": "exact-action-ids-and-command", "device": "cuda:0",
         "loader": "df4b4a4a54896825be3cb0500a02f1fa2afe98d39f9f4b9c9f7d25a8ed049b5e",
         "resize_code": "6c162ce0954c8659018ee8ff1604a33904b50ac0631a8ca0f8bf1f7a4d25181d"}


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _loaded(model, linear4bit, flag, manifest):
    """Read decoder config AND materialized per-layer metadata; never compare compressed payloads."""
    base = model.base_model.model
    require(model.predict_action.__self__ is base and model.training is base.training is False
            and base.is_loaded_in_4bit is True and getattr(model, "_openvla_kbit_inference_prepared", False) is False,
            "require active 4-bit adapter decoder")
    require(digest(model.norm_stats) == digest(base.norm_stats) == manifest["statistics"],
            "effective statistics mismatch")
    key = "libero_spatial_no_noops"
    stats = base.norm_stats[key]["action"]
    ActionContract.from_stats("libero_spatial", key, stats)
    require(base.get_action_dim(key) == 7 and digest(base.get_action_stats(key)) == digest(stats),
            "decoder action statistics mismatch")
    q = base.config.quantization_config
    rest = dict(q.to_dict())
    require(q.load_in_4bit is True and q.load_in_8bit is False and q.bnb_4bit_quant_type == "nf4"
            and str(q.bnb_4bit_compute_dtype) == "torch.bfloat16"
            and q.bnb_4bit_use_double_quant is flag and rest.pop("bnb_4bit_use_double_quant", None) is flag,
            "CLI and loaded quantization config disagree")
    layers, nested, adapters = {}, 0, []
    for name, module in base.named_modules():
        if hasattr(module, "lora_A"):
            require(module.disable_adapters is False and module.merged is False
                    and list(module.active_adapters) == ["default"]
                    and "default" in module.lora_A and "default" in module.lora_B,
                    "inactive, switched or merged adapter")
            adapters.append(name)
        if type(module) is not linear4bit:
            continue
        state = module.weight.quant_state
        require(name and name not in layers and state.quant_type == "nf4"
                and str(module.compute_dtype) == "torch.bfloat16" and str(module.weight.device) == manifest["device"]
                and state.nested is flag and (state.state2 is not None) is flag, "invalid layer or nested state")
        shape, blocks = list(state.shape), state.absmax.numel()
        require(len(shape) == 2 and all(type(n) is int and n > 0 for n in (*shape, state.blocksize, blocks)),
                "missing layer dimensions")
        layers[name] = (shape, str(state.dtype), state.blocksize, blocks)
        nested += state.nested
    require(layers and adapters, "missing materialized 4-bit or LoRA layers")
    shared = {"quant_config_except_dq": digest(rest), "ordered_layout": digest(list(layers.items())),
              "active_lora_layout": digest(adapters),
              "layer_count": len(layers), "backend": linear4bit.__module__ + "." + linear4bit.__qualname__}
    return {"source": "model.base_model.model.config.quantization_config",
            "quant_type": q.bnb_4bit_quant_type, "compute_dtype": str(q.bnb_4bit_compute_dtype),
            "bnb_4bit_use_double_quant": q.bnb_4bit_use_double_quant, "nested_layer_count": nested,
            "shared": shared}


class Pair:
    def __init__(self, plan, *, used_seeds, used_inputs):
        require(type(plan) is dict and set(plan) == {*PINS, *FIXED, "seed"}
                and digest({k: plan[k] for k in FIXED}) == digest(FIXED), "incomplete or changed design")
        for key in PINS:
            validate_pin(plan[key])
        require(type(used_seeds) is frozenset and 7 in used_seeds and all(type(x) is int for x in used_seeds)
                and type(used_inputs) is frozenset and used_inputs, "need prior-use evidence")
        for pin in used_inputs:
            validate_pin(pin)
        require(type(plan["seed"]) is int and 0 <= plan["seed"] < 2**32 and plan["seed"] not in used_seeds
                and plan["source_rgb"] not in used_inputs, "used or invalid seed/input")
        self._pin = digest(plan)
        self._prior = digest([sorted(used_seeds), sorted(used_inputs)])
        self._arms = []
        self._failed = False

    def observe(self, measured, cfg, model, *, linear4bit):
        require(not self._failed and len(self._arms) < 2, "pair stopped or complete")
        self._failed = True  # A failed arm cannot be replaced.
        require(digest(measured) == self._pin, "side variable changed")
        cli = dict(vars(cfg))
        flag = cli.pop("bnb_double_quant", None)
        require(flag is bool(self._arms) and cfg.bnb_double_quant is flag and cfg.seed == measured["seed"]
                and type(cfg.seed) is int and cfg.center_crop is True and cfg.prepare_for_kbit_inference is False
                and cfg.load_in_4bit is True and cfg.load_in_8bit is False
                and cfg.pretrained_checkpoint == str(LOCAL) and cfg.base_model_path == str(BASE)
                and cfg.unnorm_key == "libero_spatial_no_noops", "wrong CLI, checkpoint or arm order")
        try:
            arm = _loaded(model, linear4bit, flag, measured)
        except (AttributeError, TypeError, KeyError) as exc:
            raise ValueError("missing loaded DQ evidence") from exc
        arm["bnb_double_quant"] = flag
        arm["shared"]["cli_except_dq"] = digest(cli)
        if self._arms:
            require(arm["shared"] == self._arms[0]["shared"], "runtime side variable or ordered layout changed")
        self._arms.append(arm)
        self._failed = False

    def receipt(self):
        require(not self._failed and len(self._arms) == 2, "missing a verified load")
        return {"scope": "paired-load-metadata-only", "manifest_sha256": self._pin,
                "prior_ledger_sha256": self._prior, "arms": deepcopy(self._arms)}


if __name__ == "__main__":
    print(json.dumps({"status": "blocked_no_runtime_evidence", "required_pins": PINS, "fixed": FIXED,
                      "needs": ["external fresh seed/input ledger", "independent measured manifests",
                                "two sequential loaded PEFT configs and Linear4bit states (off, on)"]}))
    raise SystemExit(1)

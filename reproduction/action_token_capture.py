"""Opt-in capture for the archived clean_task_v1 loader. No imports of the ML stack at module load."""

import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import CodeType, FunctionType, MethodType

from experiments.robot.libero.action_contract import require
from experiments.robot.libero.action_tokens import GenerationEvidence, checked_action_ids, verify_generation
from reproduction.task6_action_controls import ARCHIVES, PILOT, bound_record
from reproduction.task6_token_controls import AUDIT, DIGESTS, read

ROOT = Path(__file__).resolve().parents[1]
PIN = "badcb7bf0b4ca5376543a313a460b2ebea4a47dfc7de8c36b44fb1d71c28bf0a"
ROBOT = ROOT / "experiments/robot/robot_utils.py"
LOADER = ROBOT.with_name("openvla_utils.py")
DECODER = ROOT / "prismatic/extern/hf/modeling_prismatic.py"
HASHES = {
    ROBOT: "d513c071fb8eaade42a5bc591a48022c11b63bfd58380d0cf319dcc3bdabb976",
    LOADER: "df4b4a4a54896825be3cb0500a02f1fa2afe98d39f9f4b9c9f7d25a8ed049b5e",
    DECODER: "9ce241c5ca09a4bed73654d0ca509baaff0fc5887d0bdd62e360ca8254f7794a",
}
ADAPTER_INPUTS = ("adapter_model.safetensors", "adapter_config.json", "dataset_statistics.json")


def inputs(base, pilot):
    files = {Path(base["path"]) / k: v["sha256"] for k, v in base["files"].items()}
    files.update({Path(pilot["checkpoint"]) / k: pilot["snapshot_sha256"][k] for k in ADAPTER_INPUTS})
    require(len(files) == 15 and base["files"][DECODER.name]["sha256"] == HASHES[DECODER],
            "unexpected inference manifest")
    return files


def verify_files(base, pilot):
    files = inputs(base, pilot)
    missing = [p.name for p in files if not p.is_file()]
    require(not missing, f"missing local inputs: {missing}")
    # Refuse unpinned overrides that the same loader may prefer to the manifest.
    for name in ("model.safetensors", "adapter_config.json", "generation_config.json",
                 "added_tokens.json", "tokenizer.model"):
        require(not (Path(base["path"]) / name).exists(), f"unmanifested loader input: {name}")
    for path, expected in files.items():
        digest = sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        require(digest.hexdigest() == expected, f"changed inference input: {path.name}")


def check_source(function, path, name):
    """Compare live code to the named function compiled from tracked, digest-bound bytes."""
    require(isinstance(function, FunctionType) and Path(function.__code__.co_filename).name == path.name,
            f"unknown implementation: {name}")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == HASHES[path], f"changed source: {path.name}")
    code = compile(raw, function.__code__.co_filename, "exec", dont_inherit=True)
    for component in name.split("."):
        code, = (item for item in code.co_consts if isinstance(item, CodeType) and item.co_name == component)
    require(code == function.__code__, f"runtime code differs: {name}")


def admit(cfg, get_model, get_processor, get_action):
    """Run before get_model. This is not a GPU scheduler or permission to run."""
    base, pilot = read(AUDIT)["base"], bound_record(PILOT, ARCHIVES[PILOT])
    require(cfg.capture_action_tokens is True and cfg.trace_actions is True and cfg.fail_fast is True
            and cfg.use_wandb is False and cfg.expected_action_contract_sha256 == PIN,
            "capture requires strict local action tracing")
    require(cfg.model_family == "openvla" and cfg.task_suite_name == "libero_spatial" and cfg.task_ids == [6]
            and cfg.seed == 7 and cfg.num_steps_wait == 10 and cfg.center_crop is False
            and cfg.load_in_4bit is True and cfg.load_in_8bit is False and cfg.bnb_double_quant is False
            and type(cfg.prepare_for_kbit_inference) is bool
            and (cfg.initial_state_offset, cfg.num_trials_per_task) in ((0, 1), (1, 1), (0, 2))
            and cfg.pretrained_checkpoint == pilot["checkpoint"] and cfg.base_model_path == base["path"],
            "not the archived task-6 step-050 configuration")
    require(all(os.environ.get(key) == "1" for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")),
            "require offline model loading")
    import peft
    import transformers

    require(transformers.__version__ == "4.40.1" and peft.__version__ == "0.11.1",
            "unsupported HF/PEFT versions")
    check_source(get_model, ROBOT, "get_model")
    check_source(get_action, ROBOT, "get_action")
    check_source(get_processor, LOADER, "get_processor")
    check_source(get_model.__globals__.get("get_vla"), LOADER, "get_vla")
    check_source(get_action.__globals__.get("get_vla_action"), LOADER, "get_vla_action")
    if cfg.prepare_for_kbit_inference:
        check_source(get_model.__globals__["get_vla"].__globals__.get("prepare_vla_for_kbit_inference"),
                     LOADER, "prepare_vla_for_kbit_inference")
    verify_files(base, pilot)
    return pilot


def integer_row(tensor):
    import torch

    require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.long and tensor.ndim == 2
            and tensor.shape[0] == 1, "missing batch-one integer token tensor")
    row, = tensor.tolist()
    require(isinstance(row, list) and all(type(x) is int for x in row), "invalid raw token payload")
    return tuple(row)


class TokenCapture:
    """Per-run receiver for the pinned predict_action only; generate stays bound to the real model."""

    def __init__(self, cfg, pilot, model, processor, contract):
        import peft
        import transformers
        from transformers.generation.utils import GenerationMixin

        require(type(model) is peft.PeftModel, "unsupported HF/PEFT backend")
        method = model.predict_action
        require(isinstance(method, MethodType) and method.__self__ is model.base_model.model,
                "unknown prediction receiver")
        check_source(method.__func__, DECODER, "OpenVLAForActionPrediction.predict_action")
        decoder = method.__self__
        self._generate = decoder.generate
        require(isinstance(self._generate, MethodType) and self._generate.__self__ is decoder
                and self._generate.__func__ is GenerationMixin.generate and decoder.training is False,
                "unsupported generation backend")
        self._openvla_kbit_inference_prepared = getattr(model, "_openvla_kbit_inference_prepared", False)
        require(self._openvla_kbit_inference_prepared is cfg.prepare_for_kbit_inference,
                "preparation/autocast path changed")
        self._path = "compatible" if cfg.prepare_for_kbit_inference else "default"
        self._rows = {row["trial"]: row for row in pilot["paths"][self._path]["rows"]}
        self._instruction = pilot["instruction"]
        self._contract = contract
        self._predict = method.__func__
        self.get_action_stats, self.get_action_dim = decoder.get_action_stats, decoder.get_action_dim
        self.bin_centers, self.vocab_size = decoder.bin_centers, decoder.vocab_size
        self._vocab = processor.tokenizer.vocab_size
        self._edges = decoder.config.n_action_bins
        self._eos = processor.tokenizer.eos_token_id
        require(type(self._eos) is int and 0 <= self._eos < 31744
                and type(decoder.generation_config.eos_token_id) is int
                and decoder.generation_config.eos_token_id == self._eos
                and (self._vocab, self.vocab_size, self._edges) == (32000, 32000, 256),
                "unsupported tokenizer, decoder or EOS declaration")
        self.provenance = {"schema": "task6-token-capture-v1", "path": self._path,
                           "transformers": transformers.__version__, "peft": peft.__version__,
                           "base_manifest_sha256": DIGESTS[AUDIT], "pilot_manifest_sha256": ARCHIVES[PILOT],
                           "source_sha256": {path.name: value for path, value in HASHES.items()}}
        self._query = self._prompt = self._evidence = self._checked = None

    def begin(self, trial, step, instruction, state, image_hash):
        require(self._query is None, "prior evidence not consumed")
        row = self._rows[trial]
        require(instruction == self._instruction, "wrong task-6 instruction")
        if step == 0:
            require(list(state.shape) == row["init_state_shape"] and str(state.dtype) == row["init_state_dtype"]
                    and sha256(state.tobytes()).hexdigest() == row["init_state_sha256"]
                    and image_hash == row["first_image_sha256"], "initial state or first image mismatch")
        self._query = {"trial": trial, "step": step, "image_sha256": image_hash,
                       "init_state_sha256": row["init_state_sha256"]}

    def generate(self, input_ids, **kwargs):
        require(self._query is not None and self._prompt is None
                and kwargs.get("max_new_tokens") == 7 and kwargs.get("do_sample") is False,
                "unexpected generation request")
        self._prompt = integer_row(input_ids)
        output = self._generate(input_ids, **kwargs)
        self._evidence = GenerationEvidence(self._prompt, integer_row(output), self._vocab,
                                            self.vocab_size, self._edges, (self._eos,))
        checked_action_ids(self._evidence)  # Reject before the legacy suffix slice and clipping.
        return output

    def predict_action(self, **kwargs):
        require(self._query is not None and self._prompt is None and kwargs.get("unnorm_key") == self._contract.key,
                "unexpected action request")
        policy = self._predict(self, **kwargs)
        self._checked = verify_generation(self._contract, policy.tolist(), self._evidence)
        return policy

    def take(self, policy, image_hash):
        require(self._checked is not None and self._checked.policy == tuple(policy)
                and self._query["image_sha256"] == image_hash, "unbound action evidence")
        result = asdict(self._evidence)
        self._query = self._prompt = self._evidence = self._checked = None
        return result

    def failure(self, prefix):
        if self._query is None:
            return None
        return {**self._query, "provenance": self.provenance, "prepared_prompt": self._prompt,
                "accepted_prefix": [row for row in prefix if "token_evidence" in row],
                "full_sequence": self._evidence.full_sequence if self._evidence is not None else None}


if __name__ == "__main__":
    # Presence only; never import the model, hash large weights or launch the simulator here.
    files = inputs(read(AUDIT)["base"], bound_record(PILOT, ARCHIVES[PILOT]))
    missing = [p.name for p in files if not p.is_file()]
    print(json.dumps({"check": "presence_only", "required": len(files), "missing": missing}))
    raise SystemExit(1 if missing else 0)

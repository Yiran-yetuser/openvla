"""Synthetic, source-checked witnesses for the last-seven-ID ambiguity. No model calls."""

import argparse
import ast
import json
from hashlib import sha256
from pathlib import Path

from experiments.robot.libero.action_contract import ActionContract
from experiments.robot.libero.action_tokens import GenerationEvidence, verify_generation
from reproduction.motion_evidence import require
from reproduction.task6_token_controls import AUDIT, RESULTS, read

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "prismatic/extern/hf/modeling_prismatic.py"
SOURCE_SHA = "9ce241c5ca09a4bed73654d0ca509baaff0fc5887d0bdd62e360ca8254f7794a"
PIN = "badcb7bf0b4ca5376543a313a460b2ebea4a47dfc7de8c36b44fb1d71c28bf0a"
SNAPSHOT = RESULTS / "action_token_witnesses_v1.json"
PROMPT = (1, 101, 102, 103, 104, 105, 29871)
CASES = {
    "short_eos": (31872, 31872, 2),
    "below_action_range": (31872, 31743, 31872, 31872, 31872, 31872, 31744),
    "above_action_range": (31872, 32000, 31872, 31872, 31872, 31872, 31744),
}


def source_method():
    """Extract the exact tracked function, not whichever HF module happens to be installed."""
    raw = SOURCE.read_bytes()
    manifest = read(AUDIT)["base"]["files"]["modeling_prismatic.py"]
    require(sha256(raw).hexdigest() == SOURCE_SHA == manifest["sha256"] and len(raw) == manifest["bytes"],
            "decoder is not the recorded source")
    classes = [c for c in ast.parse(raw).body if isinstance(c, ast.ClassDef)
               and c.name == "OpenVLAForActionPrediction"]
    require(len(classes) == 1, "unexpected decoder class")
    methods = [fn for fn in classes[0].body if isinstance(fn, ast.FunctionDef) and fn.name == "predict_action"]
    require(len(methods) == 1, "unexpected decoder method")
    return methods[0]


def numeric_contract():
    action = read(AUDIT)["training_statistics"]["action"]
    contract = ActionContract.from_stats("libero_spatial", "libero_spatial_no_noops", action)
    require(contract.sha256 == PIN, "task-6 calibration changed")
    return contract


def synthetic_capture(suffix):
    return GenerationEvidence(PROMPT, PROMPT + tuple(suffix), 32000, 32000, 256, (2,))


def legacy_arithmetic(sequence, contract):
    """Scalar replay of the source's suffix slice, clipping and unnormalization only."""
    sliced = sequence[-7:]
    indices = tuple(max(0, min(254, 32000 - token - 1)) for token in sliced)
    normalized = [((i * (2 / 255) - 1) + ((i + 1) * (2 / 255) - 1)) / 2 for i in indices]
    policy = tuple(0.5 * (normalized[i] + 1) * (contract.high[i] - contract.low[i]) + contract.low[i]
                   if i < 6 else normalized[i] for i in range(7))
    return sliced, indices, policy


def replay():
    source_method()
    contract = numeric_contract()
    cases = {}
    for label, suffix in CASES.items():
        trace = synthetic_capture(suffix)
        sliced, indices, policy = legacy_arithmetic(trace.full_sequence, contract)
        twin = tuple(31745 if t < 31744 else 31999 if t >= 32000 else t for t in sliced)
        valid = synthetic_capture(twin)
        _, twin_indices, twin_policy = legacy_arithmetic(valid.full_sequence, contract)
        require(indices == twin_indices and policy == twin_policy, "no collision")
        numeric = contract.expected_simulator(policy)
        approved = verify_generation(contract, twin_policy, valid)
        require(approved.expected_simulator == numeric and approved.token_ids == twin, "valid twin rejected")
        try:
            verify_generation(contract, policy, trace)
        except ValueError as exc:
            reason = str(exc)
        else:
            raise ValueError("invalid continuation was accepted")
        cases[label] = {
            "generated_suffix": list(suffix), "legacy_slice": list(sliced), "valid_twin_suffix": list(twin),
            "decoded_bins": list(indices), "identical_policy": list(policy),
            "numeric_gate_accepts_both": True, "token_gate_rejection": reason,
        }
    return {
        "lock": "ab20b1b4e19ef1599793deef513990c7ce1c1aea",
        "scope": "Synthetic prompt-plus-continuation fixtures, not observed model generations.",
        "decoder_sha256": SOURCE_SHA, "numeric_pin": PIN, "prompt": list(PROMPT), "synthetic_eos": 2,
        "live_token_evidence": "absent; historical generations cannot be certified",
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = replay()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    require(result == json.loads(SNAPSHOT.read_bytes()), "token witness drift")
    print("Synthetic only. The historical live calls have no captured generated IDs.")
    for name, row in result["cases"].items():
        print(f"{name}: {row['generated_suffix']} -> {row['legacy_slice']}")
        print(f"  Same numeric action as {row['valid_twin_suffix']}; {row['token_gate_rejection']}")


if __name__ == "__main__":
    main()

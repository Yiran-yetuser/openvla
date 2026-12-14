"""Opt-in OpenVLA/LIBERO action interface checks. No ML runtime required to compute a pin."""

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

MASK = (True,) * 6 + (False,)
EPS = 1e-10


def require(ok, message):
    if not ok:
        raise ValueError("LIBERO action contract: " + message)


def numeric(values, name, size=7):
    require(isinstance(values, (list, tuple)) and len(values) == size
            and all(type(v) in (float, int) and math.isfinite(v) for v in values),
            f"{name} must have {size} finite numeric components")
    return tuple(map(float, values))


def select_key(norm_stats, suite):
    """Match the evaluator's exact-key preference; never guess a different suite."""
    require(isinstance(norm_stats, dict), "missing normalization statistics")
    key = suite if suite in norm_stats else suite + "_no_noops"
    require(key in norm_stats and isinstance(norm_stats[key], dict), f"no statistics for {suite}")
    return key


def validate_pin(pin):
    require(isinstance(pin, str) and re.fullmatch("[a-f0-9]{64}", pin), "expected a SHA-256 hex digest")


@dataclass(frozen=True)
class ActionContract:
    suite: str
    key: str
    low: tuple
    high: tuple

    @classmethod
    def from_stats(cls, suite, key, action):
        require(key in (suite, suite + "_no_noops") and isinstance(action, dict), "wrong action statistics")
        mask = action.get("mask")
        require(isinstance(mask, (tuple, list)) and all(type(v) is bool for v in mask) and tuple(mask) == MASK,
                "need an explicit Boolean mask: six scaled axes and unscaled gripper")
        low = numeric(action.get("q01"), "q01")
        high = numeric(action.get("q99"), "q99")
        require(all(a < b and math.isfinite(b - a) for a, b in zip(low[:6], high[:6])), "invalid motion span")
        require((low[6], high[6]) == (0, 1), "expected 0/1 gripper reference endpoints")
        return cls(suite, key, low, high)

    @property
    def sha256(self):
        semantic = {
            "schema": "openvla-libero-action-v1", "suite": self.suite, "unnorm_key": self.key,
            "axes": ["x", "y", "z", "rx", "ry", "rz", "gripper"],
            "motion": "LIBERO command units, not measured displacement",
            "q01": self.low, "q99": self.high, "mask": MASK,
            "grid": "256 uniform edges on [-1,1], 255 centres",
            "gripper": "policy 0 close, 1 open; simulator -sign(2*g-1)",
        }
        raw = json.dumps(semantic, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("ascii")).hexdigest()

    @classmethod
    def bind(cls, model, suite, key, pin):
        validate_pin(pin)
        require(select_key(model.norm_stats, suite) == key, "selected un-normalization key changed")
        contract = cls.from_stats(suite, key, model.norm_stats[key].get("action"))
        require(contract.sha256 == pin, "training statistics or interface digest mismatch")
        # PEFT can expose different stats on the wrapper and the bound decoder.
        decoder = getattr(model.predict_action, "__self__", None)
        require(decoder is not None and decoder.get_action_dim(key) == 7, "expected a seven-axis decoder")
        require(cls.from_stats(suite, key, decoder.get_action_stats(key)) == contract, "decoder stats mismatch")
        grid = decoder.bin_centers
        centres = numeric(grid.tolist() if hasattr(grid, "tolist") else grid, "decoder grid", 255)
        require(all(abs(v - ((2 * i + 1) / 255 - 1)) <= EPS for i, v in enumerate(centres)),
                "decoder grid mismatch")
        return contract

    def expected_simulator(self, policy):
        """Capture the expected result before the evaluator mutates the gripper in-place."""
        values = numeric(policy, "policy action")
        for i, x in enumerate(values):
            lo, hi = (self.low[i], self.high[i]) if MASK[i] else (-1., 1.)
            require(lo <= x <= hi, f"axis {i} outside decoder range")
            index = round((x - lo) / (hi - lo) * 255 - 0.5)
            centre = lo + ((index + 0.5) / 255) * (hi - lo)
            require(0 <= index <= 254 and abs(x - centre) <= EPS, f"axis {i} off decoder grid")
        grip = values[-1]
        require(-EPS <= grip <= 1 + EPS and grip != 0.5, "invalid gripper decision")
        return values[:6] + (-1. if grip > 0.5 else 1.,)

    @staticmethod
    def verify_simulator(expected, actual):
        require(numeric(actual, "simulator action") == expected, "motion changed or gripper sign is incorrect")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path, help="trusted training dataset_statistics.json, not a model directory")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--expect", help="also verify the supplied digest")
    args = parser.parse_args()
    try:
        stats = json.loads(args.statistics.read_bytes())
        key = select_key(stats, args.suite)
        contract = ActionContract.from_stats(args.suite, key, stats[key].get("action"))
        if args.expect is not None:
            validate_pin(args.expect)
            require(contract.sha256 == args.expect, "digest mismatch")
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(contract.sha256)


if __name__ == "__main__":
    main()

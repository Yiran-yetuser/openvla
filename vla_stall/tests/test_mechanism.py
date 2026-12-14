from copy import deepcopy

import numpy as np
import pytest

from vla_stall.decoder import FIRST_ID, AxisDecoder, action_grid, verify_pulse
from vla_stall.libero import PINS
from vla_stall.mechanism import first_difference
from vla_stall.rollout import run
from vla_stall.tests.test_rollout import World


def pair(weights):
    grid = action_grid(PINS["action"])

    def policy(rgb, method, pulse):
        decoder = AxisDecoder(PINS["action"], method)
        bins = np.argmin(np.abs(grid), axis=1)
        bins[-1] = 0
        if method in ("mass", "mask") and pulse:
            for axis in range(3):
                p = np.zeros(256, dtype=np.float32)
                for value, prob in weights if axis == 0 else [(0, 1)]:
                    p[np.abs(grid[axis] - value).argmin()] = prob
                bins[axis] = decoder.choose(axis, p, bins[axis])
        tokens = (bins + FIRST_ID).tolist()
        command = grid[np.arange(7), bins].tolist()
        command[-1] = -1.0
        if decoder.evidence:
            verify_pulse(PINS["action"], method, decoder.evidence, tokens)
        return dict(action=command, tokens=tokens, intervention=decoder.evidence)

    base, _ = run(World(), policy, "greedy")
    return tuple(run(World(), policy, method, base)[0] for method in ("mask", "mass"))


@pytest.mark.parametrize(
    "weights, reason",
    [
        ([(0.0, 0.99), (0.1, 0.01)], "weak_support"),
        ([(0.0, 0.7), (0.1, 0.17), (-0.1, 0.13)], "ambiguous_sign"),
        ([(0.0, 0.38), (0.1, 0.15), (0.2, 0.15), (0.3, 0.15), (-0.08, 0.17)], "opposite_sign"),
        ([(0.0, 0.45), (0.1, 0.25), (0.2, 0.2), (0.3, 0.1)], "different_size"),
        ([(0.0, 0.7), (0.2, 0.3)], "same_actions"),
    ],
)
def test_first_decision_difference(weights, reason):
    mask, mass = pair(weights)
    assert first_difference(mask, mass) == (-1 if reason == "same_actions" else 20, reason)


def test_no_interpretation_of_unmatched_distributions():
    mask, mass = pair([(0.0, 0.99), (0.1, 0.01)])
    changed = deepcopy(mask)
    changed["trace"][20]["intervention"][0]["prob"][150] += 1e-6
    assert first_difference(changed, mass) == (20, "unmatched")
    changed["trace"][20]["rgb"] = "other camera"
    with pytest.raises(ValueError, match="observations"):
        first_difference(changed, mass)
    assert first_difference({"shared": True}, {"shared": True}) == (-1, "no_alarm")

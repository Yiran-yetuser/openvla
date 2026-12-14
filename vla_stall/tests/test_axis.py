from copy import deepcopy

import numpy as np
import pytest

from vla_stall import axis
from vla_stall.decoder import FIRST_ID
from vla_stall.libero import Policy
from vla_stall.once import VARIANTS, changed, signed_pair
from vla_stall.rollout import run
from vla_stall.tests.test_once import GRID, scripted
from vla_stall.tests.test_rollout import World


def fixture(size=0.1):
    base, _ = run(World(), scripted(None, size), "greedy")
    earlier = {v: run(World(), scripted(v, size), "mass", base)[0] for v in VARIANTS}
    proposal = changed(earlier["single"]["trace"][20]["intervention"])
    row = dict(task=1, state=3, step=20, pair=signed_pair(GRID, proposal))
    return base, earlier, row


def test_observe_keeps_original_logits_then_replaces_one_component_only():
    calls = []

    def processor(ids, scores):
        calls.append(ids)
        return np.array([0, 1])

    scores = np.array([1, 0])
    assert axis.Observe(processor)(3, scores) is scores and calls == [3]
    base, earlier, row = fixture()
    before = base["trace"][20]
    assert axis.substitute(before, GRID, "single") is before
    for v in VARIANTS:
        prior = earlier[v]["trace"][20]
        sample = dict(before, intervention=prior["intervention"])
        fixed = axis.substitute(sample, GRID, v)
        assert axis.differences(fixed["action"], before["action"]) == [row["pair"]["axis"]]
        assert axis.differences(fixed["tokens"], before["tokens"]) == [row["pair"]["axis"]]
        assert fixed["action"] == prior["action"]
        assert fixed["tokens"] == prior["tokens"]
        with pytest.raises(ValueError, match="already modified"):
            axis.substitute(fixed, GRID, v)


def test_policy_owns_its_observations_and_only_calls_generation_once(monkeypatch):
    base, earlier, row = fixture()
    policy = object.__new__(axis.IsolatedPolicy)
    policy.grid = GRID
    calls = []

    def predict(self, rgb, method, pulse):
        calls.append((method, pulse))
        step = deepcopy(base["trace"][20])
        if method == "mass":
            step["intervention"] = earlier["single"]["trace"][20]["intervention"]
        return step

    monkeypatch.setattr(Policy, "__call__", predict)
    policy.begin("test", "reverse")
    assert not policy(None, "mass", 0)["intervention"]
    assert policy(None, "mass", 1)["tokens"][0] == row["pair"]["reverse"]
    assert not policy(None, "mass", 1)["intervention"]
    assert calls == [("greedy", 0), ("mass", 1), ("greedy", 0)]
    policy.begin("reset", "single")
    assert not policy.consumed
    with pytest.raises(ValueError, match="invalid sign"):
        policy.begin("none", "invalid")


def test_hold_other_six_coordinates_and_verify_identical_suffix():
    base, earlier, row = fixture()
    for v in VARIANTS:
        signed = earlier[v]
        fixed = deepcopy(signed)
        axis.inspect(base, signed, fixed, v, row)
        other = fixed["trace"][20]
        other["tokens"][2] = FIRST_ID + 7
        other["action"][2] = GRID[2, 7]
        with pytest.raises(ValueError, match="non-target"):
            axis.inspect(base, signed, fixed, v, row)
        axis.inspect(base, fixed, signed, v, row)
    bad = deepcopy(earlier["reverse"])
    bad["trace"][21]["rgb"] = "0" * 64
    with pytest.raises(ValueError, match="trajectories"):
        axis.inspect(base, earlier["reverse"], bad, "reverse", row)
    bad = deepcopy(earlier["reverse"])
    bad["trace"][21]["intervention"] = bad["trace"][20]["intervention"]
    with pytest.raises(ValueError, match="additional"):
        axis.inspect(base, earlier["reverse"], bad, "reverse", row)


def test_motion_is_signed_at_next_observation_and_terminal_pairs_are_missing():
    _, earlier, row = fixture()
    result = axis.movement(row, earlier)
    assert result["single_mm"] is None and result["reverse_mm"] == 0
    assert not result["other_tokens"] and not result["other_action"]
    earlier["single"]["trace"].append(deepcopy(earlier["single"]["trace"][20]))
    earlier["single"]["trace"][21]["eef"][0] = 0.0015
    earlier["reverse"]["trace"][21]["eef"][0] = -0.0005
    result = axis.movement(row, earlier)
    assert result["single_mm"] == 1.5 and result["reverse_mm"] == -0.5
    row["pair"]["single_value"] *= -1
    assert axis.movement(row, earlier)["single_mm"] == -1.5


def test_post_hoc_counts_keep_shared_unedited_starts_and_harmed_successes():
    pair = dict(other_tokens=[3], other_action=[3], single_mm=1.0, reverse_mm=-1.0)
    same = dict(pair, other_tokens=[], other_action=[], single_mm=None)
    row = dict(
        pair=True,
        greedy=1,
        single=1,
        reverse=0,
        fixed_single=0,
        fixed_reverse=0,
        fixed_single_calls=3,
        fixed_reverse_calls=5,
        autoregressive=pair,
        isolated=same,
    )
    noop = dict(row, pair=None, single=1, reverse=1, fixed_single=1, fixed_reverse=1)
    report = axis.summarize([row, noop], [row, noop, dict(greedy=1), dict(greedy=0)])
    assert report["starts"] == 4 and report["edited"] == 1
    assert report["groups"]["autoregressive"]["median_difference_mm"] == 2.0
    assert report["groups"]["isolated"]["median_difference_mm"] is None
    assert report["groups"]["isolated"]["outcomes"]["neither"] == 1
    assert report["totals"]["fixed_single"] == dict(success=2, rescued=0, harmed=1)
    assert report["executed_calls"] == 16

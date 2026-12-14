import numpy as np
import pytest

from vla_stall.rollout import run, shared, validate


class World:
    def __init__(self, goal=23, drift=None):
        self.t = 0
        self.goal = goal
        self.drift = drift

    def observe(self):
        return np.full((224, 224, 3), int(self.t == self.drift), np.uint8), [0.0, 0.0, 0.0]

    def step(self, action):
        self.t += 1
        return self.t == self.goal or action[0] > 0.05


def policy(rgb, method, pulse):
    return {
        "action": [0.1 if pulse and method == "mass" else 0.0] + [0.0] * 5 + [-1],
        "tokens": [31800] * 7,
        "intervention": [],
    }


def test_alarm_forks_before_decision_and_counts_calls():
    base, _ = run(World(), policy, "greedy")
    alt, frames = run(World(), policy, "mass", base)
    assert base["first"] == 20 and base["calls"] == base["steps"] == 23
    assert alt["success"] and alt["steps"] == len(frames) == 21
    assert alt["replayed"] == 20 and alt["calls"] == 1
    assert alt["trace"][20]["action"][0] > 0
    assert alt["trace"][:20] == base["trace"][:20]
    with pytest.raises(ValueError, match="prefix"):
        run(World(drift=20), policy, "mass", base)
    with pytest.raises(ValueError, match="terminal"):
        run(World(goal=17), policy, "crop", base)
    with pytest.raises(ValueError):
        shared("crop", base)


def test_untriggered_is_identity_and_invalid_records_rejected():
    base, _ = run(World(goal=20), policy, "greedy")
    assert base["first"] is None
    alt = shared("crop", base)
    assert alt["success"] and alt["calls"] == 0 and alt["steps"] == 20 and alt["shared"]
    assert validate(alt, base) is None
    with pytest.raises(ValueError):
        validate(dict(alt, success=False), base)
    with pytest.raises(ValueError):
        validate(dict(base, steps=21))


def test_horizon_and_new_episode_restore_monitor():
    base, _ = run(World(goal=500), policy, "greedy")
    assert not base["success"] and base["steps"] == 220 and base["first"] == 20
    assert sum(r["pulse"] > 0 for r in base["trace"]) == 15
    alt, _ = run(World(goal=500), policy, "mask", base)
    validate(alt, base)
    assert alt["first"] == 20 and alt["steps"] == 220
    with pytest.raises(ValueError):
        validate(dict(alt, replayed=0), base)


def test_exception_is_never_scored():
    def broken(*args):
        raise RuntimeError("no model")

    with pytest.raises(RuntimeError, match="no model"):
        run(World(), broken, "greedy")


def test_alarm_is_bound_to_raw_pre_action_rgb_not_a_compressed_video():
    import copy

    from vla_stall.rollout import encode_window, verify_window

    base, frames = run(World(goal=24, drift=17), policy, "greedy")
    verify_window(base)
    wrong = copy.deepcopy(base)
    wrong["trace"][20]["score"] = 0.001
    with pytest.raises(ValueError, match="lossless"):
        verify_window(wrong)
    frames[0][10, 11, 2] = 202
    changed = dict(base, alarm_rgb=encode_window(frames, 20))
    with pytest.raises(ValueError, match="camera"):
        verify_window(changed)
    with pytest.raises(ValueError):
        encode_window(frames, 19)
    with pytest.raises(ValueError):
        verify_window(dict(base, first=None))

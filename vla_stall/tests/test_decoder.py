import numpy as np
import pytest

from vla_stall.decoder import AxisDecoder, action_grid, decision


def stats():
    return {
        "q01": [-0.75, -0.66, -0.9375, -0.11, -0.21, -0.19, 0],
        "q99": [0.9375, 0.88, 0.93, 0.1, 0.17, 0.15, 1],
        "mask": [True] * 6 + [False],
    }


def test_matches_openvla_token_order_intervals_and_duplicate_endpoint():
    bins = action_grid(stats())
    assert bins.shape == (7, 256)
    assert np.all(np.diff(bins, axis=1) <= 0)
    np.testing.assert_array_equal(bins[:, 0], bins[:, 1])
    assert bins[0, -1] == pytest.approx(-0.75 + (0.9375 + 0.75) / 510)
    assert bins[-1, 0] == pytest.approx(1 - 1 / 255)
    assert bins[0, 128] != pytest.approx(0)


def test_many_weak_alternatives_beat_a_single_larger_opposing_bin():
    x = np.array([0.3, 0.2, 0.1, 0.001, -0.08, -0.5])
    prob = np.array([0.15, 0.15, 0.15, 0.38, 0.17, 0])
    assert decision(x, prob, 3, "mass") == 1
    assert decision(x, prob, 3, "mask") == 4


def test_abstain_on_unsupported_conflicted_or_moving():
    x = np.array([0.3, 0.2, 0.1, 0.001, -0.08, -0.5])
    assert decision(x, np.array([0, 0.01, 0, 0.99, 0, 0]), 3, "mass") == 3
    assert decision(x, np.array([0, 0.24, 0, 0.52, 0.24, 0]), 3, "mass") == 3
    assert decision(x, np.array([0.8, 0, 0, 0.2, 0, 0]), 0, "mass") == 0
    assert decision(-x, np.array([0.1, 0.2, 0.1, 0.6, 0, 0]), 3, "mass") == 1


def test_at_most_one_override_per_action_and_no_rotation_or_gripper():
    decoder = AxisDecoder(stats(), "mass")
    for i in range(7):
        x = decoder.grid[i]
        greedy = np.argmin(abs(x))
        p = np.zeros_like(x)
        p[greedy] = 0.8
        p[np.argmin(abs(x - 0.15))] = 0.2
        new = decoder.choose(i, p, greedy)
        assert (new != greedy) == (i == 0)
    with pytest.raises(ValueError):
        decoder.choose(7, p, greedy)


def test_moving_prefix_preserves_later_axes():
    decoder = AxisDecoder(stats(), "mass")
    p = np.zeros(256)
    p[1] = 1
    assert decoder.choose(0, p, 1) == 1
    center = np.argmin(abs(decoder.grid[1]))
    p[center] = 0.8
    p[1] = 0.2
    assert decoder.choose(1, p, center) == center


def test_replay_logged_probabilities_and_reject_false_choice():
    from vla_stall.decoder import FIRST_ID, verify_pulse

    decoder = AxisDecoder(stats(), "mass")
    x = decoder.grid[0]
    idx = np.argmin(abs(x))
    p = np.zeros(256, np.float32)
    p[idx] = 0.7
    p[np.argmin(abs(x + 0.20))] = 0.20
    choice = decoder.choose(0, p, idx)
    tokens = [FIRST_ID + int(choice)] * 7
    verify_pulse(stats(), "mass", decoder.evidence, tokens)
    with pytest.raises(ValueError):
        verify_pulse(stats(), "mass", [], tokens)
    with pytest.raises(ValueError):
        verify_pulse(stats(), "mass", decoder.evidence, [FIRST_ID + int(idx)] * 7)
    decoder.evidence[0]["positive"] = 0.8
    with pytest.raises(ValueError):
        verify_pulse(stats(), "mass", decoder.evidence, tokens)

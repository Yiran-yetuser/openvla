from pathlib import Path

import numpy as np
import pytest

from vla_stall.archive import SOURCES, episodes, features, segment
from vla_stall.monitor import Monitor


def test_actual_ledger_if_present():
    if not Path("experiments/logs").is_dir():
        pytest.skip("optional private logs unavailable")
    trials = episodes(Path("."))
    assert len(trials) == 1100
    assert len({r.path for r in trials}) == 1100
    assert sum(r.success for r in trials) == 446
    assert "23_52_18" in next(r for r in trials if r.id == ("local", 9, 25)).path.name


def test_no_overlapping_replacement():
    assert segment("prior", 350) == ("local", 6, 49)
    assert segment("prior", 351) is None
    assert segment("completion_prefix", 1) == ("local", 7, 0)
    assert segment("completion_prefix", 125) == ("local", 9, 24)
    assert segment("continuation", 1) == ("local", 9, 25)
    assert segment("pilot", 21) == ("pilot", 2, 0)
    with pytest.raises(ValueError):
        segment("prior", 383)
    with pytest.raises(ValueError):
        segment("official", 0)
    assert len(SOURCES) == 5


def test_online_replay_identical_prefixes():
    frames = np.random.default_rng(7).integers(0, 256, (48, 224, 224, 3), dtype=np.uint8)
    arr = features(iter(frames))
    np.testing.assert_array_equal(arr[:29], features(iter(frames[:29])))
    m = Monitor()
    np.testing.assert_allclose(arr[20:, 0], [s for f in frames if (s := m.update(f)) is not None])
    assert arr[0, 0] == arr[0, 1] == arr[0, 2] == -1
    assert arr[1, 0] == arr[1, 1] == -1 and arr[1, 2] > 0


def test_paired_decoders_agree_on_alerts_but_not_always_on_time():
    from vla_stall.portability import verify

    counts = verify()
    assert counts["episodes"] == 1100
    assert counts["alerted_both"] == 561
    assert counts["alert_disagreements"] == 0
    assert counts["timing_disagreements"] == 7


def test_matching_pixels_are_required_for_window_replay():
    import numpy as np
    import pytest

    from vla_stall.portability import check_pixels

    zeros = np.zeros((21, 224, 224, 3), dtype=np.uint8)
    target = np.asarray([-1] * 20 + [0.0])
    check_pixels(zeros, target, 0, 21, 20)
    zeros[-1] = 127
    with pytest.raises(ValueError, match="span scores"):
        check_pixels(zeros, target, 0, 21, 20)

"""Only the camera prefix is available when / before a policy decision."""

import numpy as np
import pytest

from vla_stall.monitor import Monitor, PulseGate


def scene(level=0):
    frame = np.full((224, 224, 3), 55, dtype=np.uint8)
    frame[32:96, 64:128] += level
    return frame


def test_waits_for_complete_window_and_owns_observations():
    m = Monitor()
    image = scene()
    for _ in range(20):
        assert m.update(image) is None
    image[:] = 200
    assert m.update(scene()) == 0
    assert m.update(image) == 64


def test_return_motion_and_pixel_noise():
    m = Monitor()
    scores = [m.update(scene(80 if t == 7 else 0)) for t in range(29)]
    assert scores[20] == pytest.approx(64 * 16 * 16 / (56 * 56))
    assert scores[27] > 0 and scores[28] == 0
    assert Monitor().update(scene()) is None
    for t in range(21):
        value = m.update(scene(5 * (t % 2)))
    assert value == 0


@pytest.mark.parametrize("bad", [scene().astype("float32"), scene()[:, :, 0], scene()[:20]])
def test_reject_input_mismatch(bad):
    with pytest.raises(ValueError):
        Monitor().update(bad)


def test_bounded_intervention_and_early_release():
    gate = PulseGate(threshold=0.3, width=3, cooldown=4, limit=2)
    scores = [None, 0.3, 0.2, 0.2, 0.2, 0, 0, 0, 0, 0, 1, 0] + [0] * 30
    assert [i for i, x in enumerate(scores) if gate.advance(x)] == [2, 3, 4, 9]
    assert gate.count == 2
    with pytest.raises(ValueError):
        gate.advance(float("nan"))

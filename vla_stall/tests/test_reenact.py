from hashlib import sha256

import numpy as np
import pytest

from vla_stall.reenact import compare
from vla_stall.tests.test_rollout import World


def test_reenact_counts_available_pixels_and_requires_same_dynamics():
    frames = [dict(step=i, eef_pos=[0, 0, 0], simulator_action=[0] * 7) for i in range(22)]
    frames[0]["image_sha256"] = sha256(np.zeros((224, 224, 3), np.uint8).tobytes()).hexdigest()
    old = {"actions": frames, "success": True}
    result = compare(World(goal=22), old)
    assert result["matching_images"] == result["image_hashes"] == 1
    assert result["alarm"] == 20 and result["max_eef_difference_m"] == 0
    with pytest.raises(ValueError):
        compare(World(goal=19), old)
    frames[3]["step"] = 4
    with pytest.raises(ValueError):
        compare(World(goal=22), old)

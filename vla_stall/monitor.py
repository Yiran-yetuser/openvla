"""Fixed-camera stagnation detector and bounded intervention schedule.

The only observation is the RGB image BEFORE any intervention or model crop.
Step t is the zero-based index of the next policy call, not wall-clock time.
"""

from collections import deque
from dataclasses import dataclass, field
from math import isfinite

import cv2
import numpy as np


def thumbnail(rgb: np.ndarray) -> np.ndarray:
    """Return a newly owned 56x56 8-bit luminance thumbnail."""
    if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected uint8 RGB camera frame of shape (224, 224, 3)")
    return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (56, 56), interpolation=cv2.INTER_AREA)


class Monitor:
    """Measure swept visual change, retaining motion even if it later reverses."""

    def __init__(self, window: int = 20):
        if window < 1:
            raise ValueError("window must span at least one decision")
        self.history = deque(maxlen=window + 1)

    def update(self, rgb: np.ndarray) -> float | None:
        return self.observe(thumbnail(rgb))

    def observe(self, gray: np.ndarray) -> float | None:
        """Consume an owned thumbnail. A warm-up has no score."""
        self.history.append(gray)
        if len(self.history) < self.history.maxlen:
            return None
        # Pixel range, not accumulated path length. Ignore small codec/sensor changes
        # and cap isolated high-contrast outliers. Convert BEFORE subtracting 5.
        span = np.ptp(np.asarray(self.history), axis=0).astype(np.int16)
        return float(np.clip(span - 5, 0, 64).mean())


@dataclass
class PulseGate:
    """Permit short attempts until visual change resumes, with a refractory interval."""

    threshold: float = 0.3
    width: int = 5
    cooldown: int = 20
    limit: int = 3
    count: int = field(default=0, init=False)
    _remaining: int = field(default=0, init=False)
    _wait: int = field(default=0, init=False)

    def __post_init__(self):
        if not 0 < self.threshold <= 64 or self.width < 1 or self.cooldown < 0 or self.limit < 1:
            raise ValueError("invalid pulse schedule")

    def advance(self, score: float | None) -> bool:
        if score is None:
            return False
        if not isfinite(score) or not 0 <= score <= 64:
            raise ValueError("invalid visual change score")
        if self._wait:
            self._wait -= 1
            return False
        if score >= self.threshold:
            if self._remaining:
                self._remaining = 0
                self._wait = self.cooldown
            return False
        if not self._remaining:
            if self.count >= self.limit:
                return False
            self.count += 1
            self._remaining = self.width
        self._remaining -= 1
        if not self._remaining:
            self._wait = self.cooldown
        return True

"""Keyframe selection: one sharp frame per keyframe interval, blurry candidates rejected.

Deja View needs views with parallax, so frames are taken at a fixed time interval (settings
keyframe_interval_s), and a candidate whose Laplacian variance is below min_sharpness is
rejected with a reason row. This module does NOT read video or run models.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class KeyframeDecision:
    """Whether a candidate frame became a keyframe, why not, and its sharpness score."""

    accepted: bool
    reason: str
    sharpness: float


def sharpness(image_bgr: NDArray[np.uint8], long_side: int) -> float:
    """Return the Laplacian variance of the frame resized to long_side (higher = sharper)."""
    height, width = image_bgr.shape[:2]
    scale = long_side / max(height, width)
    small = cv2.resize(image_bgr, (max(1, round(width * scale)), max(1, round(height * scale))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class KeyframeSampler:
    """Decides keyframes from timestamps and sharpness; holds only the last keyframe time."""

    def __init__(self, interval_s: float, min_sharpness: float, long_side: int) -> None:
        """Create a sampler with the interval, blur floor and the resolution sharpness is measured at."""
        self.interval_s = interval_s
        self.min_sharpness = min_sharpness
        self.long_side = long_side
        self._last_t: float | None = None

    def next_time(self) -> float:
        """Return the earliest timestamp the next keyframe may have."""
        return 0.0 if self._last_t is None else self._last_t + self.interval_s

    def decide(self, t_s: float, image_bgr: NDArray[np.uint8]) -> KeyframeDecision:
        """Return the decision for a candidate frame and remember it when accepted."""
        score = sharpness(image_bgr, self.long_side)
        if t_s < self.next_time():
            return KeyframeDecision(False, "too_soon", score)
        if score < self.min_sharpness:
            return KeyframeDecision(False, "blurry", score)
        self._last_t = t_s
        return KeyframeDecision(True, "", score)

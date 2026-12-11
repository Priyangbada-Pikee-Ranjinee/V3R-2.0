"""Frozen records passed between the worker stages: keyframes, window plans and window outcomes.

This module does NOT compute anything; it only defines the data crossing module boundaries
(rule R5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from core.targets import Target
from worker.detector import Detection


@dataclass(frozen=True)
class RescueDetection:
    """A detection whose label maps to a rescue category, with its saved crop."""

    detection: Detection
    category: str
    snapshot: str


@dataclass(frozen=True)
class KeyframeRecord:
    """A kept keyframe: where its JPEG is, its size, time and rescue detections."""

    frame_index: int
    t_s: float
    path: str
    width: int
    height: int
    detections: tuple[RescueDetection, ...]


@dataclass(frozen=True)
class WindowPlan:
    """One Deja View call: frames[:new_from] are shared with the reference window."""

    window_id: int
    frames: tuple[KeyframeRecord, ...]
    new_from: int


@dataclass(frozen=True)
class PlacedDetection:
    """A detection on a new frame and the target it joined, or None when it could not be placed."""

    keyframe: KeyframeRecord
    rescue: RescueDetection
    target: Target | None
    position: tuple[float, float, float] | None
    extent: float


@dataclass(frozen=True, eq=False)
class WindowOutcome:
    """The result of integrating one window into the global map."""

    accepted: bool
    reason: str
    rmse_ratio: float
    points: NDArray[np.float32]
    colors: NDArray[np.uint8]
    cameras: NDArray[np.float32]
    placed: tuple[PlacedDetection, ...]

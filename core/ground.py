"""Ground-plane fit and the levelled, optionally metre-scaled output frame.

Deja View output has no gravity direction and no metric scale. Over a disaster area the
ground is the majority of pixels, so a trimmed plane fit finds "down"; the pilot's
above-ground altitude, when given, fixes metres. This module does NOT read files or use
randomness; the fit is deterministic (rule R14).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from core.align import Sim3

FloatArray = NDArray[np.float64]


class GroundFitError(ValueError):
    """Raised when there are too few points or cameras to define a ground plane."""


@dataclass(frozen=True, eq=False)
class Plane:
    """A plane through point with unit normal."""

    normal: FloatArray
    point: FloatArray


@dataclass(frozen=True, eq=False)
class LevelFrame:
    """The transform into the output frame, its unit label and the flight height in it."""

    transform: Sim3
    units: str
    flight_height: float


def fit_plane_trimmed(points: FloatArray, keep_fraction: float, iterations: int = 5) -> Plane:
    """Return the plane fitted to the keep_fraction of points closest to it, refined repeatedly."""
    if len(points) < 3:
        raise GroundFitError(f"need at least 3 points, got {len(points)}")
    keep = np.ones(len(points), dtype=bool)
    plane = _pca_plane(points)
    for _ in range(iterations):
        distance = np.abs((points - plane.point) @ plane.normal)
        keep = distance <= np.quantile(distance, keep_fraction)
        if keep.sum() < 3:
            raise GroundFitError("too few points survive plane trimming")
        plane = _pca_plane(points[keep])
    return plane


def level_frame(plane: Plane, camera_centres: FloatArray, camera_right: FloatArray, altitude_m: float) -> LevelFrame:
    """Return the Z-up output frame: origin under the first camera, X along its image right.

    The plane normal is flipped to point towards the cameras. With altitude_m > 0 the scale
    makes the median camera height equal altitude_m (units "m"); otherwise units stay relative.
    """
    if len(camera_centres) == 0:
        raise GroundFitError("need at least one camera centre")
    normal = plane.normal.copy()
    heights = (camera_centres - plane.point) @ normal
    if np.median(heights) < 0.0:
        normal, heights = -normal, -heights
    x_axis = camera_right - (camera_right @ normal) * normal
    if np.linalg.norm(x_axis) < 1e-9:
        raise GroundFitError("camera right axis is parallel to the ground normal")
    x_axis = x_axis / np.linalg.norm(x_axis)
    rotation = np.stack((x_axis, np.cross(normal, x_axis), normal))
    origin = camera_centres[0] - heights[0] * normal
    height = float(np.median(heights))
    if height <= 0.0:
        raise GroundFitError("cameras are not above the fitted ground plane")
    scale = altitude_m / height if altitude_m > 0.0 else 1.0
    units = "m" if altitude_m > 0.0 else "relative"
    transform = Sim3(scale, rotation, -scale * rotation @ origin)
    return LevelFrame(transform, units, height * scale)


def _pca_plane(points: FloatArray) -> Plane:
    """Return the least-squares plane through points (normal = smallest principal axis)."""
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    return Plane(vt[2] / np.linalg.norm(vt[2]), centre)

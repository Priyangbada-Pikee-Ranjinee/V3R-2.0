"""Similarity transforms (scale + rotation + translation) and robust point-set alignment.

Deja View reconstructs each window in its own arbitrary frame and scale. Windows share frames,
so the same pixels give two 3D estimates; this module fits the Sim(3) that maps one onto the
other. It does NOT pick correspondences, read files or use randomness (rule R14).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class AlignmentError(ValueError):
    """Raised when a point set is too small or degenerate to fit a similarity transform."""


@dataclass(frozen=True, eq=False)
class Sim3:
    """A similarity transform p' = scale * rotation @ p + translation."""

    scale: float
    rotation: FloatArray
    translation: FloatArray

    @staticmethod
    def identity() -> Sim3:
        """Return the identity transform."""
        return Sim3(1.0, np.eye(3), np.zeros(3))

    def apply(self, points: NDArray[np.floating]) -> FloatArray:
        """Return points of shape (..., 3) mapped through this transform."""
        flat = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        moved = self.scale * flat @ self.rotation.T + self.translation
        return moved.reshape(np.shape(points))

    def compose(self, inner: Sim3) -> Sim3:
        """Return the transform that applies inner first, then self."""
        rotation = self.rotation @ inner.rotation
        translation = self.scale * self.rotation @ inner.translation + self.translation
        return Sim3(self.scale * inner.scale, rotation, translation)


@dataclass(frozen=True, eq=False)
class AlignResult:
    """A fitted transform, its root-mean-square residual and how many points it kept."""

    sim: Sim3
    rmse: float
    used: int


def umeyama(src: FloatArray, dst: FloatArray, weights: FloatArray) -> Sim3:
    """Return the weighted least-squares Sim(3) mapping src (N,3) onto dst (N,3)."""
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise AlignmentError(f"need matching (N>=3, 3) arrays, got {src.shape} and {dst.shape}")
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
    if w.sum() <= 0.0:
        raise AlignmentError("all alignment weights are zero")
    w = w / w.sum()
    mu_src, mu_dst = w @ src, w @ dst
    centred_src, centred_dst = src - mu_src, dst - mu_dst
    covariance = (w[:, None] * centred_dst).T @ centred_src
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        sign[2, 2] = -1.0
    rotation = u @ sign @ vt
    variance = float(w @ np.sum(centred_src**2, axis=1))
    if variance <= 0.0:
        raise AlignmentError("source points are all identical")
    scale = float(np.trace(np.diag(singular) @ sign) / variance)
    return Sim3(scale, rotation, mu_dst - scale * rotation @ mu_src)


def robust_sim3(
    src: FloatArray, dst: FloatArray, weights: FloatArray, trim_fraction: float, iterations: int = 3
) -> AlignResult:
    """Return a Sim(3) fit that re-fits after dropping the worst trim_fraction of residuals."""
    keep = np.ones(len(src), dtype=bool)
    sim = umeyama(src, dst, weights)
    for _ in range(iterations):
        residual = np.linalg.norm(sim.apply(src) - dst, axis=1)
        limit = np.quantile(residual, 1.0 - trim_fraction) if trim_fraction > 0.0 else np.inf
        keep = residual <= limit
        if keep.sum() < 3:
            raise AlignmentError("too few points survive trimming")
        sim = umeyama(src[keep], dst[keep], weights[keep])
    residual = np.linalg.norm(sim.apply(src[keep]) - dst[keep], axis=1)
    return AlignResult(sim, float(np.sqrt(np.mean(residual**2))), int(keep.sum()))

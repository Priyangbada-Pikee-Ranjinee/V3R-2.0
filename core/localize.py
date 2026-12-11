"""Place a 2D detection box in 3D using the per-pixel world points of a reconstructed frame.

Deja View resizes and centre-crops every frame before inference, Solv3R resizes each side to a
patch multiple without cropping ("stretch"); ModelGrid repeats the exact mapping so a box drawn
on the full-resolution frame lands on the right model pixels. This
module does NOT detect objects, transform frames or read files (rule R14).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ModelGrid:
    """How a source frame of src_w x src_h maps onto the model's out_w x out_h pixel grid."""

    src_w: int
    src_h: int
    resized_w: int
    resized_h: int
    out_w: int
    out_h: int
    left: int
    top: int


@dataclass(frozen=True, eq=False)
class Location:
    """A box placed in 3D: centre point and its largest side length, in the points' frame."""

    position: FloatArray
    extent: float


def model_grid(src_w: int, src_h: int, image_size: int, patch_size: int, stretch: bool = False) -> ModelGrid:
    """Return the model grid: Deja View's resize-then-crop, or Solv3R's per-side rounding (stretch)."""
    scale = image_size / max(src_w, src_h)
    if stretch:
        out_w = max(patch_size, round(src_w * scale / patch_size) * patch_size)
        out_h = max(patch_size, round(src_h * scale / patch_size) * patch_size)
        return ModelGrid(src_w, src_h, out_w, out_h, out_w, out_h, 0, 0)
    resized_w, resized_h = int(round(src_w * scale)), int(round(src_h * scale))
    out_w = max(patch_size, (resized_w // patch_size) * patch_size)
    out_h = max(patch_size, (resized_h // patch_size) * patch_size)
    left, top = (resized_w - out_w) // 2, (resized_h - out_h) // 2
    return ModelGrid(src_w, src_h, resized_w, resized_h, out_w, out_h, left, top)


def box_to_grid(box_xyxy: tuple[float, float, float, float], grid: ModelGrid) -> tuple[float, float, float, float]:
    """Return the box in model-grid pixel coordinates, clipped to the grid."""
    sx, sy = grid.resized_w / grid.src_w, grid.resized_h / grid.src_h
    x0, y0, x1, y1 = box_xyxy
    gx0 = float(np.clip(x0 * sx - grid.left, 0.0, grid.out_w))
    gx1 = float(np.clip(x1 * sx - grid.left, 0.0, grid.out_w))
    gy0 = float(np.clip(y0 * sy - grid.top, 0.0, grid.out_h))
    gy1 = float(np.clip(y1 * sy - grid.top, 0.0, grid.out_h))
    return gx0, gy0, gx1, gy1


def locate_box(
    points: FloatArray, conf: FloatArray, box: tuple[float, float, float, float], inner_fraction: float
) -> Location | None:
    """Return the 3D location of a grid-space box, or None when no confident point lies inside."""
    x0, y0, x1, y1 = box
    if x1 - x0 <= 0.0 or y1 - y0 <= 0.0:
        return None
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half_w, half_h = (x1 - x0) * inner_fraction / 2.0, (y1 - y0) * inner_fraction / 2.0
    centre = _robust_point(points, conf, (cx - half_w, cy - half_h, cx + half_w, cy + half_h))
    if centre is None:
        return None
    edges = [_robust_point(points, conf, _patch(px, py)) for px, py in _edge_pixels(box)]
    if any(edge is None for edge in edges):
        return Location(centre, 0.0)
    left, right, top, bottom = (e for e in edges if e is not None)
    extent = max(float(np.linalg.norm(right - left)), float(np.linalg.norm(bottom - top)))
    return Location(centre, extent)


def _edge_pixels(box: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    """Return the left, right, top and bottom mid-edge pixels of a box (inset by one pixel)."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return [(x0 + 1.0, cy), (x1 - 1.0, cy), (cx, y0 + 1.0), (cx, y1 - 1.0)]


def _patch(px: float, py: float) -> tuple[float, float, float, float]:
    """Return a 3x3-pixel box centred on (px, py)."""
    return px - 1.5, py - 1.5, px + 1.5, py + 1.5


def _robust_point(points: FloatArray, conf: FloatArray, box: tuple[float, float, float, float]) -> FloatArray | None:
    """Return the per-axis median of the more-confident half of points inside a box, or None."""
    height, width = conf.shape
    c0, r0 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    c1, r1 = min(width, max(c0 + 1, int(np.ceil(box[2])))), min(height, max(r0 + 1, int(np.ceil(box[3]))))
    region_pts = points[r0:r1, c0:c1].reshape(-1, 3)
    region_conf = conf[r0:r1, c0:c1].reshape(-1)
    valid = np.isfinite(region_pts).all(axis=1) & np.isfinite(region_conf) & (region_conf > 0.0)
    if not valid.any():
        return None
    region_pts, region_conf = region_pts[valid], region_conf[valid]
    strong = region_conf >= np.median(region_conf)
    return np.median(region_pts[strong], axis=0).astype(np.float64)

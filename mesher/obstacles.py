"""Obstacles from the mesh: a top-down height grid, the bare ground under it, and what stands up.

Every mesh vertex (level frame: z up, ground near 0) raises its grid cell to its height. The
ground is the morphological opening of that grid (removes anything narrower than ~a house), so
roofs, walls, trees and rubble piles stand out as height above ground. Cells higher than a
threshold (5 % of the flight height, at least 1.5 m when the map is in metres) are obstacles;
the rest is free ground a rescue team can walk. Writes mesh/heightmap.npz for the app's map and
the Blender route planner.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_MAX_CELLS_PER_SIDE = 400
_GROUND_WINDOW_FRACTION = 0.4  # opening window, x flight height (a 30 m flight -> 12 m: wider than a house)
_RAISED_FRACTION = 0.05
_RAISED_MIN_M = 1.5


def build_heightmap(vertices: NDArray[np.float64], level_json: Path, out: Path) -> dict[str, np.ndarray]:
    """Rasterise the level-frame vertices into height / ground / obstacle grids and save them."""
    import cv2

    flight, units = _flight(level_json, vertices)
    lo, hi = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
    cell = max(float(np.max(hi - lo)) / _MAX_CELLS_PER_SIDE, 1e-6)
    shape = (int((hi[1] - lo[1]) / cell) + 1, int((hi[0] - lo[0]) / cell) + 1)
    rows = ((vertices[:, 1] - lo[1]) / cell).astype(np.int64)
    cols = ((vertices[:, 0] - lo[0]) / cell).astype(np.int64)
    height = np.full(shape, -np.inf)
    np.maximum.at(height, (rows, cols), vertices[:, 2])
    known = np.isfinite(height)
    if not known.any():
        raise ValueError("no vertices to rasterise")
    filled = _fill_holes(cv2, np.where(known, height, np.nan).astype(np.float32))
    window = int(min(max(3, int(round(_GROUND_WINDOW_FRACTION * flight / cell)) | 1), 2 * max(shape) + 1))
    ground = cv2.morphologyEx(filled, cv2.MORPH_OPEN, np.ones((window, window), np.uint8))
    smooth = max(3, window // 3)
    ground = cv2.blur(ground, (smooth, smooth))
    threshold = max(_RAISED_FRACTION * flight, _RAISED_MIN_M if units == "m" else 0.0)
    obstacle = known & ((filled - ground) > threshold)
    grids = {
        "origin": lo.astype(np.float64),
        "cell": np.array(cell),
        "height": filled.astype(np.float32),
        "ground": ground.astype(np.float32),
        "obstacle": obstacle,
        "known": known,
        "threshold": np.array(threshold),
        "flight_height": np.array(flight),
        "units": np.array(units),
    }
    np.savez_compressed(out, **grids)  # type: ignore[arg-type]
    return grids


def _fill_holes(cv2: object, grid: NDArray[np.float32]) -> NDArray[np.float32]:
    """Fill NaN cells with the highest known neighbour, growing outwards until none are left (OpenCV only)."""
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(4 * max(grid.shape)):
        holes = np.isnan(grid)
        if not holes.any():
            break
        grown = cv2.dilate(np.where(holes, -np.inf, grid).astype(np.float32), kernel)  # type: ignore[attr-defined]
        grid = np.where(holes & np.isfinite(grown), grown, grid).astype(np.float32)
    return np.nan_to_num(grid, nan=0.0)


def _flight(level_json: Path, vertices: NDArray[np.float64]) -> tuple[float, str]:
    """Return the flight height (level units) and the unit label; guess from the mesh without level.json."""
    if level_json.is_file():
        data = json.loads(level_json.read_text(encoding="utf-8"))
        return float(data["flight_height"]), str(data.get("units", "relative"))
    return max(float(np.max(np.ptp(vertices[:, :2], axis=0))) / 5.0, 1e-6), "relative"

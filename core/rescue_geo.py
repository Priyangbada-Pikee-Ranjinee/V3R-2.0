"""Rescue geometry on the level map: scale to metres, distance and direction from a base, range.

The level frame has X to the right of the first image, Y to its top, Z up, origin under the
drone's first position. Without a flight height the map is in relative units; a run can be
scaled afterwards from two clicked points of known real distance (scale.json in the run folder).
This module does NOT read the map, draw or know about Tk/Blender (pure functions + a small file).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

SCALE_FILE = "scale.json"
RAISED_FRACTION = 0.08  # a target this far above the ground (x flight height) is "raised" (roof, wall, tree)
RAISED_MIN_M = 2.0


@dataclass(frozen=True)
class Scale:
    """How many metres one map unit is, and where that number came from."""

    metres_per_unit: float
    source: str  # "flight height", "two points" or "none"

    @property
    def known(self) -> bool:
        """True when distances can be shown in metres."""
        return self.source != "none"

    def label(self, value_units: float) -> str:
        """Return a distance as text: metres when known, else map units."""
        if self.known:
            metres = value_units * self.metres_per_unit
            return f"{metres:.1f} m" if metres < 1000 else f"{metres / 1000:.2f} km"
        return f"{value_units:.2f} u"


def scale_from_points(a: tuple[float, float], b: tuple[float, float], real_metres: float) -> Scale:
    """Return the scale that makes the map distance a-b equal real_metres."""
    units = math.dist(a, b)
    if units <= 0.0 or real_metres <= 0.0:
        raise ValueError("pick two different points and a distance above 0")
    return Scale(real_metres / units, "two points")


def run_scale(run_folder: Path | None, units: str) -> Scale:
    """Return the run's scale: metres already, a saved two-point scale, or unknown."""
    if units == "m":
        return Scale(1.0, "flight height")
    if run_folder is not None:
        path = Path(run_folder) / SCALE_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return Scale(float(data["metres_per_unit"]), str(data.get("source", "two points")))
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return Scale(1.0, "none")


def save_scale(run_folder: Path, scale: Scale, a: tuple[float, float], b: tuple[float, float], metres: float) -> Path:
    """Write scale.json into the run folder (read by the app, the report and the Blender add-on)."""
    path = Path(run_folder) / SCALE_FILE
    payload = {"metres_per_unit": scale.metres_per_unit, "source": scale.source, "points": [a, b], "metres": metres}
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def distance(base: tuple[float, float], x: float, y: float) -> float:
    """Return the ground distance from base to (x, y) in map units."""
    return math.hypot(x - base[0], y - base[1])


def direction(base: tuple[float, float], x: float, y: float) -> str:
    """Return the clock direction from base to (x, y): 12 o'clock = map up, 3 = map right.

    Map up is the top of the drone's first image, not true north (there is no compass data), so
    a clock face relative to the map is used instead of N/E/S/W.
    """
    dx, dy = x - base[0], y - base[1]
    if math.hypot(dx, dy) < 1e-9:
        return "-"
    angle = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    hour = int((angle + 15.0) // 30.0) % 12
    return f"{12 if hour == 0 else hour} o'clock"


def where(z: float, flight_height_units: float, scale: Scale) -> str:
    """Return 'ground' or 'raised' (roof, wall, tree, rubble) from the target's height above ground."""
    if scale.known:
        threshold = max(RAISED_MIN_M / scale.metres_per_unit, RAISED_FRACTION * flight_height_units)
    else:
        threshold = RAISED_FRACTION * flight_height_units if flight_height_units > 0 else 0.0
    if threshold <= 0.0:
        return "-"
    return "raised" if z > threshold else "ground"


def in_range(base: tuple[float, float], x: float, y: float, range_m: float, scale: Scale) -> bool:
    """Return True when (x, y) is within range_m metres of base (always True for range 0 or no scale)."""
    if range_m <= 0.0 or not scale.known:
        return True
    return distance(base, x, y) * scale.metres_per_unit <= range_m

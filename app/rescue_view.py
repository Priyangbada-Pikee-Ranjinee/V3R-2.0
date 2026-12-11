"""Rescue extras of the app: base point, two-point scale, range filter, obstacles, distances.

Holds the state behind the map's Base / Scale / Range controls and formats the target table's
DIST, DIR and WHERE columns. Geometry lives in core/rescue_geo.py; this module only adapts it
to the live run (no Tk widgets here, so it is testable without a screen).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.map_render import Overlay, Pin
from app.state import LiveRun
from core import rescue_geo
from core.rescue_geo import Scale


@dataclass
class RescueState:
    """Base point, scale picks, range and the obstacle grid of the current run."""

    run_folder: Path | None = None
    base: tuple[float, float] = (0.0, 0.0)
    range_m: float = 0.0
    picks: list[tuple[float, float]] = field(default_factory=list)
    obstacles: dict[str, np.ndarray] | None = None

    def reset(self, run_folder: Path | None) -> None:
        """Start a new run: base at the launch point, no range, no picks, no obstacles."""
        self.run_folder, self.base, self.range_m, self.picks, self.obstacles = run_folder, (0.0, 0.0), 0.0, [], None

    def scale(self, live: LiveRun) -> Scale:
        """Return the run's scale (metres from the flight height, a saved two-point scale, or none)."""
        return rescue_geo.run_scale(self.run_folder, live.units)

    def add_pick(self, x: float, y: float) -> bool:
        """Add one scale point; return True once two points are picked."""
        self.picks = [(x, y)] if len(self.picks) >= 2 else [*self.picks, (x, y)]
        return len(self.picks) == 2

    def set_scale(self, metres: float) -> Scale:
        """Save the scale that makes the two picked points metres apart; raises ValueError if unusable."""
        if self.run_folder is None or len(self.picks) != 2:
            raise ValueError("start a run and pick two points on the map first")
        scale = rescue_geo.scale_from_points(self.picks[0], self.picks[1], metres)
        rescue_geo.save_scale(self.run_folder, scale, self.picks[0], self.picks[1], metres)
        return scale

    def overlay(self, live: LiveRun) -> Overlay:
        """Return what the map draws on top: base, range circle, picks, obstacles."""
        scale = self.scale(live)
        radius = self.range_m / scale.metres_per_unit if (self.range_m > 0 and scale.known) else 0.0
        grid = self.obstacles
        return Overlay(
            self.base,
            radius,
            tuple(self.picks),
            grid["obstacle"] if grid is not None else None,
            tuple(grid["origin"]) if grid is not None else (0.0, 0.0),  # type: ignore[arg-type]
            float(grid["cell"]) if grid is not None else 0.0,
        )

    def keep(self, live: LiveRun, pin: Pin) -> bool:
        """Return True when a pin is inside the range (or no range is set)."""
        return rescue_geo.in_range(self.base, pin.x, pin.y, self.range_m, self.scale(live))

    def columns(self, live: LiveRun, target: dict[str, object]) -> tuple[str, str, str]:
        """Return DIST, DIR and WHERE for one target."""
        x, y, z = (float(target[key]) for key in ("x", "y", "z"))  # type: ignore[arg-type]
        scale = self.scale(live)
        flight = flight_height(live)
        return (
            scale.label(rescue_geo.distance(self.base, x, y)),
            rescue_geo.direction(self.base, x, y),
            rescue_geo.where(z, flight, scale),
        )

    def between(self, live: LiveRun, a: dict[str, object], b: dict[str, object]) -> str:
        """Return the distance between two targets as text."""
        units = float(np.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"])))  # type: ignore[arg-type]
        return self.scale(live).label(units)

    def load_obstacles(self) -> bool:
        """Load run/mesh/heightmap.npz (written by the mesher); return True when found."""
        if self.run_folder is None:
            return False
        path = self.run_folder / "mesh" / "heightmap.npz"
        if not path.is_file():
            return False
        with np.load(path) as data:
            self.obstacles = {key: data[key] for key in ("obstacle", "origin", "cell")}
        return True


def flight_height(live: LiveRun) -> float:
    """Return the median camera height above the ground plane (map units), 0 before any window."""
    _, _, path = live.arrays()
    return float(np.median(path[:, 2])) if len(path) else 0.0

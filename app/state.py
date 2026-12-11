"""Saved app choices (video, stream, engine, device, altitude, preset, Blender location) and live run data."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app.map_render import Pin

PRESETS = {
    "laptop": {"window_frames": 4, "dvlt_image_size": 336, "dvlt_steps": 6, "keyframe_interval_s": 1.5},
    "desktop": {"window_frames": 8, "dvlt_image_size": 448, "dvlt_steps": 8, "keyframe_interval_s": 1.0},
}
SOLV3R_PRESETS = {  # Solv3R streams frame by frame: its preset sets the solver, the size its native 504 px
    "laptop": {"solv3r_preset": "S4", "dvlt_image_size": 336, "mesh_face_budget": 150000},
    "desktop": {"solv3r_preset": "L4", "dvlt_image_size": 504, "mesh_face_budget": 300000},
}
ENGINES = {  # app choice -> worker settings
    "solv3r_mesh": {"recon_backend": "solv3r", "build_mesh": "on"},
    "solv3r": {"recon_backend": "solv3r", "build_mesh": "off"},
    "dvlt": {"recon_backend": "dvlt", "build_mesh": "off"},
}
MAP_POINTS_PER_CHUNK = 20000  # the 2D map only needs a preview; Blender gets the full clouds


@dataclass
class AppSettings:
    """Everything the window remembers between sessions (app_settings.json in the repository)."""

    video: str = ""
    stream: str = ""
    device: str = "directml"
    engine: str = "solv3r_mesh"
    altitude_m: float = 0.0
    preset: str = "laptop"
    blender: str = ""
    detector: str = ""

    @staticmethod
    def load(path: Path) -> AppSettings:
        """Return saved settings, or defaults when the file is missing or unreadable."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            known = {k: v for k, v in data.items() if k in AppSettings.__dataclass_fields__}
            return AppSettings(**known)
        except (OSError, json.JSONDecodeError, TypeError):
            return AppSettings()

    def save(self, path: Path) -> None:
        """Write the settings file."""
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def worker_settings(self) -> dict[str, object]:
        """Return the setting overrides sent to the worker."""
        engine = self.engine if self.engine in ENGINES else "solv3r_mesh"
        solv3r = ENGINES[engine]["recon_backend"] == "solv3r"
        return {
            **PRESETS[self.preset],
            **(SOLV3R_PRESETS[self.preset] if solv3r else {}),
            **ENGINES[engine],
            "dvlt_device": self.device,
            "compute_backend": "directml" if self.device == "directml" else "cpu_reference",
            "flight_altitude_m": float(self.altitude_m),
            "debug_artifacts": "on",  # boxed keyframes feed the Camera view
        }


@dataclass
class LiveRun:
    """What the current run has produced so far (for the map and the target table)."""

    points: list[NDArray[np.float32]] = field(default_factory=list)
    colors: list[NDArray[np.uint8]] = field(default_factory=list)
    path: list[NDArray[np.float32]] = field(default_factory=list)
    targets: dict[int, dict[str, object]] = field(default_factory=dict)
    units: str = ""

    def add_cloud(self, file: str) -> None:
        """Add one cloud chunk (subsampled for the map) and its camera positions."""
        with np.load(file) as data:
            points, colors, cameras = data["points"], data["colors"], data["cameras"]
        step = max(1, len(points) // MAP_POINTS_PER_CHUNK)
        self.points.append(points[::step])
        self.colors.append(colors[::step])
        self.path.append(cameras)

    def arrays(self) -> tuple[NDArray[np.float32], NDArray[np.uint8], NDArray[np.float32]]:
        """Return all map points, their colours and the flight path as single arrays."""
        if not self.points:
            empty = np.zeros((0, 3), np.float32)
            return empty, np.zeros((0, 3), np.uint8), empty
        return np.vstack(self.points), np.vstack(self.colors), np.vstack(self.path)

    def pins(self) -> list[Pin]:
        """Return a pin for every target."""
        return [Pin(tid, str(t["category"]), _number(t["x"]), _number(t["y"])) for tid, t in self.targets.items()]


def _number(value: object) -> float:
    """Return a JSON number as float."""
    return float(value) if isinstance(value, (int, float, str)) else 0.0

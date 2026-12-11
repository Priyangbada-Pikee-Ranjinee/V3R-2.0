"""Synthetic aerial scene for end-to-end tests: a textured flat ground seen by a nadir camera.

The camera flies along +X at a fixed altitude. A frame is an exact crop of the ground mosaic,
so every pixel's true ground position is known; red discs are "people", a blue square a "dog".
Test-only (rule R1: mocks live in tests/).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Scene:
    """Geometry of the synthetic flight (metres unless noted)."""

    mosaic_gsd_m: float = 0.1
    frame_w: int = 320
    frame_h: int = 240
    frame_gsd_m: float = 0.2
    altitude_m: float = 50.0
    speed_m_per_frame: float = 0.6
    start_x_m: float = 40.0
    start_y_m: float = 40.0
    fps: float = 10.0
    frames: int = 120
    people: tuple[tuple[float, float], ...] = ((52.0, 40.0), (70.0, 46.0), (95.0, 36.0))
    dogs: tuple[tuple[float, float], ...] = ((80.0, 34.0),)
    object_radius_m: float = 1.5

    def camera_xy(self, frame_index: int) -> tuple[float, float]:
        """Return the ground position directly under the camera for one frame."""
        return self.start_x_m + frame_index * self.speed_m_per_frame, self.start_y_m

    def pixel_to_ground(self, frame_index: int, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return world (x, y) of source pixel centres; image right = +X, image down = -Y."""
        cx, cy = self.camera_xy(frame_index)
        x = cx + (u + 0.5 - self.frame_w / 2) * self.frame_gsd_m
        y = cy - (v + 0.5 - self.frame_h / 2) * self.frame_gsd_m
        return x, y

    def save(self, path: Path) -> None:
        """Write the scene as JSON for the fake recon server."""
        path.write_text(json.dumps(asdict(self)), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> Scene:
        """Read a scene JSON written by save()."""
        data = json.loads(path.read_text(encoding="utf-8"))
        data["people"] = tuple(tuple(p) for p in data["people"])
        data["dogs"] = tuple(tuple(p) for p in data["dogs"])
        return Scene(**data)


def mosaic(scene: Scene) -> np.ndarray:
    """Return the ground texture (BGR) with the people and dogs painted on it."""
    size_x = int((scene.start_x_m + scene.frames * scene.speed_m_per_frame + 60) / scene.mosaic_gsd_m)
    size_y = int((scene.start_y_m + 40) / scene.mosaic_gsd_m)
    rng = np.random.default_rng(7)
    noise = rng.integers(60, 200, size=(size_y // 8, size_x // 8, 3), dtype=np.uint8)
    ground = cv2.resize(noise, (size_x, size_y), interpolation=cv2.INTER_CUBIC)
    ground[..., 2] = np.minimum(ground[..., 2], ground[..., 1])  # keep ground non-red
    ground[..., 0] = np.minimum(ground[..., 0], ground[..., 1])  # keep ground non-blue
    radius = int(scene.object_radius_m / scene.mosaic_gsd_m)
    for x, y in scene.people:
        cv2.circle(ground, _mosaic_px(scene, x, y, size_y), radius, (20, 20, 235), -1)
    for x, y in scene.dogs:
        px, py = _mosaic_px(scene, x, y, size_y)
        cv2.rectangle(ground, (px - radius, py - radius), (px + radius, py + radius), (235, 20, 20), -1)
    return ground


def write_video(scene: Scene, path: Path) -> Path:
    """Render the flight to an MJPG AVI and return its path."""
    ground = mosaic(scene)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), scene.fps, (scene.frame_w, scene.frame_h))
    step = int(round(scene.frame_gsd_m / scene.mosaic_gsd_m))
    for index in range(scene.frames):
        cx, cy = scene.camera_xy(index)
        col, row = _mosaic_px(scene, cx, cy, ground.shape[0])
        half_w, half_h = scene.frame_w * step // 2, scene.frame_h * step // 2
        crop = ground[row - half_h : row + half_h, col - half_w : col + half_w]
        writer.write(cv2.resize(crop, (scene.frame_w, scene.frame_h), interpolation=cv2.INTER_AREA))
    writer.release()
    return path


def _mosaic_px(scene: Scene, x: float, y: float, size_y: int) -> tuple[int, int]:
    """Return the mosaic pixel (col, row) of world (x, y); mosaic rows grow towards -Y."""
    return int(round(x / scene.mosaic_gsd_m)), size_y - int(round(y / scene.mosaic_gsd_m))

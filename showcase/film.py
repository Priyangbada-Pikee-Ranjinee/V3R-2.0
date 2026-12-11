"""A Solv3R-style fly-around film of a run's dense scene, with the rescue pins drawn on top.

Uses Solv3R's renderer (showcase/render.py) on the CPU: point splats, eye-dome lighting, camera
frustums along the flight path. V3R adds glowing pins with their id and distance from the launch
point. The video is written with OpenCV (H.264 where Windows offers it, else MPEG-4), so no
separate ffmpeg is needed.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from showcase.scene import ShowcaseError

PIN_RGB = {
    "human": (255, 59, 48),
    "animal": (255, 165, 0),
    "tree": (52, 199, 89),
    "vehicle": (58, 141, 255),
    "boat": (25, 211, 218),
    "building": (185, 190, 200),
    "hazard": (200, 60, 230),
    "other": (230, 230, 60),
}


def make_film(
    run_folder: str | Path,
    seconds: float = 8.0,
    fps: int = 24,
    size: tuple[int, int] = (1280, 720),
    swing: float = 70.0,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Render run/solv3r/film.mp4 from scene.ply (build_scene first); return its path."""
    import torch
    from PIL import Image, ImageDraw

    from showcase import render as solv3r_render

    run = Path(run_folder)
    folder = run / "solv3r"
    if not (folder / "scene.ply").is_file():
        raise ShowcaseError("no dense scene yet: run 'python -m showcase <run>' (or Build mesh) first")
    xyz, rgb = _read_ply(folder / "scene.ply")
    with np.load(folder / "scene.npz") as data:
        c2w = data["c2w"].astype(np.float64)
    pins = _targets(run)
    distance = np.linalg.norm(xyz - np.median(xyz, 0), axis=1)
    keep = distance < 2.5 * np.quantile(distance, 0.9)
    xyz, rgb = xyz[keep], rgb[keep]
    center, up, back, cam_elevation = solv3r_render.frame_scene(xyz, c2w, aerial=True)
    size = (size[0] // 2 * 2, size[1] // 2 * 2)
    elevation = math.radians(min(60.0, max(25.0, cam_elevation + 15.0)))
    view = math.cos(elevation) * back + math.sin(elevation) * up
    yaws = np.linspace(-swing / 2, swing / 2, 5)
    dist = solv3r_render.fit_distance(xyz, center, view, up, size, 50.0, yaws)
    spacing = solv3r_render.point_spacing(xyz)
    points, colours = torch.tensor(xyz), torch.tensor(rgb)
    spacing_t = torch.tensor(spacing)
    out = folder / "film.mp4"
    writer = _writer(out, fps, size)
    frames = int(seconds * fps)
    for index in range(frames):
        yaw = 0.5 * swing * math.sin(2 * math.pi * index / frames)
        eye = center + solv3r_render.rotate(view, up, yaw) * dist
        image, (rotation, focal) = solv3r_render.render(
            points, colours, spacing_t, eye, center, up, size, 50.0, 1.2, 1.0, [8, 12, 22]
        )
        frame = Image.fromarray(image)
        draw = ImageDraw.Draw(frame)
        solv3r_render.draw_cameras(draw, c2w, 16 / 9, eye, rotation, focal, frame.size, 0.03 * dist, 0.05 * dist, True)
        _draw_pins(draw, pins, eye, rotation, focal, frame.size)
        frame = frame.resize(size, Image.Resampling.BOX)
        writer.write(np.asarray(frame)[:, :, ::-1].copy())
        if progress is not None:
            progress(index + 1, frames)
    writer.release()
    return out


def _draw_pins(draw: object, pins: list[dict[str, object]], eye: np.ndarray, rotation: np.ndarray, focal: float,
               wh: tuple[int, int]) -> None:  # fmt: skip
    """Draw each target as a glowing disc with its label (in the 2x render, before downscaling)."""
    for pin in pins:
        q = (np.array(pin["xyz"], dtype=float) - eye) @ rotation.T
        if q[2] <= 1e-3:
            continue
        u, v = focal * q[0] / q[2] + wh[0] / 2, focal * q[1] / q[2] + wh[1] / 2
        colour = PIN_RGB.get(str(pin["category"]), (230, 230, 60))
        for radius, alpha in ((34, 70), (24, 140)):
            ring = (u - radius, v - radius, u + radius, v + radius)
            draw.ellipse(ring, outline=(*colour, alpha), width=6)  # type: ignore[attr-defined]
        disc = (u - 13, v - 13, u + 13, v + 13)
        draw.ellipse(disc, fill=colour, outline=(255, 255, 255), width=4)  # type: ignore[attr-defined]
        draw.text((u + 30, v - 34), str(pin["label"]), fill=(255, 255, 255), font_size=34)  # type: ignore[attr-defined]


def _targets(run: Path) -> list[dict[str, object]]:
    """Return the run's targets (level frame) with a short label: H1 / A2 and the distance from launch."""
    path = run / "targets" / "targets.csv"
    if not path.is_file():
        return []
    scale = _metres_per_unit(run)
    pins = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            x, y, z = float(row["x"]), float(row["y"]), float(row["z"])
            far = math.hypot(x, y)
            text = f"{far * scale:.0f} m" if scale else f"{far:.1f} u"
            label = f"{row['category'][0].upper()}{row['target_id']}  {text}"
            pins.append({"xyz": (x, y, z), "category": row["category"], "label": label})
    return pins


def _metres_per_unit(run: Path) -> float:
    """Return metres per map unit (flight height or a two-point scale), or 0 when unknown."""
    report = run / "report.md"
    if report.is_file() and "Units: **m**" in report.read_text(encoding="utf-8"):
        return 1.0
    scale = run / "scale.json"
    if scale.is_file():
        return float(json.loads(scale.read_text(encoding="utf-8"))["metres_per_unit"])
    return 0.0


def _read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the binary PLY written by solv3r.export.write_ply."""
    with path.open("rb") as handle:
        count = 0
        while (line := handle.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"):
                count = int(line.split()[-1])
        records = np.frombuffer(handle.read(count * 15), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    return records["p"].copy(), records["c"].copy()


def _writer(path: Path, fps: int, size: tuple[int, int]) -> Any:
    """Return an OpenCV video writer: H.264 if available, else MPEG-4."""
    import cv2

    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)  # type: ignore[attr-defined]
        if writer.isOpened():
            return writer
    raise ShowcaseError(f"cannot write {path}: no MP4 encoder in OpenCV")

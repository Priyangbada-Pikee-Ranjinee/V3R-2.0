"""Test double for recon_server: speaks the same protocol, returns exact synthetic geometry.

--backend dvlt: like Deja View, every window comes back in its own arbitrary frame (a different
random similarity per window, centre-crop grid), so the alignment chain is exercised for real.
--backend solv3r: like Solv3R, every window shares ONE frame, the grid stretches without a crop,
and per-frame z-depth and intrinsics come back too (the bundle and mesher path). Test-only (R1).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from core.localize import model_grid
from tests.fakes.scene import Scene

_PATCH = 14


def _gauge(window: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Return a per-window random scale, rotation and translation (deterministic per window)."""
    rng = np.random.default_rng(100 + window)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(-math.pi, math.pi)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k
    return float(rng.uniform(0.2, 3.0)), rotation, rng.normal(scale=20.0, size=3)


def reconstruct(
    scene: Scene, frames: list[str], window: int, image_size: int, solv3r: bool = False
) -> dict[str, np.ndarray]:
    """Return recon arrays for the frames, in this window's frame (one shared frame for solv3r)."""
    scale, rotation, shift = _gauge(0 if solv3r else window)
    grid = model_grid(scene.frame_w, scene.frame_h, image_size, _PATCH, stretch=solv3r)
    gv, gu = np.mgrid[0 : grid.out_h, 0 : grid.out_w].astype(np.float64)
    offset = 0.0 if solv3r else 0.5  # Solv3R's pixel convention has no half-pixel offset
    src_u = (gu + offset + grid.left) * scene.frame_w / grid.resized_w - offset
    src_v = (gv + offset + grid.top) * scene.frame_h / grid.resized_h - offset
    camera_rotation = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    points, c2w, colors = [], [], []
    for path in frames:
        index = int(re.search(r"frame_(\d+)", Path(path).name).group(1))  # type: ignore[union-attr]
        x, y = scene.pixel_to_ground(index, src_u, src_v)
        world = np.stack((x, y, np.zeros_like(x)), axis=-1)
        points.append(scale * world @ rotation.T + shift)
        centre = np.array([*scene.camera_xy(index), scene.altitude_m])
        c2w.append(np.column_stack((rotation @ camera_rotation, scale * rotation @ centre + shift)))
        image = cv2.cvtColor(np.asarray(cv2.imread(path)), cv2.COLOR_BGR2RGB)
        resized = cv2.resize(image, (grid.resized_w, grid.resized_h))
        colors.append(resized[grid.top : grid.top + grid.out_h, grid.left : grid.left + grid.out_w])
    conf = np.random.default_rng(window).uniform(0.5, 1.0, size=(len(frames), grid.out_h, grid.out_w))
    arrays: dict[str, np.ndarray] = {
        "points": np.array(points, dtype=np.float32),
        "conf": conf.astype(np.float32),
        "c2w": np.array(c2w, dtype=np.float32),
        "colors": np.array(colors, dtype=np.uint8),
        "image_size": np.array(image_size),
        "patch_size": np.array(_PATCH),
    }
    if solv3r:
        arrays.update(_depth_and_intrinsics(arrays["points"], arrays["c2w"], gu, gv))
        arrays["grid"] = np.array("stretch")
    return arrays


def _depth_and_intrinsics(points: np.ndarray, c2w: np.ndarray, gu: np.ndarray, gv: np.ndarray) -> dict:
    """Return per-frame z-depth and the pinhole intrinsics that reproduce the points exactly."""
    depths, intrinsics = [], []
    for frame_points, pose in zip(points.astype(np.float64), c2w.astype(np.float64), strict=True):
        camera = (frame_points - pose[:, 3]) @ pose[:, :3]
        z = camera[..., 2]
        fx, cx = np.polyfit((camera[..., 0] / z).ravel(), gu.ravel(), 1)
        fy, cy = np.polyfit((camera[..., 1] / z).ravel(), gv.ravel(), 1)
        depths.append(z)
        intrinsics.append([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return {"depth": np.array(depths, dtype=np.float32), "K": np.array(intrinsics, dtype=np.float32)}


def main() -> int:
    """Serve requests until 'stop' or end of input."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--fail-window", type=int, default=-1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--backend", default="dvlt", choices=("solv3r", "dvlt"))
    parser.add_argument("--preset", default="S4")
    args = parser.parse_args()
    scene = Scene.load(Path(args.scene))
    print(json.dumps({"event": "ready", "device": "fake"}), flush=True)
    for line in sys.stdin:
        if line.strip() == "stop":
            break
        request = json.loads(line)
        window = int(request["window"])
        if window == args.fail_window:
            print(json.dumps({"event": "result", "window": window, "ok": False, "error": "injected"}), flush=True)
            continue
        arrays = reconstruct(scene, request["frames"], window, args.image_size, args.backend == "solv3r")
        partial = request["out"] + ".partial.npz"
        np.savez(partial, **arrays)  # type: ignore[arg-type]
        os.replace(partial, request["out"])
        print(
            json.dumps({"event": "result", "window": window, "ok": True, "file": request["out"], "ms": 1}), flush=True
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

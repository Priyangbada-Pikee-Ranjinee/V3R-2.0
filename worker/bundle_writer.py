"""Save every reconstructed frame as an RGB-D bundle, in the V3RSEMG layout, for the mesher.

One NPZ per frame (00000.npz, 00001.npz, ...) with the keys the V3RSEMG methods read:
color (h,w,3) uint8, depth (h,w) z-depth, extrinsic (4,4) camera-to-world, K (3,3), conf (h,w),
plus frame_index, t_s and the full-resolution keyframe path. Cameras and depth are moved into the
MAP frame (the window's Sim(3) applied); level.json holds the map-to-level transform, so a mesh
built from the bundle lands exactly where the rescue targets are. This module does NOT mesh.
"""

from __future__ import annotations

import json
import os

import numpy as np

from core._run_folder import RunFolder
from core.align import Sim3
from core.ground import LevelFrame
from worker.mapping import Recon
from worker.records import WindowPlan


class BundleWriter:
    """Appends the new frames of each accepted window to run/bundle/."""

    def __init__(self, run: RunFolder) -> None:
        """Start an empty bundle; files appear only for windows that carry depth (Solv3R)."""
        self.run = run
        self.count = 0
        self._level_written = False

    def add_window(self, plan: WindowPlan, recon: Recon, sim: Sim3, level: LevelFrame) -> int:
        """Write the plan's new frames; return how many were written (0 without depth)."""
        if recon.depth is None or recon.intrinsics is None:
            return 0
        self.run.bundle_dir().mkdir(parents=True, exist_ok=True)
        if not self._level_written:
            write_level(self.run, level)
            self._level_written = True
        written = 0
        for slot in range(plan.new_from, len(plan.frames)):
            frame = plan.frames[slot]
            c2w = np.eye(4)
            c2w[:3, :3] = sim.rotation @ recon.c2w[slot, :, :3].astype(np.float64)
            c2w[:3, 3] = sim.apply(recon.c2w[slot, :, 3])
            path = self.run.bundle_npz(self.count)
            temporary = path.with_name(path.stem + ".partial.npz")
            np.savez_compressed(
                temporary,
                color=recon.colors[slot],
                depth=(recon.depth[slot] * sim.scale).astype(np.float32),
                extrinsic=c2w.astype(np.float32),
                K=recon.intrinsics[slot].astype(np.float32),
                conf=recon.conf[slot].astype(np.float32),
                frame_index=np.array(frame.frame_index),
                t_s=np.array(frame.t_s),
                keyframe=np.array(frame.path),
            )
            os.replace(temporary, path)
            self.count += 1
            written += 1
        return written


def write_level(run: RunFolder, level: LevelFrame) -> None:
    """Write the map-to-level transform and its units next to the bundle."""
    transform = level.transform
    payload = {
        "scale": float(transform.scale),
        "rotation": np.asarray(transform.rotation, dtype=float).tolist(),
        "translation": np.asarray(transform.translation, dtype=float).tolist(),
        "units": level.units,
        "flight_height": float(level.flight_height),
    }
    run.level_json().write_text(json.dumps(payload, indent=1), encoding="utf-8")


def read_level(path: str | os.PathLike[str]) -> Sim3:
    """Return the map-to-level Sim(3) saved by write_level."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return Sim3(
        float(data["scale"]), np.array(data["rotation"], dtype=float), np.array(data["translation"], dtype=float)
    )

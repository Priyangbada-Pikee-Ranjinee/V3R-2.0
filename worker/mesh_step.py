"""End-of-run step: turn the run's RGB-D bundle into a textured mesh and tell Blender about it.

This module does NOT mesh by itself (mesher/ does) and never fails the run: a mesh error becomes
a report line with the command to retry.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from typing import IO

from core.debugio import RunFolder
from core.live_messages import MeshMessage, ShowcaseMessage
from worker.live_settings import LiveSettings
from worker.publisher import Channel


def build_run_mesh(
    run: RunFolder,
    live: LiveSettings,
    log: IO[str],
    channel: Channel,
    units: str,
    status: Callable[[str, str, bool], None],
) -> str:
    """Build the mesh when enabled and a bundle exists; return the report line ('' when skipped)."""
    if live.build_mesh != "on" or not any(run.bundle_dir().glob("*.npz")):
        return ""
    from mesher import MeshError, MeshOptions, build_mesh

    status("meshing", "building the textured 3D mesh (TSDF + full-res colours)", True)
    options = MeshOptions(voxel_ratio=live.mesh_voxel_ratio, face_budget=live.mesh_face_budget)
    try:
        result = build_mesh(run.root, options)
    except (MeshError, MemoryError, RuntimeError) as exc:
        log.write(f"mesh failed: {exc}\n")
        return f"Mesh failed: {exc} (try again with: python -m mesher {run.root})"
    channel.send(MeshMessage(result.ply, result.faces, units))
    line = (
        f"{result.faces} faces from {result.frames} frames in {result.seconds:.1f} s "
        f"(voxel {result.voxel:.3g}): `{result.ply}`"
    )
    status("meshing", "building the dense Solv3R scene and the 3D viewer", True)
    return line + "\n\n" + _showcase(run, log, channel)


def _showcase(run: RunFolder, log: IO[str], channel: Channel) -> str:
    """Build the dense scene + browser viewer in a separate process (torch stays out of the worker)."""
    command = [sys.executable, "-m", "showcase", str(run.root)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Dense scene skipped: {exc}"
    log.write(done.stderr[-4000:])
    for text in reversed(done.stdout.strip().splitlines()):
        reply = json.loads(text) if text.startswith("{") else {}
        if reply.get("event") == "scene":
            scene = str(run.root / "solv3r" / "scene.npz")
            channel.send(ShowcaseMessage(scene, str(reply["viewer"]), int(reply["points"])))
            return f"Dense Solv3R scene: {reply['points']} points; open `solv3r/viewer.html` in a browser."
        if reply.get("event") == "error":
            return f"Dense scene failed: {reply['error']} (retry: python -m showcase {run.root})"
    return f"Dense scene failed (exit {done.returncode}); see worker.log"

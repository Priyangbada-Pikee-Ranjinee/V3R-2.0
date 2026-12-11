"""End-of-run step: turn the run's RGB-D bundle into a textured mesh and the dense Solv3R scene.

Both run as separate processes (python -m mesher, python -m showcase) with a time limit, so a
library that hangs or crashes (Open3D, SciPy or torch next to ONNX Runtime DirectML on Windows)
can never freeze the worker. A failure becomes a report line with the command to retry.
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
    status("meshing", "building the dense Solv3R scene for the 3D VIEW", True)
    scene_line = _showcase(run, log, channel)  # first: the 3D VIEW must not wait on (or lose to) the mesh
    status("meshing", "building the textured 3D mesh (TSDF + full-res colours)", True)
    command = [sys.executable, "-m", "mesher", str(run.root), "--voxel-ratio", str(live.mesh_voxel_ratio),
               "--faces", str(live.mesh_face_budget)]  # fmt: skip
    reply = _run_json(command, log, timeout_s=300)
    if not reply.get("ok"):
        return f"{scene_line}\n\nMesh failed: {reply.get('error')} (try again with: python -m mesher {run.root})"
    channel.send(MeshMessage(str(reply["ply"]), int(reply["faces"]), units))  # type: ignore[call-overload]
    line = (
        f"{reply['faces']} faces from {reply['frames']} frames in {float(reply['seconds']):.1f} s "  # type: ignore[arg-type]
        f"(voxel {float(reply['voxel']):.3g}): `{reply['ply']}`"  # type: ignore[arg-type]
    )
    return scene_line + "\n\n" + line


def _showcase(run: RunFolder, log: IO[str], channel: Channel) -> str:
    """Build the dense scene + browser viewer in a separate process (torch stays out of the worker)."""
    reply = _run_json([sys.executable, "-m", "showcase", str(run.root)], log, timeout_s=600)
    if reply.get("event") == "scene":
        scene = str(run.root / "solv3r" / "scene.npz")
        channel.send(ShowcaseMessage(scene, str(reply["viewer"]), int(reply["points"])))  # type: ignore[call-overload]
        return f"Dense Solv3R scene: {reply['points']} points; open `solv3r/viewer.html` in a browser."
    return f"Dense scene failed: {reply.get('error')} (retry: python -m showcase {run.root})"


def _run_json(command: list[str], log: IO[str], timeout_s: float) -> dict[str, object]:
    """Run a helper process; return its last JSON reply line, or {'error': ...} on failure or timeout."""
    log.write(f"running: {' '.join(command)}\n")
    log.flush()
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        log.write(f"timed out after {timeout_s:.0f} s\n")
        return {"error": f"took longer than {timeout_s / 60:.0f} minutes and was stopped"}
    except OSError as exc:
        return {"error": str(exc)}
    log.write(done.stderr[-4000:])
    for text in reversed(done.stdout.strip().splitlines()):
        if text.startswith("{"):
            try:
                return dict(json.loads(text))
            except json.JSONDecodeError:
                continue
    return {"error": f"exit code {done.returncode}; see worker.log"}

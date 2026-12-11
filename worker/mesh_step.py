"""End-of-run step: turn the run's RGB-D bundle into a textured mesh and the dense Solv3R scene.

Both run as separate processes (python -m mesher, python -m showcase) with a time limit, so a
library that hangs or crashes (Open3D, SciPy or torch next to ONNX Runtime DirectML on Windows)
can never freeze the worker. A failure becomes a report line with the command to retry.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import IO

from core.debugio import RunFolder
from core.live_messages import MeshMessage, ShowcaseMessage
from core.progress_text import describe, parse
from worker.live_settings import LiveSettings
from worker.publisher import Channel

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0  # type: ignore[attr-defined]


def build_run_mesh(
    run: RunFolder,
    live: LiveSettings,
    log: IO[str],
    channel: Channel,
    units: str,
    status: Callable[[str, str, bool], None],
) -> str:
    """Build the dense scene, then the mesh, when enabled and a bundle exists; return the report lines."""
    if live.build_mesh != "on" or not any(run.bundle_dir().glob("*.npz")):
        return ""

    def show(step: str) -> Callable[[str], None]:
        return lambda text: status("meshing", f"{step} · {text}" if text else step, True)

    scene_line = _showcase(run, log, channel, show("3D view 1/2"))  # first: the 3D VIEW never waits on the mesh
    command = [sys.executable, "-m", "mesher", str(run.root), "--voxel-ratio", str(live.mesh_voxel_ratio),
               "--faces", str(live.mesh_face_budget)]  # fmt: skip
    reply = run_json(command, log, 300, show("Mesh 2/2"))
    if not reply.get("ok"):
        return f"{scene_line}\n\nMesh failed: {reply.get('error')} (try again with: python -m mesher {run.root})"
    channel.send(MeshMessage(str(reply["ply"]), int(reply["faces"]), units))  # type: ignore[call-overload]
    line = (
        f"{reply['faces']} faces from {reply['frames']} frames in {float(reply['seconds']):.1f} s "  # type: ignore[arg-type]
        f"(voxel {float(reply['voxel']):.3g}): `{reply['ply']}`"  # type: ignore[arg-type]
    )
    return scene_line + "\n\n" + line


def _showcase(run: RunFolder, log: IO[str], channel: Channel, show: Callable[[str], None]) -> str:
    """Build the dense scene + browser viewer in a separate process (torch stays out of the worker)."""
    reply = run_json([sys.executable, "-m", "showcase", str(run.root)], log, 600, show)
    if reply.get("event") == "scene":
        scene = str(run.root / "solv3r" / "scene.npz")
        channel.send(ShowcaseMessage(scene, str(reply["viewer"]), int(reply["points"])))  # type: ignore[call-overload]
        return f"Dense Solv3R scene: {reply['points']} points; open `solv3r/viewer.html` in a browser."
    return f"Dense scene failed: {reply.get('error')} (retry: python -m showcase {run.root})"


def run_json(command: list[str], log: IO[str], timeout_s: float, show: Callable[[str], None]) -> dict[str, object]:
    """Run a helper, pass its progress lines to show(), return its last JSON reply ({'error'} on failure)."""
    log.write(f"running: {' '.join(command)}\n")
    log.flush()
    started = time.monotonic()
    show("starting")
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=_stderr(log), text=True, bufsize=1,
                                   creationflags=_NO_WINDOW)  # fmt: skip
    except OSError as exc:
        return {"error": str(exc)}
    timer = threading.Timer(timeout_s, process.kill)
    timer.start()
    last: dict[str, object] = {}
    try:
        for text in process.stdout or []:
            progress = parse(text)
            if progress is not None:
                show(describe(progress, time.monotonic() - started))
            elif text.startswith("{"):
                try:
                    last = dict(json.loads(text))
                except json.JSONDecodeError:
                    continue
        process.wait()
    finally:
        timer.cancel()
    if time.monotonic() - started >= timeout_s:
        log.write(f"timed out after {timeout_s:.0f} s\n")
        return {"error": f"took longer than {timeout_s / 60:.0f} minutes and was stopped"}
    return last or {"error": f"exit code {process.returncode}; see worker.log"}


def _stderr(log: IO[str]) -> IO[str] | int:
    """The helper's error output goes to the worker log when it is a real file."""
    try:
        log.fileno()
    except (AttributeError, OSError, ValueError):
        return subprocess.DEVNULL
    return log

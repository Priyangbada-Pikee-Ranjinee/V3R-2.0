"""Start/stop a V3R run and apply its messages on a Blender timer, never blocking the UI.

start() writes the run config and spawns the worker; a 250 ms timer drains at most
MAX_UPDATES_PER_TICK messages within TICK_BUDGET_MS and returns. Stop sends "stop", then kills
the worker if it has not exited after STOP_TIMEOUT_S. This module only touches bpy in the timer.
"""

import json
import os
import time
from datetime import datetime

import bpy

from . import scene_applier
from .process_manager import WorkerProcess

# Mirrors of core/settings.py (max_updates_per_tick, tick_budget_ms, stop_timeout_s);
# tests/test_blender_addon.py fails if they drift apart.
MAX_UPDATES_PER_TICK = 6
TICK_BUDGET_MS = 30
STOP_TIMEOUT_S = 10.0
TIMER_INTERVAL_S = 0.25
POINT_SIZE_PER_HEIGHT = 0.003  # 0.15 m points at 50 m flight height; works in relative units too
MARKER_SIZE_PER_HEIGHT = 0.06  # 3 m pins at 50 m flight height

_session = {}


class StartError(RuntimeError):
    """Raised when a run cannot start (missing paths, nothing selected)."""


def is_active():
    """Return True while a worker process belongs to this Blender session."""
    return "process" in _session


def start(context):
    """Write the run config, start the worker and register the timer; returns the run folder."""
    settings, prefs = context.scene.v3r_settings, _prefs(context)
    source_kind, source = _source(settings)
    repo = bpy.path.abspath(prefs.repo_path)
    if not os.path.isdir(os.path.join(repo, "worker")):
        raise StartError("Set the V3R repository folder in the add-on preferences")
    runs = bpy.path.abspath(prefs.runs_path) or os.path.join(repo, "runs")
    os.makedirs(runs, exist_ok=True)
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    config_path = os.path.join(runs, f"{run_id}.config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(_config(settings, prefs, source_kind, source, runs, run_id), handle, indent=2)
    command = [bpy.path.abspath(prefs.python_path) or "python", "-m", "worker", "--config", config_path]
    process = WorkerProcess(command, repo, os.path.join(runs, f"{run_id}.stderr.log"))
    _session.update(process=process, scene=context.scene.name, stop_sent_at=None, run=os.path.join(runs, run_id))
    settings.run_folder = os.path.join(runs, run_id)
    settings.targets.clear()
    _set_status(settings, "starting", f"worker started ({source_kind})")
    bpy.app.timers.register(_tick, first_interval=TIMER_INTERVAL_S)
    return settings.run_folder


def stop():
    """Ask the worker to stop; the timer finishes applying output and kills it after the timeout."""
    process = _session.get("process")
    if process is None:
        return
    process.send_stop()
    _session["stop_sent_at"] = time.monotonic()


def shutdown():
    """Kill any worker immediately (add-on unregister / Blender quit)."""
    process = _session.pop("process", None)
    if process is not None:
        process.kill()
        process.close()
    _session.clear()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)


def _tick():
    """Apply a bounded batch of messages; return the next interval, or None when the run ended."""
    process = _session.get("process")
    scene = bpy.data.scenes.get(_session.get("scene", ""))
    if process is None or scene is None:
        shutdown()
        return None
    settings = scene.v3r_settings
    started = time.perf_counter()
    for _ in range(MAX_UPDATES_PER_TICK):
        line = process.next_line()
        if line is None or (time.perf_counter() - started) * 1000.0 > TICK_BUDGET_MS:
            break
        _apply_line(settings, line)
    stop_sent = _session.get("stop_sent_at")
    if stop_sent is not None and time.monotonic() - stop_sent > STOP_TIMEOUT_S:
        process.kill()
    code = process.exit_code()
    if code is None or process.has_lines():
        return TIMER_INTERVAL_S
    _finish(settings, process, code)
    return None


def _finish(settings, process, code):
    """Record the end of a run in the panel state and release the process."""
    process.close()
    _session.clear()
    settings.is_running = False
    if code != 0 and settings.state not in ("failed",):
        _set_status(settings, "failed", f"worker exited with code {code}; see {settings.run_folder}")


def _apply_line(settings, line):
    """Apply one JSON message line to the scene and the panel state."""
    try:
        message = json.loads(line)
    except json.JSONDecodeError:
        _set_status(settings, settings.state, f"unreadable worker line: {line[:80]}")
        return
    kind = message.get("type")
    if kind == "pipeline_status":
        settings.state, settings.status_text, settings.units = message["state"], message["text"], message["units"]
        if message["units"] == "m":
            settings.scale_source, settings.metres_per_unit = "flight height", 1.0
        settings.frames_read, settings.keyframes = message["frames_read"], message["keyframes"]
        settings.windows_done, settings.windows_rejected = message["windows_done"], message["windows_rejected"]
        settings.target_count = message["targets"]
    elif kind == "cloud":
        apply_cloud_message(settings, message)
    elif kind == "target_upsert":
        scene_applier.apply_target(message, settings.marker_size)
        upsert_target_item(settings, message)
    elif kind == "mesh":
        apply_mesh_file(settings, os.path.join(os.path.dirname(message["file"]), "mesh.npz"))
    elif kind == "showcase":
        apply_dense_file(settings, message["scene"])
    elif kind == "error":
        _set_status(settings, "failed", f"{message['code']}: {message['message']}")


def apply_mesh_file(settings, path):
    """Load the run's textured mesh (if the file exists) and show it instead of the points."""
    if not os.path.isfile(path):
        return False
    settings.mesh_faces = scene_applier.apply_mesh(path)
    settings.show_mesh, settings.show_points = True, False
    return True


def apply_dense_file(settings, path):
    """Load the dense Solv3R scene (if it exists) with points half as big as the window clouds."""
    if not os.path.isfile(path):
        return 0
    settings.dense_points = scene_applier.apply_dense(path, settings.point_size * 0.5)
    return settings.dense_points


def apply_cloud_message(settings, message):
    """Add one cloud chunk; the first chunk sizes points and pins from the flight height."""
    first = not any(o.name.startswith("V3R_cloud_") for o in bpy.data.objects)
    height = scene_applier.apply_cloud(bpy.context.scene, message["window"], message["file"], settings.point_size)
    if first and height > 0.0:
        settings.point_size = POINT_SIZE_PER_HEIGHT * height
        settings.marker_size = MARKER_SIZE_PER_HEIGHT * height


def upsert_target_item(settings, message):
    """Update the panel's rescue-target list entry for one target."""
    item = next((t for t in settings.targets if t.target_id == message["target_id"]), None)
    if item is None:
        item = settings.targets.add()
        item.target_id = message["target_id"]
    item.category, item.label, item.snapshot = message["category"], message["label"], message["snapshot"]
    item.confidence, item.sightings = message["confidence"], message["sightings"]
    item.position = (message["x"], message["y"], message["z"])
    item.last_seen_s = message["last_t_s"]
    item.name = f"{message['category'].upper()} {message['target_id']:03d}"


def _set_status(settings, state, text):
    """Set the panel status fields."""
    settings.state, settings.status_text = state, text


def _source(settings):
    """Return (kind, source) from the panel, preferring a stream link when one is set."""
    if settings.stream_link.strip():
        return "stream", settings.stream_link.strip()
    if settings.video_path:
        return "file", bpy.path.abspath(settings.video_path)
    raise StartError("Choose a video file or enter a stream link")


def _config(settings, prefs, source_kind, source, runs, run_id):
    """Return the worker run config (see worker/config.py)."""
    overrides = {
        "flight_altitude_m": settings.flight_altitude_m,
        "keyframe_interval_s": settings.keyframe_interval_s,
        "window_frames": settings.stm_frames,
        "dvlt_device": settings.dvlt_device,
        "dvlt_image_size": settings.dvlt_image_size,
        "dvlt_steps": settings.dvlt_steps,
        "detector_conf": settings.detector_conf,
        "compute_backend": settings.compute_backend,
        "debug_artifacts": "on" if settings.debug_mode else "always_first_run",
    }
    return {
        "source_kind": source_kind,
        "source": source,
        "runs_root": runs,
        "run_id": run_id,
        "detector_model": bpy.path.abspath(prefs.detector_model),
        "class_map": bpy.path.abspath(prefs.class_map) if prefs.class_map else "",
        "settings": overrides,
    }


def _prefs(context):
    """Return this add-on's preferences."""
    return context.preferences.addons[__package__.rpartition(".")[0]].preferences

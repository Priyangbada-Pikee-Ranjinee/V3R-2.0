"""Check a stream URL in the background (worker `probe` command) and report the result.

The probe runs in a separate process on a thread, so a dead URL never freezes Blender; a timer
copies the result into the panel. This module only touches bpy in the timer.
"""

import json
import os
import subprocess
import threading

import bpy

PROBE_TIMEOUT_S = 5.0  # mirror of core/settings.py probe_timeout_s
_result = {}


def start(context):
    """Start probing the current stream link; the icon shows 'checking' until it finishes."""
    settings = context.scene.v3r_settings
    prefs = context.preferences.addons[__package__.rpartition(".")[0]].preferences
    url = settings.stream_link.strip()
    if not url:
        settings.stream_state, settings.stream_message = "UNKNOWN", ""
        return
    settings.stream_state, settings.stream_message = "CHECKING", "checking..."
    command = [bpy.path.abspath(prefs.python_path) or "python", "-m", "worker", "probe", "--url", url,
               "--timeout", str(PROBE_TIMEOUT_S)]  # fmt: skip
    cwd = bpy.path.abspath(prefs.repo_path) or None
    _result.clear()
    threading.Thread(target=_run, args=(command, cwd, url), daemon=True).start()
    scene_name = context.scene.name
    bpy.app.timers.register(lambda: _poll(scene_name, url), first_interval=0.5)


def _run(command, cwd, url):
    """Run the probe process and store (ok, message) for the timer."""
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S * 3,
                              creationflags=flags)  # fmt: skip
        reply = json.loads(done.stdout.strip().splitlines()[-1]) if done.stdout.strip() else {}
        _result[url] = (bool(reply.get("ok")), str(reply.get("message", done.stderr[-200:])))
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, IndexError) as exc:
        _result[url] = (False, f"probe failed: {exc}")


def _poll(scene_name, url):
    """Copy the finished probe result into the panel; keep polling until it exists."""
    if url not in _result:
        return 0.5
    scene = bpy.data.scenes.get(scene_name)
    if scene is not None and scene.v3r_settings.stream_link.strip() == url:
        ok, message = _result.pop(url)
        scene.v3r_settings.stream_state = "OK" if ok else "FAILED"
        scene.v3r_settings.stream_message = message
    return None

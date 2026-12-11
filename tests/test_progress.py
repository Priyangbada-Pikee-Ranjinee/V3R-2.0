"""Progress lines from the helpers, the worker's streaming runner and mesh sampling for the 3D VIEW."""

from __future__ import annotations

import io
import json
import sys

import numpy as np
import pytest

from core.progress_text import describe, parse
from worker.mesh_step import run_json


def test_progress_lines_become_a_status_with_a_bar() -> None:
    line = json.dumps({"event": "progress", "stage": "fusing depth frames into 3D", "done": 7, "total": 13})
    progress = parse(line)
    assert progress is not None
    text = describe(progress, 42.0, "Mesh 2/2")
    assert text.startswith("Mesh 2/2 · fusing depth frames into 3D 7/13 [")
    assert "54%" in text and text.endswith("0:42")
    assert parse('{"ok": true}') is None and parse("Traceback ...") is None
    assert "[" not in describe({"stage": "saving", "done": 0, "total": 1}, 5.0)


def test_worker_streams_progress_and_returns_the_last_reply() -> None:
    script = (
        "import json\n"
        "for i in range(3):\n"
        "    print(json.dumps({'event': 'progress', 'stage': 'step', 'done': i, 'total': 3}), flush=True)\n"
        "print(json.dumps({'ok': True, 'faces': 5}))\n"
    )
    seen: list[str] = []
    reply = run_json([sys.executable, "-c", script], io.StringIO(), 60, seen.append)
    assert reply == {"ok": True, "faces": 5}
    assert seen[0] == "starting" and any("2/3" in text for text in seen)


def test_worker_stops_a_helper_that_takes_too_long() -> None:
    reply = run_json([sys.executable, "-c", "import time; time.sleep(30)"], io.StringIO(), 1, lambda _t: None)
    assert "stopped" in str(reply["error"])


def test_mesh_is_shown_as_points_spread_over_its_faces() -> None:
    pytest.importorskip("tkinter")
    from app.scene_view import mesh_samples

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [10, 10, 0]], np.float32)
    faces = np.array([[0, 1, 2]], np.int32)
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [9, 9, 9]], np.uint8)
    points, rgb = mesh_samples(vertices, faces, colors, count=2000)
    assert points.shape == (2000, 3) and rgb.dtype == np.uint8
    assert (points[:, :2] >= -1e-6).all() and (points[:, 0] + points[:, 1] <= 1 + 1e-6).all()
    assert not (rgb == 9).all(axis=1).any()  # the unused vertex never colours the surface

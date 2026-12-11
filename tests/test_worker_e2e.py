"""End-to-end: synthetic flight video -> worker process -> fake Deja View -> 3D rescue targets.

The worker runs as a real subprocess exactly as Blender starts it (config file, JSON lines on
stdout, "stop" on stdin). The fake recon server returns every window in a different random
frame, so these tests prove the alignment chain, ground levelling, metric scale, detection
placement and target fusion against known ground truth.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from core.live_messages import CloudMessage, MeshMessage, PipelineStatusMessage, TargetUpsertMessage, parse_message
from tests.fakes.detector_onnx import colour_blob_detector
from tests.fakes.scene import Scene, write_video

REPO = Path(__file__).resolve().parents[1]
_SETTINGS = {
    "keyframe_interval_s": 1.0,
    "min_sharpness": 5.0,
    "window_frames": 5,
    "window_overlap": 2,
    "dvlt_image_size": 224,
    "flight_altitude_m": 50.0,
    "compute_backend": "cpu_reference",
    "detector_conf": 0.3,
    "debug_artifacts": "on",
    "stop_timeout_s": 5.0,
}


def _start(tmp_path: Path, scene: Scene, extra: list[str], settings: dict[str, object]) -> subprocess.Popen[str]:
    """Write inputs and a run config, then start the worker like the Blender add-on does."""
    scene.save(tmp_path / "scene.json")
    config = {
        "source_kind": "file",
        "source": str(write_video(scene, tmp_path / "flight.avi")),
        "runs_root": str(tmp_path / "runs"),
        "run_id": "run_test",
        "detector_model": str(colour_blob_detector(tmp_path / "blobs.onnx")),
        "recon_command": [
            sys.executable,
            "-m",
            "tests.fakes.fake_recon_server",
            "--scene",
            str(tmp_path / "scene.json"),
            *extra,
        ],
        "settings": settings,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    command = [sys.executable, "-m", "worker", "--config", str(tmp_path / "config.json")]
    return subprocess.Popen(command, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def _finish(process: subprocess.Popen[str]) -> list[object]:
    """Read every message until the worker exits (stdin stays open, as in Blender), then return them."""
    assert process.stdout is not None and process.stdin is not None
    lines = list(process.stdout)
    process.stdin.close()
    process.wait(timeout=120)
    return [parse_message(line) for line in lines if line.strip()]


def _targets(tmp_path: Path) -> list[dict[str, str]]:
    with (tmp_path / "runs" / "run_test" / "targets" / "targets.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("engine", ["solv3r", "dvlt"])
def test_people_and_dog_land_at_true_positions_in_metres(tmp_path: Path, engine: str) -> None:
    """Three people and one dog are found once each, within 1 m of the truth, in metres (both 3D engines)."""
    scene = Scene()
    process = _start(tmp_path, scene, [], {**_SETTINGS, "recon_backend": engine})
    messages = _finish(process)
    assert process.returncode == 0
    statuses = [m for m in messages if isinstance(m, PipelineStatusMessage)]
    assert statuses[-1].state == "done"
    assert statuses[-1].units == "m"
    assert statuses[-1].windows_done == 4 and statuses[-1].windows_rejected == 0
    assert any(isinstance(m, CloudMessage) and m.points > 0 for m in messages)
    assert any(isinstance(m, TargetUpsertMessage) for m in messages)
    origin_x, origin_y = scene.camera_xy(0)
    rows = _targets(tmp_path)
    found = {(r["category"], round(float(r["x"])), round(float(r["y"]))) for r in rows}
    expected = [("human", x, y) for x, y in scene.people] + [("animal", x, y) for x, y in scene.dogs]
    assert len(rows) == len(expected), found
    for category, x, y in expected:
        near = [
            r for r in rows if abs(float(r["x"]) - (x - origin_x)) < 1.0 and abs(float(r["y"]) - (y - origin_y)) < 1.0
        ]
        match = [r for r in near if r["category"] == category]
        assert len(match) == 1, (category, x - origin_x, y - origin_y, found)
        assert abs(float(match[0]["z"])) < 0.5
    run = tmp_path / "runs" / "run_test"
    assert (run / "report.md").read_text(encoding="utf-8").count("| human |") == 3
    assert list((run / "cloud").glob("window_*.ply")) and list((run / "detect").glob("*.jpg"))
    bundle = sorted((run / "bundle").glob("*.npz"))
    if engine == "dvlt":
        assert not bundle  # Deja View gives no depth maps, so no bundle and no mesh
        return
    assert len(bundle) >= 10 and (run / "bundle" / "level.json").is_file()
    _check_mesh(run, messages, rows, origin_x, origin_y)


def _check_mesh(run: Path, messages: list[object], rows: list[dict[str, str]], ox: float, oy: float) -> None:
    """With Open3D installed the run ends with a mesh whose ground passes under the targets."""
    try:
        import open3d as o3d
    except ImportError:
        assert "Mesh failed" in (run / "report.md").read_text(encoding="utf-8")
        return
    meshes = [m for m in messages if isinstance(m, MeshMessage)]
    assert meshes and meshes[-1].faces > 1000, (run / "report.md").read_text(encoding="utf-8")
    vertices = np.asarray(o3d.io.read_triangle_mesh(meshes[-1].file).vertices)
    assert abs(float(np.median(vertices[:, 2]))) < 0.5  # ground at z = 0 in the level frame, in metres
    for row in rows:
        near = np.hypot(vertices[:, 0] - float(row["x"]), vertices[:, 1] - float(row["y"])) < 1.0
        assert near.any(), f"no mesh under target {row['id']}"


def test_rejected_window_is_counted_and_mapping_continues(tmp_path: Path) -> None:
    """A Deja View failure on window 1 is reported; later windows still align and publish."""
    process = _start(tmp_path, Scene(), ["--fail-window", "1"], _SETTINGS)
    messages = _finish(process)
    assert process.returncode == 0
    final = [m for m in messages if isinstance(m, PipelineStatusMessage)][-1]
    assert final.windows_rejected == 1 and final.windows_done >= 2
    report = (tmp_path / "runs" / "run_test" / "report.md").read_text(encoding="utf-8")
    assert "recon error" in report


def test_stop_ends_the_run_and_still_writes_the_report(tmp_path: Path) -> None:
    """'stop' on stdin ends a long run quickly with exit code 0 and a finished report."""
    process = _start(tmp_path, Scene(frames=1500), [], _SETTINGS)
    assert process.stdout is not None and process.stdin is not None
    for line in process.stdout:
        message = parse_message(line)
        if isinstance(message, CloudMessage):
            break
    process.stdin.write("stop\n")
    process.stdin.flush()
    _finish(process)
    assert process.returncode == 0
    report = (tmp_path / "runs" / "run_test" / "report.md").read_text(encoding="utf-8")
    assert "Ending: **stopped**" in report


def test_missing_detector_is_a_clear_fatal_error(tmp_path: Path) -> None:
    """A missing model file fails fast with an error message, not a hang."""
    config = {
        "source_kind": "file",
        "source": str(write_video(Scene(frames=5), tmp_path / "v.avi")),
        "runs_root": str(tmp_path),
        "run_id": "r",
        "detector_model": str(tmp_path / "none.onnx"),
    }
    (tmp_path / "c.json").write_text(json.dumps(config), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-m", "worker", "--config", str(tmp_path / "c.json")],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 2
    assert "detector model not found" in done.stdout


@pytest.mark.parametrize("backend", ["directml"])
def test_unavailable_backend_is_never_silently_replaced(tmp_path: Path, backend: str) -> None:
    """Asking for DirectML where it is not installed is an error, not a CPU fallback."""
    import onnxruntime as ort

    if "DmlExecutionProvider" in ort.get_available_providers():
        pytest.skip("DirectML is available here")
    process = _start(tmp_path, Scene(frames=20), [], {**_SETTINGS, "compute_backend": backend})
    messages = _finish(process)
    assert process.returncode == 2
    assert any("DmlExecutionProvider not available" in getattr(m, "message", "") for m in messages)

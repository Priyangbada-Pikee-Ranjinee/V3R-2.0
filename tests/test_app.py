"""Desktop app tests that need no screen: map rendering, saved settings, worker runner, Blender command."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from app.blender_link import blender_command
from app.map_render import Pin, nearest_pin, render
from app.runner import RunController
from app.state import AppSettings, LiveRun
from tests.fakes.detector_onnx import colour_blob_detector
from tests.fakes.scene import Scene, write_video

REPO = Path(__file__).resolve().parents[1]


def test_render_places_pins_where_the_world_says() -> None:
    """A pin at a world position is drawn at the pixel the transform reports, and clicks find it."""
    points = np.array([[0, 0, 0], [100, 50, 0]], np.float32)
    colors = np.array([[255, 255, 255], [255, 0, 0]], np.uint8)
    pins = [Pin(7, "human", 50.0, 25.0)]
    image, transform = render(points, colors, np.zeros((0, 3), np.float32), pins, (400, 300), selected=7)
    px, py = transform.to_pixel(50.0, 25.0)
    assert image.shape == (300, 400, 3)
    assert tuple(image[py, px]) == (20, 20, 255)
    assert nearest_pin(pins, transform, px + 3, py - 2) == 7
    assert nearest_pin(pins, transform, px + 60, py) is None
    assert transform.to_world(px, py) == (np.float64(transform.to_world(px, py)[0]), transform.to_world(px, py)[1])


def test_settings_round_trip_and_worker_overrides(tmp_path: Path) -> None:
    """Saved choices come back; the laptop preset and the CPU choice reach the worker settings."""
    settings = AppSettings(video="a.mp4", device="cpu", altitude_m=60.0, preset="laptop")
    settings.save(tmp_path / "s.json")
    loaded = AppSettings.load(tmp_path / "s.json")
    assert loaded == settings
    overrides = loaded.worker_settings()
    assert overrides["window_frames"] == 4 and overrides["dvlt_image_size"] == 336
    assert overrides["dvlt_device"] == "cpu" and overrides["compute_backend"] == "cpu_reference"
    assert overrides["flight_altitude_m"] == 60.0
    assert AppSettings.load(tmp_path / "missing.json") == AppSettings()


def test_runner_streams_messages_from_a_real_worker(tmp_path: Path) -> None:
    """The app's runner starts the worker, receives clouds and targets, and sees it finish."""
    scene = Scene()
    scene.save(tmp_path / "scene.json")
    config: dict[str, object] = {
        "source_kind": "file",
        "source": str(write_video(scene, tmp_path / "v.avi")),
        "detector_model": str(colour_blob_detector(tmp_path / "d.onnx")),
        "recon_command": [
            sys.executable,
            "-m",
            "tests.fakes.fake_recon_server",
            "--scene",
            str(tmp_path / "scene.json"),
        ],
        "settings": {
            "flight_altitude_m": 50.0,
            "compute_backend": "cpu_reference",
            "min_sharpness": 5.0,
            "window_frames": 5,
            "window_overlap": 2,
            "dvlt_image_size": 224,
        },
    }
    runner = RunController(REPO, sys.executable)
    folder = runner.start(config, tmp_path / "runs")
    live, deadline, messages = LiveRun(), time.monotonic() + 120, []
    while runner.is_running():
        assert time.monotonic() < deadline
        for message in runner.poll():
            messages.append(message)
            if message["type"] == "cloud":
                live.add_cloud(str(message["file"]))
            if message["type"] == "target_upsert":
                live.targets[int(message["target_id"])] = message  # type: ignore[call-overload]
        time.sleep(0.05)
    assert runner.exit_code() == 0
    assert (folder / "report.md").is_file()
    assert len(live.pins()) == 4 and len(live.arrays()[0]) > 0 and len(live.arrays()[2]) == 12


def test_blender_command_runs_the_loader_script_with_the_run_folder() -> None:
    """Blender is started with the loader script and the run folder after '--'."""
    command = blender_command("blender.exe", Path("runs/run_1"), REPO)
    assert command[:2] == ["blender.exe", "--python"]
    assert command[2].endswith("blender_open_run.py") and Path(command[2]).is_file()
    assert command[3:] == ["--", str(Path("runs/run_1")), str(REPO)]

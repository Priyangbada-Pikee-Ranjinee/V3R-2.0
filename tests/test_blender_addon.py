"""Blender 5.2 add-on test (bpy module): Start -> worker -> timer applies clouds and targets.

Skipped when the bpy wheel is not installed. Timers do not fire in background mode, so the
test calls the add-on's own timer function in a loop, exactly as Blender would every 250 ms.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from core import settings as core_settings
from tests.fakes.detector_onnx import colour_blob_detector
from tests.fakes.scene import Scene, write_video

bpy = pytest.importorskip("bpy")
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def addon(tmp_path: Path):  # type: ignore[no-untyped-def]
    """Enable the V3R add-on in a fresh factory-settings Blender and yield its service module."""
    import addon_utils

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    addon_utils.enable("V3R", default_set=True, handle_error=None)
    from V3R.services import reconstruction_service

    yield reconstruction_service
    reconstruction_service.shutdown()
    addon_utils.disable("V3R")


def test_tick_budget_mirrors_core_settings(addon) -> None:  # type: ignore[no-untyped-def]
    """The Blender-side budget constants equal the core settings defaults."""
    values = core_settings.defaults()
    assert addon.MAX_UPDATES_PER_TICK == values["max_updates_per_tick"]
    assert addon.TICK_BUDGET_MS == values["tick_budget_ms"]
    assert addon.STOP_TIMEOUT_S == values["stop_timeout_s"]


def test_start_builds_clouds_path_and_targets_in_the_scene(addon, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A full run populates the V3R collections and the rescue-target list."""
    scene_spec = Scene()
    scene_spec.save(tmp_path / "scene.json")
    prefs = bpy.context.preferences.addons["V3R"].preferences
    prefs.python_path, prefs.repo_path, prefs.runs_path = sys.executable, str(REPO), str(tmp_path / "runs")
    prefs.detector_model = str(colour_blob_detector(tmp_path / "blobs.onnx"))
    settings = bpy.context.scene.v3r_settings
    settings.video_path = str(write_video(scene_spec, tmp_path / "flight.avi"))
    settings.flight_altitude_m, settings.stm_frames, settings.dvlt_image_size = 50.0, 5, 224
    settings.compute_backend, settings.detector_conf = "cpu_reference", 0.3
    original = addon._config

    def with_fake_recon(*args):  # type: ignore[no-untyped-def]
        config = original(*args)
        config["recon_command"] = [sys.executable, "-m", "tests.fakes.fake_recon_server", "--scene",
                                   str(tmp_path / "scene.json")]  # fmt: skip
        config["settings"].update(window_overlap=2, min_sharpness=5.0)
        return config

    monkeypatch.setattr(addon, "_config", with_fake_recon)
    bpy.ops.v3r.toggle_reconstruction()
    assert settings.is_running
    deadline = time.monotonic() + 120
    while addon._tick() is not None:
        assert time.monotonic() < deadline, settings.status_text
        time.sleep(0.02)
    assert not settings.is_running
    assert settings.state == "done", settings.status_text
    assert settings.units == "m"
    clouds = [o for o in bpy.data.collections["V3R Point Cloud"].objects]
    assert len(clouds) == 4 and all(len(o.data.vertices) > 0 for o in clouds)
    assert clouds[0].modifiers["V3R_Points"].node_group.name == "V3R_Points"
    assert len(bpy.data.objects["V3R_flight_path"].data.splines[0].points) == 12
    markers = bpy.data.collections["V3R Rescue Targets"].objects
    assert sorted(o["v3r_category"] for o in markers) == ["animal", "human", "human", "human"]
    assert sorted(t.category for t in settings.targets) == ["animal", "human", "human", "human"]
    human = next(o for o in markers if o["v3r_category"] == "human")
    assert human.data.materials[0].diffuse_color[0] == pytest.approx(1.0)
    settings.target_index = 0
    bpy.ops.v3r.clear_results()
    assert not [o for o in bpy.data.objects if o.name.startswith("V3R_")]


def test_start_without_source_reports_an_error(addon) -> None:  # type: ignore[no-untyped-def]
    """Pressing Start with nothing selected cancels with a message instead of crashing."""
    prefs = bpy.context.preferences.addons["V3R"].preferences
    prefs.repo_path = str(REPO)
    with pytest.raises(RuntimeError, match="Choose a video file or enter a stream link"):
        bpy.ops.v3r.toggle_reconstruction()  # background mode turns the ERROR report into an exception
    assert not bpy.context.scene.v3r_settings.is_running


def test_laptop_preset_sets_low_memory_values(addon) -> None:  # type: ignore[no-untyped-def]
    """The laptop preset fits an integrated GPU sharing 8 GB of RAM; desktop restores defaults."""
    settings = bpy.context.scene.v3r_settings
    bpy.ops.v3r.apply_preset(preset="LAPTOP")
    assert (settings.stm_frames, settings.dvlt_image_size, settings.dvlt_steps) == (4, 336, 6)
    assert settings.keyframe_interval_s == pytest.approx(1.5)
    bpy.ops.v3r.apply_preset(preset="DESKTOP")
    assert (settings.stm_frames, settings.dvlt_image_size, settings.dvlt_steps) == (8, 448, 8)


def test_open_in_blender_loader_script_imports_a_run_folder(addon, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """The script the desktop app passes to Blender loads clouds, path and targets from a run folder."""
    import runpy

    from tests.test_worker_e2e import _SETTINGS, _finish, _start

    process = _start(tmp_path, Scene(), [], _SETTINGS)
    _finish(process)
    run = tmp_path / "runs" / "run_test"
    bpy.ops.wm.read_factory_settings(use_empty=False)  # default scene with Cube/Light/Camera, like a fresh Blender
    sys.argv = ["blender", "--python", "app/blender_open_run.py", "--", str(run), str(REPO)]
    runpy.run_path(str(REPO / "app" / "blender_open_run.py"), run_name="__main__")
    settings = bpy.context.scene.v3r_settings
    assert settings.state == "loaded" and settings.units == "m"
    assert len(bpy.data.collections["V3R Point Cloud"].objects) == 4
    assert sorted(t.category for t in settings.targets) == ["animal", "human", "human", "human"]
    assert "Cube" not in bpy.data.objects
    assert settings.point_size == pytest.approx(0.15, rel=0.01)


def test_rescue_route_and_flood_level(addon, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """The route visits every person nearest-first from the start; the flood count reacts to the level."""
    import runpy

    from tests.test_worker_e2e import _SETTINGS, _finish, _start

    _finish(_start(tmp_path, Scene(), [], _SETTINGS))
    sys.argv = ["blender", "--", str(tmp_path / "runs" / "run_test"), str(REPO)]
    runpy.run_path(str(REPO / "app" / "blender_open_run.py"), run_name="__main__")
    settings = bpy.context.scene.v3r_settings
    assert bpy.ops.v3r.plan_route(include_animals=False) == {"FINISHED"}
    route = bpy.data.objects["V3R_rescue_route"].data.splines[0].points
    assert len(route) == 4  # start + 3 people
    first_stop = route[1].co
    assert (first_stop[0], first_stop[1]) == pytest.approx((12.1, -0.7), abs=1.0)  # nearest person first
    assert settings.route_summary.startswith("Route: 3 stops")
    settings.show_flood = True
    settings.flood_level = 1.0
    assert settings.flood_summary.startswith("3 people below")
    settings.flood_level = -1.0
    assert settings.flood_summary.startswith("0 people below")
    bpy.ops.v3r.clear_route()
    assert "V3R_rescue_route" not in bpy.data.objects


def test_run_with_a_textured_mesh_shows_the_mesh_instead_of_points(addon, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """mesh/mesh.npz of a run is loaded with its vertex colours; the panel toggles mesh and points."""
    import runpy

    import numpy as np

    from tests.test_worker_e2e import _SETTINGS, _finish, _start

    _finish(_start(tmp_path, Scene(), [], _SETTINGS))
    run = tmp_path / "runs" / "run_test"
    (run / "mesh").mkdir(exist_ok=True)
    ys, xs = np.mgrid[0:11, 0:21].astype(np.float32)
    vertices = np.stack((xs * 3.0, ys * 3.0 - 15.0, np.zeros_like(xs)), axis=-1).reshape(-1, 3)
    quads = [(r * 21 + c, r * 21 + c + 1, (r + 1) * 21 + c) for r in range(10) for c in range(20)]
    quads += [(r * 21 + c + 1, (r + 1) * 21 + c + 1, (r + 1) * 21 + c) for r in range(10) for c in range(20)]
    colors = np.tile(np.array([[200, 30, 30]], np.uint8), (len(vertices), 1))
    np.savez(run / "mesh" / "mesh.npz", vertices=vertices, faces=np.array(quads, np.int32), colors=colors)
    (run / "solv3r").mkdir(exist_ok=True)
    dense = np.random.default_rng(0).uniform(-10, 60, (5000, 3)).astype(np.float32)
    np.savez(run / "solv3r" / "scene.npz", points=dense, colors=np.full((5000, 3), 90, np.uint8),
             cameras=np.zeros((2, 3), np.float32))  # fmt: skip
    sys.argv = ["blender", "--", str(run), str(REPO)]
    runpy.run_path(str(REPO / "app" / "blender_open_run.py"), run_name="__main__")
    settings = bpy.context.scene.v3r_settings
    mesh = bpy.data.objects["V3R_mesh"].data
    assert len(mesh.polygons) == 400 and settings.mesh_faces == 400
    assert "faces" in settings.status_text or "mesh of 400" in settings.status_text
    red = mesh.color_attributes["Col"].data[0].color_srgb
    assert red[0] == pytest.approx(200 / 255, abs=0.01) and red[1] == pytest.approx(30 / 255, abs=0.01)
    assert bpy.data.collections["V3R Point Cloud"].hide_viewport and not bpy.data.collections["V3R Mesh"].hide_viewport
    settings.show_points = True
    assert not bpy.data.collections["V3R Point Cloud"].hide_viewport
    assert len(settings.targets) == 4  # pins load on top of the mesh as before
    assert settings.dense_points == 5000 and "5000 dense" in settings.status_text
    assert not bpy.data.objects["V3R_cloud_dense"].hide_viewport and bpy.data.objects["V3R_cloud_0000"].hide_viewport


def test_base_range_and_route_around_an_obstacle(addon, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """Range hides far pins; with a wall in the obstacle grid the route walks around it (longer than straight)."""
    import runpy

    import numpy as np

    from tests.test_worker_e2e import _SETTINGS, _finish, _start

    _finish(_start(tmp_path, Scene(), [], _SETTINGS))
    run = tmp_path / "runs" / "run_test"
    (run / "mesh").mkdir(exist_ok=True)
    obstacle = np.zeros((60, 100), bool)  # 1 m cells from (-20, -30)
    obstacle[0:45, 26] = True  # a wall at x = 6.5 m from y = -30 to +15
    grid = {"origin": np.array([-20.0, -30.0]), "cell": np.array(1.0), "ground": np.zeros((60, 100), np.float32),
            "obstacle": obstacle, "known": np.ones((60, 100), bool)}  # fmt: skip
    np.savez(run / "mesh" / "heightmap.npz", **grid)  # type: ignore[arg-type]
    sys.argv = ["blender", "--", str(run), str(REPO)]
    runpy.run_path(str(REPO / "app" / "blender_open_run.py"), run_name="__main__")
    settings = bpy.context.scene.v3r_settings
    assert settings.scale_source == "flight height"
    assert bpy.ops.v3r.plan_route(include_animals=False) == {"FINISHED"}
    assert "around obstacles" in settings.route_summary
    route = np.array([tuple(p.co)[:2] for p in bpy.data.objects["V3R_rescue_route"].data.splines[0].points])
    assert route[:, 1].max() > 14.0  # went over the top end of the wall
    settings.range_m = 20.0
    assert settings.range_summary == "3 targets outside 20 m"
    hidden = [o.name for o in bpy.data.objects if o.name.startswith("V3R_target_") and o.hide_viewport]
    assert len(hidden) == 3 and not bpy.data.objects["V3R_range_ring"].hide_viewport
    bpy.context.scene.cursor.location = (12.0, 0.0, 0.0)
    assert bpy.ops.v3r.set_base() == {"FINISHED"}
    assert (settings.base_x, settings.base_y) == (12.0, 0.0)
    from V3R.services import rescue_area

    assert rescue_area.distance_text(settings, (12.0, 10.0, 0.0)) == "10.0 m, 12 o'clock"

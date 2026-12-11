"""Analytic tests for Sim(3) alignment, ground levelling, box localization and target fusion."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.align import AlignmentError, Sim3, robust_sim3, umeyama
from core.ground import fit_plane_trimmed, level_frame
from core.localize import box_to_grid, locate_box, model_grid
from core.targets import Sighting, TargetTracker


def _rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _grid_points(count: int) -> np.ndarray:
    """Deterministic, non-degenerate 3D point set."""
    index = np.arange(count, dtype=np.float64)
    return np.stack((np.sin(index * 0.7) * 5, np.cos(index * 1.3) * 3, np.sin(index * 0.11) * 2), axis=1)


def test_umeyama_recovers_known_similarity() -> None:
    """A known scale/rotation/translation is recovered exactly from clean points."""
    truth = Sim3(2.5, _rotation_z(0.6), np.array([1.0, -2.0, 3.0]))
    src = _grid_points(50)
    fitted = umeyama(src, truth.apply(src), np.ones(50))
    assert fitted.scale == pytest.approx(2.5)
    np.testing.assert_allclose(fitted.rotation, truth.rotation, atol=1e-9)
    np.testing.assert_allclose(fitted.translation, truth.translation, atol=1e-9)


def test_robust_sim3_ignores_gross_outliers() -> None:
    """Ten percent wild outliers do not move the trimmed fit."""
    truth = Sim3(0.5, _rotation_z(-1.1), np.array([0.0, 4.0, -1.0]))
    src = _grid_points(200)
    dst = truth.apply(src)
    dst[::10] += 50.0
    result = robust_sim3(src, dst, np.ones(200), trim_fraction=0.2)
    assert result.sim.scale == pytest.approx(0.5, rel=1e-6)
    assert result.rmse < 1e-6


def test_compose_matches_sequential_application() -> None:
    """outer.compose(inner) equals applying inner then outer."""
    inner = Sim3(1.5, _rotation_z(0.3), np.array([1.0, 0.0, 0.0]))
    outer = Sim3(0.2, _rotation_z(-0.9), np.array([0.0, 2.0, 1.0]))
    points = _grid_points(10)
    np.testing.assert_allclose(outer.compose(inner).apply(points), outer.apply(inner.apply(points)))


def test_umeyama_rejects_too_few_points() -> None:
    """Two points cannot define a similarity."""
    with pytest.raises(AlignmentError):
        umeyama(np.zeros((2, 3)), np.zeros((2, 3)), np.ones(2))


def test_level_frame_puts_ground_at_zero_and_scales_to_altitude() -> None:
    """A tilted ground plane maps to z=0 and cameras end at the given altitude in metres."""
    xs, ys = np.meshgrid(np.linspace(-10, 10, 30), np.linspace(-10, 10, 30))
    ground = np.stack((xs.ravel(), ys.ravel(), np.zeros(xs.size)), axis=1)
    building = ground[:150] + np.array([0.0, 0.0, 3.0])
    tilt = Sim3(
        0.1,
        np.array([[1, 0, 0], [0, math.cos(0.4), -math.sin(0.4)], [0, math.sin(0.4), math.cos(0.4)]]),
        np.array([5.0, 1.0, 2.0]),
    )
    world = tilt.apply(np.vstack((ground, building)))
    cameras = tilt.apply(np.array([[0.0, 0.0, 40.0], [5.0, 0.0, 40.0]]))
    plane = fit_plane_trimmed(world, keep_fraction=0.6)
    frame = level_frame(plane, cameras, tilt.rotation @ np.array([1.0, 0.0, 0.0]), altitude_m=80.0)
    levelled_ground = frame.transform.apply(tilt.apply(ground))
    np.testing.assert_allclose(levelled_ground[:, 2], 0.0, atol=1e-6)
    np.testing.assert_allclose(frame.transform.apply(cameras)[:, 2], 80.0, atol=1e-6)
    np.testing.assert_allclose(frame.transform.apply(cameras)[0, :2], 0.0, atol=1e-6)
    assert frame.units == "m"
    assert frame.flight_height == pytest.approx(80.0)


def test_level_frame_without_altitude_is_relative() -> None:
    """No altitude keeps the reconstruction scale and labels units relative."""
    ground = np.stack((np.repeat(np.arange(5.0), 5), np.tile(np.arange(5.0), 5), np.zeros(25)), axis=1)
    frame = level_frame(fit_plane_trimmed(ground, 0.9), np.array([[1.0, 1.0, 7.0]]), np.array([1.0, 0, 0]), 0.0)
    assert frame.units == "relative"
    assert frame.transform.scale == 1.0
    assert frame.flight_height == pytest.approx(7.0)


def test_model_grid_matches_deja_view_preprocess() -> None:
    """1920x1080 at 448 px: resize to 448x252, crop to 448x252 multiples of 14."""
    grid = model_grid(1920, 1080, 448, 14)
    assert (grid.resized_w, grid.resized_h) == (448, 252)
    assert (grid.out_w, grid.out_h) == (448, 252)
    assert box_to_grid((960.0, 540.0, 1920.0, 1080.0), grid) == pytest.approx((224.0, 126.0, 448.0, 252.0))


def test_locate_box_returns_centre_and_extent() -> None:
    """Points on a flat plane x=u, y=v: a 20 px box centred at (30, 40) has extent 18 (inset edges)."""
    vs, us = np.mgrid[0:100, 0:100].astype(np.float64)
    points = np.stack((us + 0.5, vs + 0.5, np.zeros_like(us)), axis=-1)
    location = locate_box(points, np.ones((100, 100)), (20.0, 30.0, 40.0, 50.0), inner_fraction=0.5)
    assert location is not None
    np.testing.assert_allclose(location.position, [30.0, 40.0, 0.0], atol=0.6)
    assert location.extent == pytest.approx(18.0, abs=1.0)


def test_locate_box_without_confident_points_is_none() -> None:
    """Zero confidence everywhere means the box cannot be placed; no guess is made."""
    points = np.zeros((10, 10, 3))
    assert locate_box(points, np.zeros((10, 10)), (1.0, 1.0, 5.0, 5.0), 0.5) is None


def _sighting(category: str, x: float, conf: float, t: float) -> Sighting:
    return Sighting(category, category, conf, x, 0.0, 0.0, 1.0, t, int(t), f"s{t}.jpg")


def test_tracker_merges_nearby_same_category_and_splits_others() -> None:
    """Two close humans merge; an animal at the same place and a far human stay separate."""
    tracker = TargetTracker(merge_radius=2.0)
    first = tracker.add(_sighting("human", 0.0, 0.5, 1.0))
    merged = tracker.add(_sighting("human", 1.0, 0.5, 2.0))
    tracker.add(_sighting("animal", 0.5, 0.9, 3.0))
    tracker.add(_sighting("human", 10.0, 0.9, 4.0))
    assert merged.target_id == first.target_id
    assert merged.sightings == 2
    assert merged.x == pytest.approx(0.5)
    assert (merged.first_t_s, merged.last_t_s) == (1.0, 2.0)
    assert [t.category for t in tracker.targets()] == ["human", "animal", "human"]


def test_stretch_grid_matches_solv3r_sizes_and_maps_boxes_per_axis() -> None:
    """Solv3R rounds each side to a patch multiple without cropping (solv3r.images.model_size)."""
    from core.localize import box_to_grid, model_grid

    grid = model_grid(1920, 1080, 336, 14, stretch=True)
    assert (grid.out_w, grid.out_h, grid.left, grid.top) == (336, 196, 0, 0)  # round(13.5) = 14 patches
    x0, y0, x1, y1 = box_to_grid((960.0, 540.0, 1920.0, 1080.0), grid)
    assert (x0, x1) == pytest.approx((168.0, 336.0)) and (y0, y1) == pytest.approx((98.0, 196.0))

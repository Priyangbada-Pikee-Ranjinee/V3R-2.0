"""Rescue geometry: two-point scale, distances, clock directions, ground/raised, range; app adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.map_render import Pin, render
from app.rescue_view import RescueState
from app.state import LiveRun
from core import rescue_geo


def test_scale_from_two_points_saves_and_reloads(tmp_path: Path) -> None:
    scale = rescue_geo.scale_from_points((0.0, 0.0), (3.0, 4.0), 10.0)  # 5 units = 10 m
    assert scale.metres_per_unit == pytest.approx(2.0) and scale.label(2.5) == "5.0 m"
    rescue_geo.save_scale(tmp_path, scale, (0.0, 0.0), (3.0, 4.0), 10.0)
    assert rescue_geo.run_scale(tmp_path, "relative").metres_per_unit == pytest.approx(2.0)
    assert rescue_geo.run_scale(tmp_path, "m").source == "flight height"
    assert not rescue_geo.run_scale(tmp_path / "missing", "relative").known
    with pytest.raises(ValueError):
        rescue_geo.scale_from_points((1.0, 1.0), (1.0, 1.0), 5.0)


@pytest.mark.parametrize(
    ("x", "y", "clock"), [(0, 10, "12 o'clock"), (10, 0, "3 o'clock"), (0, -10, "6 o'clock"), (-10, 0, "9 o'clock"),
                          (7, 7, "2 o'clock"), (-7, 7, "11 o'clock")],
)  # fmt: skip
def test_clock_direction_relative_to_map_top(x: float, y: float, clock: str) -> None:
    assert rescue_geo.direction((0.0, 0.0), x, y) == clock


def test_ground_or_raised_and_range() -> None:
    metres = rescue_geo.Scale(1.0, "flight height")
    assert rescue_geo.where(0.3, 30.0, metres) == "ground" and rescue_geo.where(3.0, 30.0, metres) == "raised"
    assert rescue_geo.where(1.0, 0.0, rescue_geo.Scale(1.0, "none")) == "-"
    assert rescue_geo.in_range((0, 0), 30, 40, 60.0, metres) and not rescue_geo.in_range((0, 0), 30, 40, 40.0, metres)
    assert rescue_geo.in_range((0, 0), 300, 400, 10.0, rescue_geo.Scale(1.0, "none"))  # no metres: no filter


def test_app_rescue_state_columns_base_range_and_overlay(tmp_path: Path) -> None:
    live = LiveRun(units="relative")
    live.path.append(np.array([[0.0, 0.0, 20.0]], np.float32))
    state = RescueState()
    state.reset(tmp_path)
    assert state.add_pick(0.0, 0.0) is False and state.add_pick(0.0, 5.0) is True
    state.set_scale(10.0)  # 5 units = 10 m
    target: dict[str, object] = {"x": 0.0, "y": 10.0, "z": 0.2}
    assert state.columns(live, target) == ("20.0 m", "12 o'clock", "ground")
    state.base = (0.0, 10.0)
    assert state.columns(live, {"x": 5.0, "y": 10.0, "z": 3.0})[:2] == ("10.0 m", "3 o'clock")
    state.range_m = 15.0
    assert state.keep(live, Pin(1, "human", 5.0, 10.0)) and not state.keep(live, Pin(2, "human", 0.0, 0.0))
    assert state.between(live, {"x": 0.0, "y": 0.0}, {"x": 3.0, "y": 4.0}) == "10.0 m"
    empty = np.zeros((0, 3), np.float32)
    image, _ = render(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.uint8), empty, [], (300, 200),
                      overlay=state.overlay(live))  # fmt: skip
    assert image.shape == (200, 300, 3) and (image == 255).any()  # white base cross and range ring

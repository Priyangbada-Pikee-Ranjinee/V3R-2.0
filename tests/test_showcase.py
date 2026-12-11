"""Showcase: the dense Solv3R scene, Solv3R's browser viewer and the film with pins, from a synthetic bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("solv3r")
pytest.importorskip("scipy")
cv2 = pytest.importorskip("cv2")

from showcase import ShowcaseError, build_scene  # noqa: E402
from showcase.film import make_film  # noqa: E402
from tests.test_mesher import _bundle  # noqa: E402


def test_scene_viewer_and_film_in_the_level_frame(tmp_path: Path) -> None:
    run = _bundle(tmp_path)  # ground + red box at (0, 0) -> level frame: scale 2, shifted to (5, 0)
    (run / "targets").mkdir()
    (run / "targets" / "targets.csv").write_text(
        "target_id,category,label,confidence,x,y,z\n1,human,person,0.9,5.0,0.0,2.0\n", encoding="utf-8"
    )
    result = build_scene(run)
    assert result.points > 50_000 and result.frames == 8
    with np.load(result.npz) as data:
        points, colors = data["points"], data["colors"]
        assert data["c2w"].shape == (8, 4, 4)
    top = points[:, 2] > 1.5  # the box top at z = 1 -> 2 after the level scale
    assert np.allclose(points[top, :2].mean(axis=0), (5.0, 0.0), atol=0.6)
    assert (colors[top, 0] > 150).mean() > 0.8  # and it is red
    html = Path(result.viewer).read_text(encoding="utf-8")
    assert "solv3r/stage.js" in html and len(html) > 100_000
    film = make_film(run, seconds=0.5, fps=8, size=(320, 180))
    capture = cv2.VideoCapture(str(film))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 4


def test_clear_errors(tmp_path: Path) -> None:
    (tmp_path / "bundle").mkdir()
    with pytest.raises(ShowcaseError, match="at least 2 bundle frames"):
        build_scene(tmp_path)
    with pytest.raises(ShowcaseError, match="no dense scene"):
        make_film(tmp_path)

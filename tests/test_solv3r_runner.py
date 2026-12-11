"""Solv3R runner with the real Solv3R network (random weights): streaming contract and geometry.

Skipped when the solv3r package (and torch) are not installed. Random weights give arbitrary
geometry, so the tests check the contract: one shared frame, overlap frames answered identically,
points == unprojected depth, and the stretch grid matching the returned image size.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("solv3r")
cv2 = pytest.importorskip("cv2")

from core.localize import model_grid  # noqa: E402
from recon_server.solv3r_runner import Solv3RRunner, unproject  # noqa: E402


@pytest.fixture()
def runner(monkeypatch: pytest.MonkeyPatch) -> Solv3RRunner:
    from solv3r.model import Solv3R

    torch.manual_seed(0)
    monkeypatch.setattr(Solv3R, "from_pretrained", classmethod(lambda cls, checkpoint=None, device="cpu": cls().eval()))
    return Solv3RRunner("cpu", "", 168, "S4")


def _frames(folder: Path, count: int) -> list[str]:
    rng = np.random.default_rng(1)
    paths = []
    for index in range(count):
        path = folder / f"frame_{index:06d}.jpg"
        cv2.imwrite(str(path), (rng.random((360, 640, 3)) * 255).astype(np.uint8))
        paths.append(str(path))
    return paths


def test_windows_share_one_frame_and_overlap_frames_repeat_exactly(runner: Solv3RRunner, tmp_path: Path) -> None:
    paths = _frames(tmp_path, 9)
    first, second, third = (
        runner.reconstruct(paths[0:4]),
        runner.reconstruct(paths[2:6]),
        runner.reconstruct(paths[5:9]),
    )
    grid = model_grid(640, 360, 168, 14, stretch=True)
    assert first["points"].shape == (4, grid.out_h, grid.out_w, 3) and str(first["grid"]) == "stretch"
    assert first["colors"].shape == (4, grid.out_h, grid.out_w, 3) and first["K"].shape == (4, 3, 3)
    assert np.allclose(first["c2w"][0], np.eye(4)[:3], atol=1e-5)  # frame 0 defines the world
    for a, b in ((first, 2), (first, 3)):
        assert np.array_equal(a["points"][b], second["points"][b - 2])
    assert np.array_equal(second["c2w"][3], third["c2w"][0])
    pose = np.vstack([third["c2w"][1], [0, 0, 0, 1]])
    assert np.allclose(
        unproject(third["depth"][1], pose, third["K"][1].astype(np.float64)), third["points"][1], atol=1e-4
    )


def test_short_first_window_lowers_the_anchors_and_selftest_resets(runner: Solv3RRunner, tmp_path: Path) -> None:
    paths = _frames(tmp_path, 5)
    out = runner.reconstruct(paths[0:3])  # S4 wants 4 anchors; the first window only has 3
    assert out["points"].shape[0] == 3
    assert runner.warm_up(paths) > 0.0
    assert runner.reconstruct(paths[0:3])["points"].shape[0] == 3  # a fresh stream after the self-test


def test_directml_safe_view_tokens_match_the_original() -> None:
    """The patched view_tokens (no zero-size tensors, for DirectML) returns exactly the original values."""
    from solv3r.network.network import Solv3RNetwork

    from recon_server.compat import install_solv3r_directml_patch

    assert install_solv3r_directml_patch()
    original = Solv3RNetwork.view_tokens._v3r_original  # type: ignore[attr-defined]
    torch.manual_seed(3)
    net = Solv3RNetwork()
    with torch.no_grad():
        net.camera_token.normal_()
        net.register_token.normal_()
        expected = {(s, r): original(net, s, r) for s in (1, 2, 5) for r in (True, False)}
        for (s, r), value in expected.items():
            assert torch.equal(net.view_tokens(s, r), value), (s, r)

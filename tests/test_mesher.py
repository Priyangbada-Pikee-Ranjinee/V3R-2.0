"""Mesher: a synthetic RGB-D bundle (ground + one box, nadir cameras) becomes a coloured mesh in the level frame."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")
cv2 = pytest.importorskip("cv2")

from mesher import MeshError, MeshOptions, build_mesh  # noqa: E402
from mesher.build import choose_voxel, load_bundle  # noqa: E402

HEIGHT = 10.0
BOX = (-1.0, 1.0, -1.0, 1.0, 1.0)  # x0, x1, y0, y1, top


def _intrinsics(width: int, height: int) -> np.ndarray:
    return np.array([[0.8 * width, 0, width / 2], [0, 0.8 * width, height / 2], [0, 0, 1.0]])


def _render(cx: float, cy: float, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Nadir pinhole render of the ground (checkerboard) and the box top (red): colour and z-depth."""
    K = _intrinsics(width, height)
    v, u = np.mgrid[0:height, 0:width].astype(np.float64)
    dx, dy = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    x0, x1, y0, y1, top = BOX
    xt, yt = cx + dx * (HEIGHT - top), cy - dy * (HEIGHT - top)
    on_box = (xt >= x0) & (xt <= x1) & (yt >= y0) & (yt <= y1)
    depth = np.where(on_box, HEIGHT - top, HEIGHT)
    xg, yg = cx + dx * HEIGHT, cy - dy * HEIGHT
    checker = ((np.floor(xg) + np.floor(yg)) % 2 == 0)[..., None]
    ground = np.where(checker, np.array([40, 160, 40]), np.array([200, 200, 200]))
    color = np.where(on_box[..., None], np.array([220, 20, 20]), ground).astype(np.uint8)
    return color, depth.astype(np.float32)


def _bundle(root: Path, frames: int = 8, with_level: bool = True) -> Path:
    folder = root / "bundle"
    folder.mkdir(parents=True)
    width, height = 112, 84
    for i in range(frames):
        cx, cy = -3.0 + 6.0 * i / (frames - 1), 0.4 * np.sin(i)
        color, depth = _render(cx, cy, width, height)
        full, _ = _render(cx, cy, width * 2, height * 2)
        keyframe = root / f"key_{i:02d}.jpg"
        cv2.imwrite(str(keyframe), cv2.cvtColor(full, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 98])
        c2w = np.eye(4)
        c2w[:3, :3] = np.diag([1.0, -1.0, -1.0])
        c2w[:3, 3] = (cx, cy, HEIGHT)
        np.savez_compressed(
            folder / f"{i:05d}.npz",
            color=color,
            depth=depth,
            extrinsic=c2w.astype(np.float32),
            K=_intrinsics(width, height).astype(np.float32),
            conf=np.ones_like(depth),
            frame_index=np.array(i),
            t_s=np.array(float(i)),
            keyframe=np.array(str(keyframe)),
        )
    if with_level:
        level = {
            "scale": 2.0,
            "rotation": np.eye(3).tolist(),
            "translation": [5.0, 0.0, 0.0],
            "units": "m",
            "flight_height": 20.0,
        }
        (folder / "level.json").write_text(json.dumps(level), encoding="utf-8")
    return root


def test_mesh_has_the_box_in_red_and_lands_in_the_level_frame(tmp_path: Path) -> None:
    run = _bundle(tmp_path)
    steps: list[tuple[str, int, int]] = []
    options = MeshOptions(voxel_ratio=0.01, face_budget=50_000, conf_quantile=0.0)
    result = build_mesh(run, options, progress=lambda *step: steps.append(step))
    assert result.faces > 1000 and result.faces <= 50_000
    fused = [s for s in steps if s[0].startswith("fusing")]
    assert fused[-1][1] == fused[-1][2] == len(list((run / "bundle").glob("*.npz")))  # every frame is counted
    assert steps[-1][0].startswith("finding obstacles")
    mesh = o3d.io.read_triangle_mesh(result.ply)
    vertices, colors = (
        np.asarray(mesh.vertices),
        np.asarray(mesh.colors if hasattr(mesh, "colors") else mesh.vertex_colors),
    )
    colors = np.asarray(mesh.vertex_colors)
    assert colors.shape == vertices.shape
    top = vertices[:, 2] > 1.5  # box top at z=1 -> 2 after the level scale
    assert top.any(), "the box should stand out of the ground"
    box_centre = vertices[top, :2].mean(axis=0)
    assert np.allclose(box_centre, (5.0, 0.0), atol=0.5)  # level translation (5, 0) applied
    red = (colors[top, 0] > 0.6) & (colors[top, 1] < 0.35)
    assert red.mean() > 0.7, f"box top should be red, got {red.mean():.2f}"
    ground = np.abs(vertices[:, 2]) < 0.2
    assert ground.mean() > 0.5
    assert (
        Path(result.preview).is_file() and json.loads((run / "mesh" / "mesh.json").read_text())["faces"] == result.faces
    )


def test_voxel_grows_on_long_flights_and_errors_are_clear(tmp_path: Path) -> None:
    run = _bundle(tmp_path / "a", frames=4, with_level=False)
    frames = load_bundle(run / "bundle")
    assert choose_voxel(frames, 0.01) >= 0.01 * HEIGHT
    for f in frames:
        f["extrinsic"] = f["extrinsic"].copy()
    frames[-1]["extrinsic"][0, 3] = 1e5
    assert choose_voxel(frames, 0.01) > 0.4  # a 1e5-wide flight: the voxel grows to keep the cell cap
    oblique = [dict(f, depth=f["depth"].copy()) for f in load_bundle(run / "bundle")]
    for frame in oblique:  # the top third of every image sees a far horizon (500x farther than the ground)
        frame["depth"][: frame["depth"].shape[0] // 3] = 5000.0
    assert choose_voxel(oblique, 0.01) < 1.0  # the horizon is beyond the far limit, so it does not blow up the grid
    empty = tmp_path / "b"
    (empty / "bundle").mkdir(parents=True)
    with pytest.raises(MeshError, match="at least 2 bundle frames"):
        build_mesh(empty)


def test_heightmap_marks_the_box_as_an_obstacle_and_the_ground_as_free(tmp_path: Path) -> None:
    """The 1 m box (2 units after the level scale, flight height 20) stands out; open ground stays free."""
    run = _bundle(tmp_path)
    build_mesh(run, MeshOptions(voxel_ratio=0.01, face_budget=50_000, conf_quantile=0.0))
    with np.load(run / "mesh" / "heightmap.npz") as grid:
        origin, cell, obstacle = grid["origin"], float(grid["cell"]), grid["obstacle"]
        row, col = (np.array([0.0, 0.0]) + (5.0, 0.0) - origin)[::-1] / cell  # box centre (5, 0) in the level frame
        assert obstacle[int(row), int(col)]
        far_row, far_col = (np.array([5.0, 0.0]) + (6.0, 0.0) - origin)[::-1] / cell  # 6 units right: ground
        assert not obstacle[int(far_row), int(far_col)]
        assert 0.0 < obstacle.mean() < 0.3

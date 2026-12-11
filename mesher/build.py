"""TSDF fusion -> marching cubes -> clean-up -> QEM decimation -> full-res colours -> level frame.

Reads run/bundle/*.npz (written by worker/bundle_writer.py, V3RSEMG layout) and writes
run/mesh/mesh.ply (vertex colours), mesh.glb, mesh.npz (what the Blender add-on loads),
heightmap.npz (ground and obstacles, mesher/obstacles.py), preview.png and mesh.json.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mesher.texture import TextureInfo, View, project_colors

_MAX_SURFACE_CELLS = 4_000_000  # bounds the TSDF on long flights (voxel grows instead)


class MeshError(RuntimeError):
    """Raised when a run has no usable bundle or the fusion produces no surface."""


@dataclass(frozen=True)
class MeshOptions:
    """Mesher knobs (defaults match the worker settings)."""

    voxel_ratio: float = 0.01
    face_budget: int = 200_000
    conf_quantile: float = 0.3
    max_angle_deg: float = 80.0
    depth_tolerance: float = 0.05
    full_res: bool = True


@dataclass(frozen=True)
class MeshResult:
    """What the mesher wrote and how big the mesh is."""

    ply: str
    glb: str
    preview: str
    faces: int
    vertices: int
    frames: int
    voxel: float
    seconds: float
    unassigned_faces: int


Progress = Callable[[str, int, int], None]  # (stage text, done, total)


def build_mesh(
    run_folder: str | Path, options: MeshOptions | None = None, progress: Progress | None = None
) -> MeshResult:
    """Build the textured mesh of a run; raises MeshError when it cannot. progress gets every step."""
    options = options or MeshOptions()
    tell: Progress = progress or (lambda _stage, _done, _total: None)
    try:
        import open3d as o3d
    except ImportError as exc:
        raise MeshError("open3d is not installed (run 1_SETUP.bat)") from exc
    start = time.perf_counter()
    run = Path(run_folder)
    tell("reading the depth frames", 0, 1)
    frames = load_bundle(run / "bundle")
    voxel = choose_voxel(frames, options.voxel_ratio)
    mesh = _fuse(o3d, frames, voxel, options.conf_quantile, tell)
    tell("cleaning and simplifying the surface", 0, 1)
    mesh = _clean(mesh, options.face_budget)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if len(faces) == 0:
        raise MeshError("the TSDF produced no surface (too few frames or depth?)")
    tell(f"colouring {len(faces)} faces from the full-size frames", 0, 1)
    colors, info = project_colors(
        vertices, faces, _views(frames, options.full_res), options.max_angle_deg, options.depth_tolerance
    )
    vertices = _to_level(vertices, run / "bundle" / "level.json")
    out = run / "mesh"
    out.mkdir(parents=True, exist_ok=True)
    tell("saving the mesh files", 0, 1)
    result = _write(o3d, out, vertices, faces, colors, info, voxel, len(frames), time.perf_counter() - start)
    try:
        from mesher.obstacles import build_heightmap

        tell("finding obstacles (height map)", 0, 1)
        grids = build_heightmap(vertices, run / "bundle" / "level.json", out / "heightmap.npz")
        _note(out / "mesh.json", obstacle_fraction=float(grids["obstacle"][grids["known"]].mean()))
    except (ImportError, ValueError, MemoryError) as exc:  # the mesh is still useful without obstacles
        _note(out / "mesh.json", obstacles_error=str(exc))
    return result


def _note(path: Path, **extra: object) -> None:
    """Add fields to mesh.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, **extra}, indent=1), encoding="utf-8")


def load_bundle(folder: Path) -> list[dict[str, np.ndarray]]:
    """Return the bundle frames in order (each a dict of arrays); raises MeshError if none."""
    paths = sorted(p for p in folder.glob("*.npz") if not p.name.endswith(".partial.npz"))
    if len(paths) < 2:
        raise MeshError(f"need at least 2 bundle frames in {folder}, found {len(paths)} (use the Solv3R engine)")
    frames = []
    for path in paths:
        with np.load(path) as data:
            frames.append({key: data[key] for key in data.files})
    return frames


_FAR_FACTOR = 3.0  # depth beyond 3 x the frame's median (far hills, horizon, sky) is not meshed


def depth_limit(depth: NDArray) -> float:
    """Return the farthest depth worth meshing in a frame: 3 x its median valid depth."""
    valid = depth[np.isfinite(depth) & (depth > 0)]
    return float(_FAR_FACTOR * np.median(valid)) if valid.size else 0.0


def choose_voxel(frames: list[dict[str, np.ndarray]], ratio: float) -> float:
    """Return the TSDF voxel: ratio x median depth, enlarged so the meshed area stays under the cell cap.

    The area is measured from the points that will really be fused (depth within the far limit),
    so oblique footage with a distant horizon gets a coarser voxel instead of running out of memory.
    """
    depths = np.concatenate([f["depth"][np.isfinite(f["depth"]) & (f["depth"] > 0)].ravel() for f in frames])
    if depths.size == 0:
        raise MeshError("the bundle has no valid depth")
    median = float(np.median(depths))
    sample = np.vstack([_sample_points(f) for f in frames])
    if len(sample) < 3:
        return ratio * median
    lo, hi = np.percentile(sample, 1, axis=0), np.percentile(sample, 99, axis=0)
    spans = np.sort(hi - lo)
    footprint = max(float(spans[-1] * spans[-2]), 1e-12)
    return max(ratio * median, float(np.sqrt(footprint / _MAX_SURFACE_CELLS)))


def _sample_points(frame: dict[str, np.ndarray], stride: int = 8) -> NDArray[np.float64]:
    """Return a sparse set of the frame's world points that the TSDF will fuse."""
    depth = frame["depth"][::stride, ::stride].astype(np.float64)
    limit = depth_limit(frame["depth"])
    v, u = np.mgrid[0 : frame["depth"].shape[0] : stride, 0 : frame["depth"].shape[1] : stride].astype(np.float64)
    keep = np.isfinite(depth) & (depth > 0) & (depth <= limit)
    K, c2w = frame["K"].astype(np.float64), frame["extrinsic"].astype(np.float64)
    x = (u[keep] - K[0, 2]) / K[0, 0] * depth[keep]
    y = (v[keep] - K[1, 2]) / K[1, 1] * depth[keep]
    camera = np.stack([x, y, depth[keep]], 1)
    return camera @ c2w[:3, :3].T + c2w[:3, 3]


def _fuse(o3d: Any, frames: list[dict[str, np.ndarray]], voxel: float, conf_quantile: float, tell: Progress) -> Any:
    """Integrate every frame's confident depth into a CPU voxel-block TSDF and extract its mesh.

    Uses Open3D's tensor VoxelBlockGrid: the legacy ScalableTSDFVolume returns no triangles in
    Open3D 0.20 (checked in tests/test_mesher.py).
    """
    core = o3d.core
    device = core.Device("CPU:0")
    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"),
        attr_dtypes=(core.float32, core.float32),
        attr_channels=((1), (1)),
        voxel_size=float(voxel),
        block_resolution=8,
        block_count=50_000,
        device=device,
    )
    for index, frame in enumerate(frames):
        tell("fusing depth frames into 3D", index, len(frames))
        depth = _clean_depth(frame["depth"], frame["conf"], conf_quantile)
        if not (depth > 0).any():
            continue
        depth_max = float(np.percentile(depth[depth > 0], 99) * 1.5)
        image = o3d.t.geometry.Image(core.Tensor(np.ascontiguousarray(depth)))
        intrinsic = core.Tensor(frame["K"].astype(np.float64))
        extrinsic = core.Tensor(np.linalg.inv(frame["extrinsic"].astype(np.float64)))
        blocks = grid.compute_unique_block_coordinates(image, intrinsic, extrinsic, 1.0, depth_max, 4.0)
        grid.integrate(blocks, image, intrinsic, extrinsic, 1.0, depth_max, 4.0)
    tell("fusing depth frames into 3D", len(frames), len(frames))
    tell("extracting the surface", 0, 1)
    return grid.extract_triangle_mesh(weight_threshold=1.0).to_legacy()


def _clean_depth(depth: NDArray, conf: NDArray, quantile: float) -> NDArray[np.float32]:
    """Zero out far, unconfident and depth-edge pixels (flying pixels between foreground and background)."""
    valid = np.isfinite(depth) & (depth > 0) & (depth <= depth_limit(depth))
    out = np.where(valid, depth, 0.0).astype(np.float32)
    gy, gx = np.gradient(out)  # edges of the depth itself, before any confidence holes are cut
    edge = valid & (np.hypot(gx, gy) > 0.05 * np.maximum(out, 1e-6))
    if quantile > 0:
        out[conf < np.quantile(conf[valid], quantile)] = 0.0
    out[edge] = 0.0
    return out


def _clean(mesh: Any, face_budget: int) -> Any:
    """Drop degenerate bits and small floating pieces, then decimate to the face budget."""
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        return mesh
    clusters, counts, _ = mesh.cluster_connected_triangles()
    clusters, counts = np.asarray(clusters), np.asarray(counts)
    small = counts[clusters] < max(50, 0.01 * counts.max())
    mesh.remove_triangles_by_mask(small)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > face_budget:
        mesh = mesh.simplify_quadric_decimation(int(face_budget))
    mesh.compute_vertex_normals()
    return mesh


def _views(frames: list[dict[str, np.ndarray]], full_res: bool) -> list[View]:
    """Return one View per frame, with the full-res keyframe and intrinsics scaled to it when available."""
    views = []
    for frame in frames:
        image, K = frame["color"], frame["K"].astype(np.float64)
        keyframe = str(frame["keyframe"]) if "keyframe" in frame else ""
        if full_res and keyframe and Path(keyframe).is_file():
            import cv2

            loaded = cv2.imread(keyframe)
            if loaded is not None:
                full = cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB)
                sx, sy = full.shape[1] / image.shape[1], full.shape[0] / image.shape[0]
                K = K.copy()
                K[0, :] *= sx
                K[1, :] *= sy
                image = full
        views.append(View(image, frame["extrinsic"].astype(np.float64), K, frame["depth"], frame["conf"]))
    return views


def _to_level(vertices: NDArray, level_json: Path) -> NDArray[np.float64]:
    """Move vertices from the map frame into the run's level frame (identity if no level.json)."""
    if not level_json.is_file():
        return vertices
    data = json.loads(level_json.read_text(encoding="utf-8"))
    rotation, translation = np.array(data["rotation"], dtype=float), np.array(data["translation"], dtype=float)
    return float(data["scale"]) * vertices @ rotation.T + translation


def _write(
    o3d: Any,
    out: Path,
    vertices: NDArray,
    faces: NDArray,
    colors: NDArray,
    info: TextureInfo,
    voxel: float,
    frames: int,
    seconds: float,
) -> MeshResult:
    """Write mesh.ply, mesh.glb, preview.png and mesh.json; return the result."""
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(faces.astype(np.int32)),
    )
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    mesh.compute_vertex_normals()
    ply, glb, preview = out / "mesh.ply", out / "mesh.glb", out / "preview.png"
    o3d.io.write_triangle_mesh(str(ply), mesh, write_ascii=False, compressed=False, write_vertex_colors=True)
    try:
        o3d.io.write_triangle_mesh(str(glb), mesh)
    except (RuntimeError, OSError):
        glb.unlink(missing_ok=True)
    np.savez(out / "mesh.npz", vertices=vertices.astype(np.float32), faces=faces.astype(np.int32), colors=colors)
    _preview(vertices, faces, colors, preview)
    result = MeshResult(
        str(ply),
        str(glb) if glb.is_file() else "",
        str(preview),
        len(faces),
        len(vertices),
        frames,
        voxel,
        round(seconds, 2),
        info.unassigned,
    )
    (out / "mesh.json").write_text(
        json.dumps({**asdict(result), "mean_incidence": info.mean_incidence, "views": info.views}, indent=1),
        encoding="utf-8",
    )
    return result


def _preview(vertices: NDArray, faces: NDArray, colors: NDArray, path: Path, size: int = 1000) -> None:
    """Save a top-down render of the coloured mesh (faces painted low to high) as a quick look."""
    import cv2

    lo, hi = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
    scale = (size - 1) / max(float((hi - lo).max()), 1e-9)
    pixels = np.stack(((vertices[:, 0] - lo[0]) * scale, (hi[1] - vertices[:, 1]) * scale), axis=1)
    height, width = int(pixels[:, 1].max()) + 1, int(pixels[:, 0].max()) + 1
    image = np.full((height, width, 3), 24, np.uint8)
    face_colors = colors[faces].mean(axis=1)[:, ::-1]
    corners = np.round(pixels[faces] * 4).astype(np.int32)  # 2 fractional bits for smooth edges
    for face in np.argsort(vertices[faces, 2].mean(axis=1)):
        cv2.fillConvexPoly(image, corners[face], face_colors[face].tolist(), lineType=cv2.LINE_AA, shift=2)
    cv2.imwrite(str(path), image)

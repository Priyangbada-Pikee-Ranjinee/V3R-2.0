"""Dense scene and Solv3R browser viewer from a run's bundle (level frame, so the rescue pins line up)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

MAX_APP_POINTS = 600_000  # scene.npz for the app's 3D tab and Blender stays light


class ShowcaseError(RuntimeError):
    """Raised when a run has no usable bundle or Solv3R's viewer code is missing."""


@dataclass(frozen=True)
class StreamLike:
    """The fields of solv3r.streaming.StreamResult that the viewer and the export read."""

    c2w: NDArray[np.float64]
    c2w_exit: NDArray[np.float64]
    intrinsics: NDArray[np.float64]
    depth: NDArray[np.float32]
    depth_conf: NDArray[np.float32]


@dataclass(frozen=True)
class SceneResult:
    """What build_scene wrote."""

    ply: str
    npz: str
    viewer: str
    points: int
    frames: int


def build_scene(
    run_folder: str | Path, viewer: bool = True, progress: Callable[[str, int, int], None] | None = None
) -> SceneResult:
    """Write run/solv3r/scene.ply, scene.npz and (optionally) viewer.html; raise ShowcaseError if impossible."""
    try:
        import torch
        from solv3r.export import write_ply
        from solv3r.viewer import save_stream_viewer
        from solv3r.viewer.pack import stream_export
    except ImportError as exc:
        raise ShowcaseError(f"Solv3R is not installed here: {exc} (run UPDATE_SOLV3R.bat)") from exc
    tell = progress or (lambda _stage, _done, _total: None)
    run = Path(run_folder)
    tell("reading the depth frames", 0, 1)
    frames = _load(run / "bundle")
    stream, images, times = _stream(frames, run / "bundle" / "level.json")
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    tell(f"merging {len(frames)} frames into dense 3D points", 0, 1)
    xyz, rgb = stream_export(tensor, stream, keep=1.0, sky=False)
    out = run / "solv3r"
    out.mkdir(parents=True, exist_ok=True)
    ply, npz, html = out / "scene.ply", out / "scene.npz", out / "viewer.html"
    write_ply(str(ply), xyz, rgb)
    step = max(1, len(xyz) // MAX_APP_POINTS)
    np.savez_compressed(
        npz, points=xyz[::step].astype(np.float32), colors=rgb[::step], cameras=stream.c2w[:, :3, 3].astype(np.float32),
        c2w=stream.c2w.astype(np.float32),
    )  # fmt: skip
    if viewer:
        tell("writing the browser 3D viewer", 0, 1)
        labels = [f"{t:.0f} s" for t in times]
        save_stream_viewer(str(html), tensor, stream, labels=labels, title=f"V3R · {run.name}", horizon=3.0)
    _note(out / "scene.json", points=int(len(xyz)), frames=len(frames))
    return SceneResult(str(ply), str(npz), str(html) if viewer else "", int(len(xyz)), len(frames))


def _load(folder: Path) -> list[dict[str, Any]]:
    """Return the bundle frames (V3RSEMG layout) in order."""
    paths = sorted(p for p in folder.glob("*.npz") if not p.name.endswith(".partial.npz"))
    if len(paths) < 2:
        raise ShowcaseError(f"need at least 2 bundle frames in {folder} (map a video with the Solv3R engine)")
    frames = []
    for path in paths:
        with np.load(path) as data:
            frames.append({key: data[key] for key in data.files})
    return frames


def _stream(frames: list[dict[str, Any]], level_json: Path) -> tuple[StreamLike, NDArray[np.uint8], list[float]]:
    """Return the cameras and depths moved into the level frame, the colour images and the frame times."""
    scale, rotation, translation = 1.0, np.eye(3), np.zeros(3)
    if level_json.is_file():
        data = json.loads(level_json.read_text(encoding="utf-8"))
        scale, rotation = float(data["scale"]), np.array(data["rotation"], dtype=float)
        translation = np.array(data["translation"], dtype=float)
    poses = []
    for frame in frames:
        c2w = np.eye(4)
        c2w[:3, :3] = rotation @ frame["extrinsic"][:3, :3].astype(np.float64)
        c2w[:3, 3] = scale * rotation @ frame["extrinsic"][:3, 3].astype(np.float64) + translation
        poses.append(c2w)
    c2w_all = np.stack(poses)
    depth = np.stack([f["depth"] * scale for f in frames]).astype(np.float32)
    stream = StreamLike(
        c2w_all, c2w_all.copy(), np.stack([f["K"] for f in frames]).astype(np.float64), depth,
        np.stack([f["conf"] for f in frames]).astype(np.float32),
    )  # fmt: skip
    images = np.stack([f["color"] for f in frames]).astype(np.uint8)
    times = [float(f["t_s"]) if "t_s" in f else float(i) for i, f in enumerate(frames)]
    return stream, images, times


def _note(path: Path, **fields: object) -> None:
    """Write (merge) a small JSON summary."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    path.write_text(json.dumps({**data, **fields}, indent=1), encoding="utf-8")

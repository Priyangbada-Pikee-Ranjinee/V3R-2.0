"""Solv3R (ubc-vision/solv3r) streaming inference on DirectML (AMD), CUDA or CPU.

Solv3R answers every frame as it arrives, in the world frame of the first frame, so the worker's
windows all come back in ONE shared frame (their overlap alignment collapses to identity). The
runner is stateful: frames are pushed once, in order, and a later window that repeats overlap
frames gets the stored answers back. It keeps the reconstruct() contract of DvltRunner and adds
per-frame depth and intrinsics, which the mesher needs. Images are resized to multiples of the
14-pixel patch WITHOUT cropping (grid "stretch").
"""

from __future__ import annotations

import time
import warnings
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from recon_server.compat import install_solv3r_directml_patch
from recon_server.dvlt_runner import RunnerError

PATCH_SIZE = 14
_KEEP_ANSWERS = 64  # answered frames kept for windows that repeat them as overlap


class Solv3RRunner:
    """Loads Solv3R once and streams frames through one StreamingSolver for the whole run."""

    def __init__(self, device_name: str, checkpoint: str, image_size: int, preset: str) -> None:
        """Load the model onto the device; raises RunnerError with an install hint on failure."""
        if image_size % PATCH_SIZE:
            raise RunnerError(f"image size {image_size} must be a multiple of {PATCH_SIZE}")
        try:
            import torch
            from solv3r.model import Solv3R
            from solv3r.streaming import PRESETS
        except ImportError as exc:
            raise RunnerError(f"Solv3R is not installed in this environment: {exc} (run 1_SETUP.bat)") from exc
        install_solv3r_directml_patch()
        if preset not in PRESETS:
            raise RunnerError(f"unknown Solv3R preset {preset!r}; use one of {sorted(PRESETS)}")
        self._torch = torch
        self.device = _device(device_name)
        self.device_label = f"solv3r-{preset}:{device_name}:{self.device}"
        self.image_size, self.preset = image_size, preset
        try:
            self._model = Solv3R.from_pretrained(checkpoint or None, device=self.device)
        except (OSError, ValueError, RuntimeError) as exc:
            raise RunnerError(f"cannot load Solv3R weights {checkpoint!r}: {exc}") from exc
        self._solver: object = None
        self._size: tuple[int, int] | None = None
        self._pushed: dict[str, int] = {}
        self._answers: OrderedDict[int, dict[str, NDArray]] = OrderedDict()
        self._waiting: dict[int, Any] = {}

    def reconstruct(self, frame_paths: list[str]) -> dict[str, NDArray]:
        """Return points, conf, c2w, colors, depth, K for these frames (all in the first frame's world)."""
        if not frame_paths:
            raise ValueError("empty window")
        if self._solver is None:
            self._start(len(frame_paths))
        new = [path for path in frame_paths if path not in self._pushed]
        if new:
            self._push(new)
        missing = [path for path in frame_paths if self._pushed[path] not in self._answers]
        if missing:
            raise RunnerError(f"Solv3R has no answer yet for {len(missing)} frame(s); window too short for its anchors")
        answers = [self._answers[self._pushed[path]] for path in frame_paths]
        return _stack(answers, self.image_size)

    def warm_up(self, frame_paths: list[str]) -> float:
        """Stream these frames through a fresh solver and return the wall time in milliseconds."""
        self._reset()
        start = time.perf_counter()
        self.reconstruct(frame_paths)
        elapsed = (time.perf_counter() - start) * 1000.0
        self._reset()
        return elapsed

    def _reset(self) -> None:
        """Forget the stream (a new solver starts with the next window)."""
        self._solver, self._pushed, self._answers, self._waiting = None, {}, OrderedDict(), {}

    def _start(self, first_window: int) -> None:
        """Create the streaming solver; the anchors never exceed the first window's length."""
        from solv3r.streaming import PRESETS, StreamingSolver

        base = PRESETS[self.preset]
        config = replace(base, anchors=max(2, min(base.anchors, first_window)))
        self._solver = StreamingSolver(self._model, config, depth=True)

    def _push(self, paths: list[str]) -> None:
        """Push new frames in order and store every frame the solver answers."""
        from PIL import Image
        from solv3r.images import load_images, model_size

        solver = self._solver
        if self._size is None:
            with Image.open(Path(paths[0])) as first:
                width, height = first.size
            self._size = model_size(height, width, long_side=self.image_size)
        with warnings.catch_warnings():  # load_images compares against its own 504-px size and warns
            warnings.filterwarnings("ignore", message=".*stretched to.*")
            images = load_images(paths, size=self._size)
        for path, image in zip(paths, images, strict=True):
            index = solver.t + 1  # type: ignore[attr-defined]
            self._pushed[path] = index
            self._waiting[index] = image
            for frame in solver.push(image):  # type: ignore[attr-defined]
                self._store(frame)

    def _store(self, frame: int) -> None:
        """Copy one answered frame out of the solver (its depth and conf are dropped there afterwards)."""
        solver = self._solver
        image = self._waiting.pop(frame)
        c2w = np.eye(4)
        c2w[:3, :3] = solver.R[frame].cpu().numpy()  # type: ignore[attr-defined]
        c2w[:3, 3] = solver.C[frame].cpu().numpy()  # type: ignore[attr-defined]
        depth = solver.depths.pop(frame).astype(np.float32)  # type: ignore[attr-defined]
        conf = solver.confs.pop(frame).astype(np.float32)  # type: ignore[attr-defined]
        intrinsics = solver.K[frame].numpy().astype(np.float64)  # type: ignore[attr-defined]
        colors = (image.permute(1, 2, 0).clamp(0, 1) * 255.0).round().byte().numpy()
        self._answers[frame] = {
            "points": unproject(depth, c2w, intrinsics),
            "conf": conf,
            "c2w": c2w[:3, :4].astype(np.float32),
            "colors": colors,
            "depth": depth,
            "K": intrinsics.astype(np.float32),
        }
        while len(self._answers) > _KEEP_ANSWERS:
            self._answers.popitem(last=False)


def unproject(depth: NDArray, c2w: NDArray, intrinsics: NDArray) -> NDArray[np.float32]:
    """Return world points (H, W, 3) of a z-depth map (Solv3R's pixel convention: no half-pixel offset)."""
    height, width = depth.shape
    v, u = np.mgrid[0:height, 0:width].astype(np.float64)
    x = (u - intrinsics[0, 2]) / intrinsics[0, 0] * depth
    y = (v - intrinsics[1, 2]) / intrinsics[1, 1] * depth
    camera = np.stack([x, y, depth.astype(np.float64)], -1)
    world = camera @ c2w[:3, :3].T + c2w[:3, 3]
    return world.astype(np.float32)


def _stack(answers: list[dict[str, NDArray]], image_size: int) -> dict[str, NDArray]:
    """Stack per-frame answers into the window arrays the worker loads."""
    out = {key: np.stack([answer[key] for answer in answers]) for key in answers[0]}
    out["image_size"] = np.array(image_size)
    out["patch_size"] = np.array(PATCH_SIZE)
    out["grid"] = np.array("stretch")
    return out


def _device(name: str) -> object:
    """Return the torch device for 'directml', 'cuda' or 'cpu'."""
    import torch

    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RunnerError("CUDA requested but no NVIDIA GPU is available to torch")
        return torch.device("cuda")
    if name != "directml":
        raise RunnerError(f"unknown device: {name}")
    try:
        import torch_directml
    except ImportError as exc:
        raise RunnerError("torch-directml is not installed; run 1_SETUP.bat or set the device to CPU") from exc
    if torch_directml.device_count() < 1:
        raise RunnerError("torch-directml found no DirectX 12 GPU")
    return torch_directml.device()

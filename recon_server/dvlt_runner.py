"""Deja View (nv-tlabs/dvlt) inference on DirectML (RX 5700 XT) or CPU.

The transformer runs on the chosen device; pose recovery and unprojection (SVD-heavy, fp32)
run on the CPU, because DirectML covers the network's ops but not every linear-algebra op.
This is the only module in the repository that imports torch (docs/DECISIONS.md D-011).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from recon_server.compat import install_flex_attention_shim

PATCH_SIZE = 14


class RunnerError(RuntimeError):
    """Raised when the device, the dvlt package or the weights are not usable."""


class DvltRunner:
    """Loads Deja View once and reconstructs windows of frames."""

    def __init__(self, device_name: str, checkpoint: str, image_size: int, steps: int) -> None:
        """Load the model onto the device; raises RunnerError with an install hint on failure."""
        if image_size % PATCH_SIZE:
            raise RunnerError(f"image size {image_size} must be a multiple of {PATCH_SIZE}")
        install_flex_attention_shim()
        try:
            import torch
            from accelerate import PartialState
            from dvlt.model.dvlt.model import DVLT
        except ImportError as exc:
            raise RunnerError(
                f"Deja View is not installed in this environment: {exc} (run scripts/setup_windows.ps1)"
            ) from exc
        PartialState(cpu=True)  # dvlt's loader logs via accelerate, which needs its state initialised first
        self._torch = torch
        self.device = _device(device_name)
        self.device_label = f"{device_name}:{self.device}"
        self.image_size, self.steps = image_size, steps
        model = DVLT(img_size=image_size, inference_steps=steps)
        model.load_pretrained(checkpoint, strict=True)
        model.model.inference_steps = steps
        model.model.to(self.device).eval()
        self._model = model

    def reconstruct(self, frame_paths: list[str]) -> dict[str, NDArray]:
        """Return points (S,H,W,3), conf (S,H,W), c2w (S,3,4), colors (S,H,W,3) for one window."""
        from dvlt.common.constants import DataField, PredictionField
        from dvlt.util.preprocess import preprocess_images
        from PIL import Image

        torch = self._torch
        images = [Image.open(Path(p)).convert("RGB") for p in frame_paths]
        batch_cpu = preprocess_images(images, self.image_size, PATCH_SIZE, torch.device("cpu"))
        pixels = batch_cpu[DataField.IMAGES]
        with torch.no_grad():
            raw = self._model.model({DataField.IMAGES: pixels.to(self.device)})
            raw_cpu = {key: _to_cpu(value, torch) for key, value in raw.items()}
            preds = self._model._postprocess_predictions({DataField.IMAGES: pixels}, raw_cpu)
        cameras = preds[PredictionField.CAMERAS][0]
        colors = (pixels[0].permute(0, 2, 3, 1).clamp(0, 1) * 255.0).round().to(torch.uint8)
        return {
            "points": preds[PredictionField.WORLD_POINTS][0].float().numpy().astype(np.float32),
            "conf": preds[PredictionField.DEPTHS_CONF][0].float().numpy().astype(np.float32),
            "c2w": cameras.camera_to_worlds.float().numpy().astype(np.float32),
            "colors": colors.numpy(),
            "image_size": np.array(self.image_size),
            "patch_size": np.array(PATCH_SIZE),
        }

    def warm_up(self, frame_paths: list[str]) -> float:
        """Run one window and return its wall time in milliseconds (used by --selftest)."""
        start = time.perf_counter()
        self.reconstruct(frame_paths)
        return (time.perf_counter() - start) * 1000.0


def _device(name: str) -> object:
    """Return the torch device for 'directml' or 'cpu'."""
    import torch

    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name != "directml":
        raise RunnerError(f"unknown or unavailable Deja View device: {name}")
    try:
        import torch_directml
    except ImportError as exc:
        raise RunnerError(
            "torch-directml is not installed; run scripts/setup_windows.ps1 or set device to cpu"
        ) from exc
    if torch_directml.device_count() < 1:
        raise RunnerError("torch-directml found no DirectX 12 GPU")
    return torch_directml.device()


def _to_cpu(value: object, torch: object) -> object:
    """Return tensors moved to CPU as fp32; other values unchanged (recursing into lists)."""
    if isinstance(value, torch.Tensor):  # type: ignore[attr-defined]
        return value.detach().to("cpu").float()
    if isinstance(value, (list, tuple)):
        return type(value)(_to_cpu(item, torch) for item in value)
    return value

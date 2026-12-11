"""Image panels: the live camera view (latest frame with detection boxes) and the target photo preview.

The camera view reads the newest boxed keyframe the worker writes to <run>/detect/, so it needs
no extra messages from the worker. This module does NOT run detection.
"""

from __future__ import annotations

import base64
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

_BACKGROUND = (25, 20, 15)


def fit_image(image: NDArray[np.uint8], width: int, height: int) -> NDArray[np.uint8]:
    """Return the image scaled to fit width x height, centred on a dark background (aspect kept)."""
    canvas = np.full((max(height, 1), max(width, 1), 3), _BACKGROUND, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    top, left = (height - new_h) // 2, (width - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def to_photo(image: NDArray[np.uint8]) -> tk.PhotoImage:
    """Return a Tk image for a BGR array."""
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("could not encode image")
    return tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode("ascii"), format="png")


class ImagePanel:
    """A label that shows one picture scaled to its size, with a caption line."""

    def __init__(self, parent: tk.Misc, empty_text: str, bg: str) -> None:
        """Create the panel showing empty_text until an image is set."""
        self.label = tk.Label(parent, bg="#0f1419", fg="#8b98a8", text=empty_text, bd=0, highlightthickness=0)
        self.label.pack(fill="both", expand=True, padx=1, pady=(0, 1))
        self.caption = tk.Label(parent, bg=bg, fg="#8b98a8", anchor="w", font=("Segoe UI", 8))
        self.caption.pack(fill="x", padx=10, pady=(0, 4))
        self.path: Path | None = None
        self._photo: tk.PhotoImage | None = None
        self.label.bind("<Configure>", lambda _e: self.redraw())

    def show(self, path: Path, caption: str = "") -> None:
        """Show the image file at path (ignored if unreadable)."""
        self.path = path
        self.caption.config(text=caption)
        self.redraw()

    def redraw(self) -> None:
        """Rescale the current image to the panel size."""
        if self.path is None:
            return
        raw = cv2.imread(str(self.path))
        if raw is None:
            return
        image = np.asarray(raw, dtype=np.uint8)
        width, height = max(self.label.winfo_width(), 80), max(self.label.winfo_height(), 60)
        self._photo = to_photo(fit_image(image, width, height))
        self.label.config(image=self._photo, text="")


def newest_boxed_frame(run_folder: Path | None) -> Path | None:
    """Return the newest boxed keyframe of a run, or None when there is none yet."""
    if run_folder is None:
        return None
    frames = sorted((run_folder / "detect").glob("frame_*.jpg"))
    return frames[-1] if frames else None

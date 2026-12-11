"""Play the run's video in the CAMERA VIEW tab, with the AI's detection boxes drawn on it.

Play / Pause, a time slider and Live (back to the newest keyframe). Boxes come from the run's
detect/detections.csv: every detection within half a second of the shown frame is drawn in its
category colour with its target id. OpenCV reads the video; frames are shown at up to 15 fps.
"""

from __future__ import annotations

import csv
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from numpy.typing import NDArray

from app.image_panel import fit_image, to_photo
from app.map_render import CATEGORY_BGR

_SHOW_FPS = 15.0
_BOX_WINDOW_S = 0.5


def load_boxes(run_folder: Path | None) -> list[tuple[float, str, str, tuple[float, float, float, float]]]:
    """Return (t_s, category, label text, box) of every detection of a run (empty before any)."""
    path = run_folder / "detect" / "detections.csv" if run_folder else None
    if path is None or not path.is_file():
        return []
    boxes = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            tid = f" {row['target_id']}" if row.get("target_id") else ""
            text = f"{row['category']}{tid} {float(row['confidence']):.0%}"
            box = (float(row["x0"]), float(row["y0"]), float(row["x1"]), float(row["y1"]))
            boxes.append((float(row["t_s"]), row["category"], text, box))
    return boxes


def draw_boxes(image: NDArray[np.uint8], boxes: list, t_s: float) -> NDArray[np.uint8]:
    """Draw the detections near time t_s on a video frame."""
    for when, category, text, (x0, y0, x1, y1) in boxes:
        if abs(when - t_s) > _BOX_WINDOW_S:
            continue
        colour = CATEGORY_BGR.get(category, (200, 200, 200))
        cv2.rectangle(image, (int(x0), int(y0)), (int(x1), int(y1)), colour, 3, cv2.LINE_AA)
        cv2.putText(image, text, (int(x0), max(18, int(y0) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2,
                    cv2.LINE_AA)  # fmt: skip
    return image


class VideoPlayer:
    """Controls + playback into an existing image label (the camera panel's)."""

    def __init__(self, head: tk.Frame, target: tk.Label, caption: tk.Label, button: Callable[..., tk.Button]) -> None:
        """Build Play/Pause, slider, time and Live controls in head; frames go to target."""
        self.target, self.caption = target, caption
        self.capture: cv2.VideoCapture | None = None
        self.video: Path | None = None
        self.boxes: list = []
        self.playing = False
        self.fps, self.frames, self.position = 30.0, 1, 0
        self.play_button = button(head, "▶  Play", self.toggle)
        self.play_button.pack(side="left", padx=(0, 6))
        self.time_var = tk.DoubleVar(value=0.0)
        self.slider = ttk.Scale(head, from_=0.0, to=1.0, variable=self.time_var, command=self._seek, length=360)
        self.slider.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.clock = tk.Label(head, text="0:00 / 0:00", bg=head["bg"], fg="#8aa0c6", font=("Segoe UI", 9))
        self.clock.pack(side="left", padx=(0, 8))
        button(head, "Live", self.stop).pack(side="left")

    @property
    def active(self) -> bool:
        """True while a recording is shown (playing or paused), so the live keyframe view waits."""
        return self.capture is not None

    def open(self, video: Path, run_folder: Path | None) -> bool:
        """Open a video file and the run's boxes; return False when the video cannot be read."""
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            return False
        self.close()
        self.capture, self.video, self.boxes = capture, video, load_boxes(run_folder)
        self.fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.frames = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        self.slider.configure(to=self.frames / self.fps)
        self.position = 0
        return True

    def toggle(self) -> None:
        """Play or pause."""
        if self.capture is None:
            return
        self.playing = not self.playing
        self.play_button.configure(text="❚❚  Pause" if self.playing else "▶  Play")
        if self.playing:
            self._tick()

    def stop(self) -> None:
        """Back to the live keyframe view."""
        self.close()
        self.caption.configure(text="live: newest keyframe with AI boxes")

    def close(self) -> None:
        """Release the video."""
        self.playing = False
        self.play_button.configure(text="▶  Play")
        if self.capture is not None:
            self.capture.release()
        self.capture = None

    def _seek(self, value: str) -> None:
        if self.capture is None:
            return
        self.position = int(float(value) * self.fps)
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.position)
        self._show_next()

    def _tick(self) -> None:
        if not self.playing or self.capture is None:
            return
        skip = max(1, int(round(self.fps / _SHOW_FPS)))
        for _ in range(skip - 1):
            self.capture.grab()
        self.position += skip - 1
        if not self._show_next():
            self.toggle()
            return
        self.target.after(int(1000 / _SHOW_FPS), self._tick)

    def _show_next(self) -> bool:
        assert self.capture is not None
        ok, frame = self.capture.read()
        if not ok:
            return False
        self.position += 1
        t_s = self.position / self.fps
        image = draw_boxes(np.asarray(frame, dtype=np.uint8), self.boxes, t_s)
        width, height = max(self.target.winfo_width(), 80), max(self.target.winfo_height(), 60)
        self._photo = to_photo(fit_image(image, width, height))
        self.target.configure(image=self._photo, text="")
        self.time_var.set(t_s)
        total = self.frames / self.fps
        self.clock.configure(text=f"{int(t_s // 60)}:{int(t_s % 60):02d} / {int(total // 60)}:{int(total % 60):02d}")
        self.caption.configure(text=f"recording: {self.video.name if self.video else ''}   (boxes = AI detections)")
        return True

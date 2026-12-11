"""Video file and live stream readers (OpenCV/FFmpeg) plus a bounded stream probe.

A file is read as fast as the pipeline asks, skipping undecoded frames with grab(). A stream
is read on a background thread into a drop-oldest queue so the newest frame is always used.
This module does NOT pick keyframes, run models or import bpy.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


class SourceError(RuntimeError):
    """Raised when a video file or stream cannot be opened or stops delivering frames."""


@dataclass(frozen=True, eq=False)
class VideoFrame:
    """One decoded BGR frame with its index and timestamp in seconds."""

    index: int
    t_s: float
    image: NDArray[np.uint8]


class FileSource:
    """Sequential reader for a video file; timestamps come from the container frame rate."""

    is_live = False

    def __init__(self, path: str) -> None:
        """Open the file, raising SourceError when it cannot be decoded or has no frame rate."""
        self._capture = cv2.VideoCapture(path)
        if not self._capture.isOpened():
            raise SourceError(f"cannot open video file: {path}")
        fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0:
            raise SourceError(f"video reports no frame rate: {path}")
        self.fps = fps
        self._next_index = 0
        self.dropped = 0

    def read(self, min_t_s: float) -> VideoFrame | None:
        """Return the first frame at or after min_t_s, or None at end of file."""
        while (self._next_index / self.fps) < min_t_s:
            if not self._capture.grab():
                return None
            self._next_index += 1
        ok, image = self._capture.read()
        if not ok:
            return None
        frame = VideoFrame(self._next_index, self._next_index / self.fps, np.asarray(image, dtype=np.uint8))
        self._next_index += 1
        return frame

    def close(self) -> None:
        """Release the decoder."""
        self._capture.release()


class StreamSource:
    """Live stream reader: a thread keeps the newest frames; older ones are dropped and counted."""

    is_live = True

    def __init__(self, url: str, queue_len: int, lost_timeout_s: float) -> None:
        """Open the stream and start the reader thread, raising SourceError on failure."""
        self._capture = cv2.VideoCapture(url)
        if not self._capture.isOpened():
            raise SourceError(f"cannot open stream: {url}")
        self._frames: deque[VideoFrame] = deque(maxlen=queue_len)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._lost_timeout_s = lost_timeout_s
        self._start = time.monotonic()
        self._last_frame_time = self._start
        self.dropped = 0
        self._thread = threading.Thread(target=self._pump, name="v3r-stream", daemon=True)
        self._thread.start()

    def read(self, min_t_s: float) -> VideoFrame | None:
        """Return the newest frame at or after min_t_s, waiting up to the lost timeout."""
        while not self._stop.is_set():
            with self._lock:
                while self._frames and self._frames[0].t_s < min_t_s:
                    self._frames.popleft()
                if self._frames:
                    return self._frames.pop()
            if time.monotonic() - self._last_frame_time > self._lost_timeout_s:
                raise SourceError(f"stream lost: no frame for {self._lost_timeout_s:.1f} s")
            time.sleep(0.01)
        return None

    def close(self) -> None:
        """Stop the reader thread and release the stream."""
        self._stop.set()
        self._thread.join(timeout=self._lost_timeout_s)
        self._capture.release()

    def _pump(self) -> None:
        """Read frames until stopped; a full queue drops its oldest frame."""
        index = 0
        while not self._stop.is_set():
            ok, image = self._capture.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.monotonic()
            with self._lock:
                if len(self._frames) == self._frames.maxlen:
                    self.dropped += 1
                self._frames.append(VideoFrame(index, now - self._start, np.asarray(image, dtype=np.uint8)))
                self._last_frame_time = now
            index += 1


def probe_stream(url: str, timeout_s: float) -> tuple[bool, str]:
    """Return (ok, message) after trying to open the stream and decode one frame in time."""
    timeout_ms = int(timeout_s * 1000)
    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms]
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
    try:
        if not capture.isOpened():
            return False, "could not open stream"
        ok, image = capture.read()
        if not ok or image is None:
            return False, "opened but no frame decoded"
        height, width = image.shape[:2]
        return True, f"connected: {width}x{height}"
    finally:
        capture.release()

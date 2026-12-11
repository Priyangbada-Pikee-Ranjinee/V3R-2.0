"""The worker's output channel to Blender and its atomic mesh/point-cloud file writers.

stdout is reserved for JSON message lines: protected_stdout() moves the real stdout aside and
points file descriptor 1 at stderr, so a library that prints cannot corrupt the protocol.
Files are written to a temporary name and renamed, so Blender never reads a half-written file.
This module does NOT decide what to publish.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import IO

import numpy as np
from numpy.typing import NDArray

from core.dataclasses import Message


class Channel:
    """Thread-safe writer of one JSON message per line."""

    def __init__(self, stream: IO[str]) -> None:
        """Wrap a text stream that Blender (or a terminal) reads."""
        self._stream = stream
        self._lock = threading.Lock()

    def send(self, message: Message) -> None:
        """Write one message line and flush it immediately."""
        with self._lock:
            self._stream.write(message.to_line() + "\n")
            self._stream.flush()


def protected_stdout() -> IO[str]:
    """Return a stream on the original stdout and redirect fd 1 and sys.stdout to stderr."""
    sys.stdout.flush()
    original = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(original, "w", encoding="utf-8", buffering=1)


def write_npz_atomic(path: Path, **arrays: NDArray) -> Path:
    """Write arrays to path via a temporary file and an atomic rename; return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial.npz")
    np.savez(temporary, **arrays)  # type: ignore[arg-type]
    os.replace(temporary, path)
    return path


def write_ply(path: Path, points: NDArray[np.float32], colors: NDArray[np.uint8]) -> Path:
    """Write a binary little-endian PLY point cloud with RGB colours; return the path."""
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    record = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)])
    rows = np.empty(len(points), dtype=record)
    rows["xyz"], rows["rgb"] = points, colors
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(rows.tobytes())
    return path

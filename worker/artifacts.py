"""Run-folder writers for the live pipeline: keyframe JPEGs, detection crops and the CSV tables.

Every stage writes a machine-readable row and a human-viewable file (plan section 5). Paths
come only from core.debugio.RunFolder. This module does NOT decide keyframes or place targets.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from core.debugio import (
    DETECTION_COLUMNS,
    KEYFRAME_COLUMNS,
    TARGET_COLUMNS,
    WINDOW_COLUMNS,
    CsvAppender,
    RunFolder,
)
from core.targets import Target
from worker.detector import Detection
from worker.records import PlacedDetection, RescueDetection

_CROP_MARGIN = 0.25  # fraction of the box size added on each side of a target snapshot (display only)
_JPEG_QUALITY = 95  # keyframes feed Deja View, so keep compression artefacts low
_BOX_COLOUR = (0, 0, 255)


class RunArtifacts:
    """Owns the CSV appenders of one run and writes its image artefacts."""

    def __init__(self, run: RunFolder, write_debug_images: bool) -> None:
        """Open the CSV tables of a freshly created run folder."""
        self.run = run
        self.write_debug_images = write_debug_images
        self.keyframes = CsvAppender(run.skipped_csv(), KEYFRAME_COLUMNS)
        self.detections = CsvAppender(run.detections_csv(), DETECTION_COLUMNS)
        self.windows = CsvAppender(run.windows_csv(), WINDOW_COLUMNS)

    def save_keyframe(self, frame_index: int, image: NDArray[np.uint8]) -> Path:
        """Write the keyframe JPEG that Deja View will read and return its path."""
        path = self.run.keyframe_jpg(frame_index)
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
        return path

    def save_crop(self, frame_index: int, number: int, image: NDArray[np.uint8], detection: Detection) -> Path:
        """Write a snapshot of one detection with some surrounding context and return its path."""
        x0, y0, x1, y1 = detection.box
        mx, my = (x1 - x0) * _CROP_MARGIN, (y1 - y0) * _CROP_MARGIN
        height, width = image.shape[:2]
        c0, r0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
        c1, r1 = int(min(width, x1 + mx)), int(min(height, y1 + my))
        path = self.run.target_snapshot(frame_index, number)
        cv2.imwrite(str(path), image[r0 : max(r0 + 1, r1), c0 : max(c0 + 1, c1)])
        return path

    def save_boxes(self, frame_index: int, image: NDArray[np.uint8], found: Iterable[RescueDetection]) -> None:
        """Write the keyframe with labelled boxes when debug images are enabled."""
        if not self.write_debug_images:
            return
        canvas = image.copy()
        for rescue in found:
            x0, y0, x1, y1 = (int(v) for v in rescue.detection.box)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), _BOX_COLOUR, 2)
            text = f"{rescue.category}:{rescue.detection.label} {rescue.detection.confidence:.2f}"
            cv2.putText(canvas, text, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _BOX_COLOUR, 1)
        cv2.imwrite(str(self.run.detect_jpg(frame_index)), canvas)

    def log_detection(self, placed: PlacedDetection, window: int) -> None:
        """Append one detections.csv row; unplaced detections keep empty 3D columns."""
        det = placed.rescue.detection
        position = placed.position if placed.position is not None else ("", "", "")
        target_id = placed.target.target_id if placed.target is not None else ""
        self.detections.append_row(
            [
                placed.keyframe.frame_index,
                f"{placed.keyframe.t_s:.3f}",
                placed.rescue.category,
                det.label,
                f"{det.confidence:.3f}",
                *(f"{v:.1f}" for v in det.box),
                window,
                int(placed.position is not None),
                *position,
                f"{placed.extent:.3f}",
                target_id,
            ]
        )

    def write_targets(self, targets: Iterable[Target]) -> Path:
        """Write the final targets.csv table and return its path."""
        table = CsvAppender(self.run.targets_csv(), TARGET_COLUMNS)
        for t in targets:
            table.append_row(
                [
                    t.target_id,
                    t.category,
                    t.label,
                    f"{t.confidence:.3f}",
                    f"{t.x:.3f}",
                    f"{t.y:.3f}",
                    f"{t.z:.3f}",
                    f"{t.extent:.3f}",
                    t.sightings,
                    f"{t.first_t_s:.3f}",
                    f"{t.last_t_s:.3f}",
                    t.snapshot,
                ]
            )
        table.close()
        return self.run.targets_csv()

    def close(self) -> None:
        """Close every CSV table."""
        for table in (self.keyframes, self.detections, self.windows):
            table.close()

"""YOLO object detection with ONNX Runtime on DirectML (RX 5700 XT) or the CPU reference path.

Supports Ultralytics exports of YOLOv8 / YOLO11 / YOLO-World ((1, 4+nc, N) raw boxes, NMS done
here) and YOLOv10 end-to-end exports ((1, N, 6)). Class names come from the model's metadata.
This module does NOT map labels to rescue categories, place boxes in 3D or import torch.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

_LETTERBOX_GREY = 114


class DetectorError(RuntimeError):
    """Raised when the detector model, its output format or the compute backend is unusable."""


@dataclass(frozen=True)
class Detection:
    """One detected object: label, confidence and box (x0, y0, x1, y1) in source pixels."""

    label: str
    confidence: float
    box: tuple[float, float, float, float]


def make_session(model_path: Path, backend: str) -> ort.InferenceSession:
    """Return an ONNX Runtime session on the requested backend, never silently on another."""
    if backend == "ncnn_vulkan":
        raise NotImplementedError("TODO(V3R-113): ncnn Vulkan backend is not implemented")
    provider = {"directml": "DmlExecutionProvider", "cpu_reference": "CPUExecutionProvider"}.get(backend)
    if provider is None:
        raise DetectorError(f"unknown compute backend: {backend}")
    if provider not in ort.get_available_providers():
        raise DetectorError(
            f"{provider} not available; install onnxruntime-directml (have {ort.get_available_providers()})"
        )
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(model_path), sess_options=options, providers=[provider])


def model_class_names(session: ort.InferenceSession) -> list[str]:
    """Return class names stored by Ultralytics in the model metadata, in class-id order."""
    raw = session.get_modelmeta().custom_metadata_map.get("names")
    if raw is None:
        raise DetectorError("model metadata has no 'names'; export with Ultralytics or add names")
    try:
        names = json.loads(raw)
    except json.JSONDecodeError:
        names = ast.literal_eval(raw)
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=int)]
    return [str(name) for name in names]


class YoloDetector:
    """Letterbox, run and decode one YOLO ONNX model."""

    def __init__(self, session: ort.InferenceSession, input_size: int, conf: float, iou: float) -> None:
        """Wrap a session; a fixed model input size overrides input_size."""
        self.session = session
        self.names = model_class_names(session)
        model_input = session.get_inputs()[0]
        fixed = model_input.shape[-1]
        self.input_size = fixed if isinstance(fixed, int) else input_size
        self.input_name = model_input.name
        self.conf, self.iou = conf, iou

    def detect(self, image_bgr: NDArray[np.uint8]) -> list[Detection]:
        """Return detections above the confidence threshold after NMS, in source pixels."""
        tensor, ratio, pad = letterbox(image_bgr, self.input_size)
        output = np.asarray(self.session.run(None, {self.input_name: tensor})[0])
        boxes, scores, class_ids = self._decode(output)
        keep = scores >= self.conf
        boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
        if len(boxes) and not self._is_end_to_end(output):
            xywh = np.column_stack((boxes[:, :2], boxes[:, 2:] - boxes[:, :2])).tolist()
            chosen = cv2.dnn.NMSBoxesBatched(xywh, scores.tolist(), class_ids.tolist(), self.conf, self.iou)
            index = np.asarray(chosen, dtype=int).reshape(-1)
            boxes, scores, class_ids = boxes[index], scores[index], class_ids[index]
        height, width = image_bgr.shape[:2]
        return [
            self._to_source(b, float(s), int(c), ratio, pad, width, height)
            for b, s, c in zip(boxes, scores, class_ids, strict=True)
        ]

    def _is_end_to_end(self, output: NDArray[np.float32]) -> bool:
        """Return True for (1, N, 6) NMS-free outputs (YOLOv10 style)."""
        return output.ndim == 3 and output.shape[2] == 6 and output.shape[1] != 4 + len(self.names)

    def _decode(self, output: NDArray[np.float32]) -> tuple[NDArray, NDArray, NDArray]:
        """Return xyxy boxes, scores and class ids in letterboxed input pixels."""
        if self._is_end_to_end(output):
            rows = output[0]
            return rows[:, :4], rows[:, 4], rows[:, 5].astype(int)
        channels = 4 + len(self.names)
        if output.ndim != 3 or channels not in output.shape[1:]:
            raise DetectorError(f"unsupported detector output shape {output.shape} for {len(self.names)} classes")
        rows = output[0].T if output.shape[1] == channels else output[0]
        cx, cy, w, h = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        class_scores = rows[:, 4:]
        boxes = np.column_stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        return boxes, class_scores.max(axis=1), class_scores.argmax(axis=1)

    def _to_source(
        self, box: NDArray, score: float, class_id: int, ratio: float, pad: tuple[int, int], width: int, height: int
    ) -> Detection:
        """Return one detection with the letterbox undone and the box clipped to the frame."""
        x0, y0, x1, y1 = ((box - np.array([pad[0], pad[1], pad[0], pad[1]])) / ratio).tolist()
        clipped = (max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1))
        return Detection(self.names[class_id], score, clipped)


def letterbox(image_bgr: NDArray[np.uint8], size: int) -> tuple[NDArray[np.float32], float, tuple[int, int]]:
    """Return the NCHW RGB float tensor, the resize ratio and the (left, top) padding."""
    height, width = image_bgr.shape[:2]
    ratio = min(size / height, size / width)
    new_w, new_h = int(round(width * ratio)), int(round(height * ratio))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), _LETTERBOX_GREY, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[None], ratio, (left, top)


def load_class_map(path: Path) -> dict[str, str]:
    """Return the label -> rescue category mapping from a class-map JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = data.get("labels")
    if not isinstance(labels, dict):
        raise DetectorError(f"class map {path} has no 'labels' object")
    return {str(key).lower(): str(value) for key, value in labels.items()}

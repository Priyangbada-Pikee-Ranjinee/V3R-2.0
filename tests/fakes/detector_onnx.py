"""Build small but real ONNX detectors for tests (Ultralytics output layouts, names metadata).

colour_blob_detector: a genuine graph that scores 16x16 cells by "redness" (person) and
"blueness" (dog) and emits (1, 4+2, N) YOLOv8-layout boxes, so ONNX Runtime, letterboxing,
decoding and NMS all run for real. constant_end_to_end: a fixed (1, N, 6) YOLOv10-layout output.
Test-only (rule R1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_CELL = 16


def _save(graph: onnx.GraphProto, names: str, path: Path) -> Path:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    entry = model.metadata_props.add()
    entry.key, entry.value = "names", names
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def colour_blob_detector(path: Path, size: int = 640) -> Path:
    """Write a detector that finds red (person) and blue (dog) cells and return its path."""
    cells = size // _CELL
    count = cells * cells
    centres = (np.arange(cells, dtype=np.float32) + 0.5) * _CELL
    cy, cx = np.meshgrid(centres, centres, indexing="ij")
    boxes = np.stack((cx.ravel(), cy.ravel(), np.full(count, 2.0 * _CELL), np.full(count, 2.0 * _CELL)))
    inits = [
        numpy_helper.from_array(boxes[None].astype(np.float32), "boxes"),
        numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), "ones3"),
        numpy_helper.from_array(np.array([1, 2, count], dtype=np.int64), "shape"),
        numpy_helper.from_array(_tie_break(cells), "tie"),
    ]
    nodes = [
        helper.make_node("Split", ["images", "ones3"], ["r", "g", "b"], axis=1),
        helper.make_node("Max", ["g", "b"], ["gb"]),
        helper.make_node("Max", ["g", "r"], ["gr"]),
        helper.make_node("Sub", ["r", "gb"], ["red"]),
        helper.make_node("Sub", ["b", "gr"], ["blue"]),
        helper.make_node("Concat", ["red", "blue"], ["rb"], axis=1),
        helper.make_node("AveragePool", ["rb"], ["pooled"], kernel_shape=[_CELL, _CELL], strides=[_CELL, _CELL]),
        helper.make_node("Add", ["pooled", "tie"], ["raw"]),
        helper.make_node("MaxPool", ["raw"], ["peak"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]),
        helper.make_node("Equal", ["raw", "peak"], ["is_peak"]),
        helper.make_node("Cast", ["is_peak"], ["peak_mask"], to=TensorProto.FLOAT),
        helper.make_node("Relu", ["raw"], ["positive"]),
        helper.make_node("Mul", ["positive", "peak_mask"], ["scores4d"]),
        helper.make_node("Reshape", ["scores4d", "shape"], ["scores"]),
        helper.make_node("Concat", ["boxes", "scores"], ["output0"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "colour_blobs",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, count])],
        inits,
    )
    return _save(graph, "{0: 'person', 1: 'dog'}", path)


def _tie_break(cells: int) -> np.ndarray:
    """Return tiny distinct per-cell offsets so plateaus of equal scores have one peak."""
    offsets = np.arange(2 * cells * cells, dtype=np.float32).reshape(1, 2, cells, cells)
    return offsets * np.float32(1e-7)


def constant_end_to_end(path: Path, rows: np.ndarray, size: int = 640) -> Path:
    """Write a model that ignores its input and outputs rows (N, 6) as (1, N, 6)."""
    const = numpy_helper.from_array(rows[None].astype(np.float32), "rows")
    nodes = [
        helper.make_node("ReduceSum", ["images"], ["total"], keepdims=0),
        helper.make_node("Mul", ["total", "zero"], ["nothing"]),
        helper.make_node("Add", ["rows", "nothing"], ["output0"]),
    ]
    zero = numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero")
    graph = helper.make_graph(
        nodes,
        "constant_e2e",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, rows.shape[0], 6])],
        [const, zero],
    )
    return _save(graph, "{0: 'person', 1: 'car', 2: 'cow'}", path)

"""Worker-to-Blender messages for the live Solv3R/Deja View + YOLO pipeline, and a type dispatcher.

This module does NOT touch files, Blender or the pipeline. It reuses the JSON-line envelope
of core/dataclasses.Message (D-002): one compact JSON object per line with a "type" tag.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import ClassVar

from core.dataclasses import (
    ErrorMessage,
    Message,
    MessageError,
    ObjectRemoveMessage,
    ObjectUpsertMessage,
    OriginMessage,
    StatusMessage,
    TerrainMessage,
)


@dataclass(frozen=True)
class PipelineStatusMessage(Message):
    """Periodic live-pipeline status shown in the Blender panel."""

    message_type: ClassVar[str] = "pipeline_status"
    state: str
    frames_read: int
    keyframes: int
    windows_done: int
    windows_rejected: int
    keyframes_dropped: int
    targets: int
    units: str
    text: str


@dataclass(frozen=True)
class CloudMessage(Message):
    """One aligned point-cloud chunk (npz with points, colors, camera centres) for one window."""

    message_type: ClassVar[str] = "cloud"
    window: int
    file: str
    points: int
    units: str


@dataclass(frozen=True)
class TargetUpsertMessage(Message):
    """A new or updated rescue target (human, animal, tree, vehicle, boat) placed in 3D."""

    message_type: ClassVar[str] = "target_upsert"
    target_id: int
    category: str
    label: str
    confidence: float
    x: float
    y: float
    z: float
    extent: float
    sightings: int
    first_t_s: float
    last_t_s: float
    snapshot: str


@dataclass(frozen=True)
class MeshMessage(Message):
    """The run's textured mesh (PLY with vertex colours, level frame) is ready."""

    message_type: ClassVar[str] = "mesh"
    file: str
    faces: int
    units: str


@dataclass(frozen=True)
class ShowcaseMessage(Message):
    """The run's dense Solv3R scene (scene.npz) and browser viewer (viewer.html) are ready."""

    message_type: ClassVar[str] = "showcase"
    scene: str
    viewer: str
    points: int


_ALL_TYPES: tuple[type[Message], ...] = (
    StatusMessage,
    OriginMessage,
    TerrainMessage,
    ObjectUpsertMessage,
    ObjectRemoveMessage,
    ErrorMessage,
    PipelineStatusMessage,
    CloudMessage,
    TargetUpsertMessage,
    MeshMessage,
    ShowcaseMessage,
)


def parse_message(text: str) -> Message:
    """Return the typed message for one JSON line, raising MessageError on unknown types."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MessageError(f"invalid JSON line: {text!r}") from exc
    kind = data.get("type") if isinstance(data, dict) else None
    for cls in _ALL_TYPES:
        if cls.message_type == kind:
            return cls.from_line(text)
    raise MessageError(f"unknown message type: {kind!r}")

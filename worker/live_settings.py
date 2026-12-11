"""Typed view of the validated settings the live worker uses (rule R5: no bare dicts across modules).

This module does NOT define defaults or ranges; core/settings.py owns them. It only copies the
validated values into a frozen dataclass so every stage reads typed attributes.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from core import settings as registry


@dataclass(frozen=True)
class LiveSettings:
    """Every setting the live Deja View + YOLO worker reads."""

    keyframe_interval_s: float
    min_sharpness: float
    window_frames: int
    window_overlap: int
    recon_backend: str
    solv3r_preset: str
    solv3r_checkpoint: str
    build_mesh: str
    mesh_voxel_ratio: float
    mesh_face_budget: int
    dvlt_image_size: int
    dvlt_steps: int
    dvlt_device: str
    dvlt_checkpoint: str
    detector_input_size: int
    detector_conf: float
    detector_iou: float
    detector_tiles: int
    flight_altitude_m: float
    cloud_conf_quantile: float
    cloud_points_per_frame: int
    align_sample_points: int
    align_trim_fraction: float
    align_max_error_ratio: float
    ground_keep_fraction: float
    locate_inner_fraction: float
    target_merge_ratio: float
    max_backlog_keyframes: int
    recon_start_timeout_s: float
    compute_backend: str
    debug_artifacts: str
    stop_timeout_s: float
    queue_len: int
    lost_timeout_s: float


def load_live_settings(overrides: dict[str, object] | None) -> tuple[LiveSettings, dict[str, object]]:
    """Return the typed settings and the full validated snapshot, raising SettingsError on bad input."""
    values = registry.validate(overrides)
    names = [info.name for info in fields(LiveSettings)]
    live = LiveSettings(**{name: values[name] for name in names})  # type: ignore[arg-type]
    if live.window_overlap >= live.window_frames:
        raise registry.SettingsError("window_overlap must be smaller than window_frames")
    return live, values

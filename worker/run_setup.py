"""Small run-setup helpers: open the source, build the recon command, fingerprint the input.

This module does NOT run the pipeline; it only turns the config and settings into objects.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from core.debugio import input_fingerprint
from worker.config import WorkerConfig
from worker.live_settings import LiveSettings
from worker.source import FileSource, StreamSource


def open_source(config: WorkerConfig, live: LiveSettings) -> FileSource | StreamSource:
    """Return the opened file or stream source of the run."""
    if config.source_kind == "file":
        return FileSource(config.source)
    return StreamSource(config.source, live.queue_len, live.lost_timeout_s)


def recon_command(config: WorkerConfig, live: LiveSettings) -> list[str]:
    """Return the recon server command with the 3D-engine settings appended."""
    solv3r = live.recon_backend == "solv3r"
    options = {
        "--backend": live.recon_backend,
        "--device": live.dvlt_device,
        "--checkpoint": live.solv3r_checkpoint if solv3r else live.dvlt_checkpoint,
        "--image-size": str(live.dvlt_image_size),
        "--steps": str(live.dvlt_steps),
        "--preset": live.solv3r_preset,
    }
    return [*config.recon_command, *(part for pair in options.items() for part in pair)]


def fingerprint(config: WorkerConfig) -> str:
    """Return the input fingerprint used by the PNG gate and meta.json."""
    if config.source_kind == "file":
        return input_fingerprint(Path(config.source), None)
    return hashlib.sha256(config.source.encode("utf-8")).hexdigest()

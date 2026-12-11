"""Worker run configuration: the JSON file Blender (or the CLI) writes before starting a run.

This module does NOT validate setting values (core/settings.py does) or start anything.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASS_MAP = Path(__file__).with_name("rescue_classes.json")


class ConfigError(ValueError):
    """Raised when the run configuration is missing a field or points at a missing file."""


@dataclass(frozen=True)
class WorkerConfig:
    """Everything one run needs: source, output folder, model files and setting overrides."""

    source_kind: str
    source: str
    runs_root: Path
    run_id: str
    detector_model: Path
    class_map: Path
    recon_command: tuple[str, ...]
    settings: dict[str, object]


def default_recon_command() -> tuple[str, ...]:
    """Return the command that starts the Deja View server with the worker's interpreter."""
    return (sys.executable, "-m", "recon_server")


def load_config(path: Path) -> WorkerConfig:
    """Return the config stored in a JSON file, raising ConfigError on missing fields or files."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return config_from_dict(data)


def config_from_dict(data: dict[str, object]) -> WorkerConfig:
    """Return a WorkerConfig from a plain dict, raising ConfigError when it is incomplete."""
    missing = [key for key in ("source_kind", "source", "runs_root", "run_id", "detector_model") if not data.get(key)]
    if missing:
        raise ConfigError(f"config is missing: {', '.join(missing)}")
    kind = str(data["source_kind"])
    if kind not in ("file", "stream"):
        raise ConfigError(f"source_kind must be 'file' or 'stream', got {kind!r}")
    if kind == "file" and not Path(str(data["source"])).is_file():
        raise ConfigError(f"video file not found: {data['source']}")
    detector = Path(str(data["detector_model"]))
    if not detector.is_file():
        raise ConfigError(f"detector model not found: {detector} (run scripts/export_detector.py)")
    class_map = Path(str(data.get("class_map") or DEFAULT_CLASS_MAP))
    if not class_map.is_file():
        raise ConfigError(f"class map not found: {class_map}")
    command = data.get("recon_command") or default_recon_command()
    settings = data.get("settings") or {}
    if not isinstance(command, (list, tuple)) or not isinstance(settings, dict):
        raise ConfigError("recon_command must be a list and settings an object")
    return WorkerConfig(
        kind,
        str(data["source"]),
        Path(str(data["runs_root"])),
        str(data["run_id"]),
        detector,
        class_map,
        tuple(str(part) for part in command),
        dict(settings),
    )

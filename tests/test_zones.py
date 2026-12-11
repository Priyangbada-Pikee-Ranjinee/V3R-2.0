"""Import-zone rules (R1, R12 as amended by D-011), checked on every test run.

torch may only be imported inside recon_server/ (the Deja View process). bpy may only be
imported inside V3R/ (the Blender add-on). core/ and worker/ import neither.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_TORCH = re.compile(r"^\s*(import torch|from torch)", re.MULTILINE)
_BPY = re.compile(r"^\s*(import bpy|from bpy)", re.MULTILINE)


def _python_files(*folders: str) -> list[Path]:
    return [p for folder in folders for p in (REPO / folder).rglob("*.py")]


def test_torch_only_in_recon_server() -> None:
    """No module outside recon_server/ imports torch."""
    offenders = [p for p in _python_files("core", "worker", "V3R", "tests") if _TORCH.search(p.read_text("utf-8"))]
    assert offenders == []


def test_bpy_never_in_core_or_worker() -> None:
    """core/ and worker/ stay importable without Blender."""
    offenders = [p for p in _python_files("core", "worker", "recon_server") if _BPY.search(p.read_text("utf-8"))]
    assert offenders == []


def test_core_and_worker_files_stay_small() -> None:
    """Rule R3: every core/worker/recon_server file is at most 200 lines."""
    long_files = [
        (p.name, n)
        for p in _python_files("core", "worker", "recon_server")
        if (n := len(p.read_text("utf-8").splitlines())) > 200
    ]
    assert long_files == []

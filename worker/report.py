"""End-of-run report.md: yield, window timing, alignment quality and the rescue target table.

Numbers are computed from the run's own CSV files, so the report never states anything that
is not also in a table on disk. This module does NOT run the pipeline.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core import rescue_geo
from core.debugio import RunFolder
from core.targets import Target


@dataclass
class Counters:
    """Running counts for status lines and the report."""

    frames_read: int = 0
    keyframes: int = 0
    keyframes_blurry: int = 0
    keyframes_dropped: int = 0
    windows_done: int = 0
    windows_rejected: int = 0
    detections: int = 0
    detections_unplaced: int = 0


def write_report(
    run: RunFolder, counters: Counters, targets: list[Target], units: str, ending: str, mesh: str = ""
) -> Path:
    """Write report.md for the run and return its path (mesh: one line about the textured mesh)."""
    lines = [f"# V3R run {run.run_id}", "", f"Ending: **{ending}**. Units: **{units}**.", "", "## Yield", ""]
    lines += _table(("measure", "count"), [(name, value) for name, value in vars(counters).items()])
    lines += ["", "## 3D windows", ""] + _window_summary(run.windows_csv())
    if mesh:
        lines += ["", "## Textured mesh", "", mesh]
    lines += ["", f"## Rescue targets ({len(targets)})", "", "Distance and clock direction are from the launch point "
              "(12 o'clock = top of the map).", ""]  # fmt: skip
    scale = rescue_geo.run_scale(run.root, units)
    rows = [
        (
            t.target_id,
            t.category,
            t.label,
            f"{t.confidence:.2f}",
            scale.label(rescue_geo.distance((0.0, 0.0), t.x, t.y)),
            rescue_geo.direction((0.0, 0.0), t.x, t.y),
            f"{t.x:.2f}",
            f"{t.y:.2f}",
            f"{t.z:.2f}",
            t.sightings,
            f"{t.first_t_s:.1f}-{t.last_t_s:.1f}",
        )
        for t in targets
    ]
    header = ("id", "category", "label", "conf", "distance", "direction", "x", "y", "z", "sightings", "seen t (s)")
    lines += _table(header, rows)
    run.report_md().write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run.report_md()


def _window_summary(path: Path) -> list[str]:
    """Return report lines summarising windows.csv (latency mean/p95, alignment error)."""
    if not path.exists():
        return ["No windows were processed."]
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return ["No windows were processed."]
    recon = np.array([float(r["recon_ms"]) for r in rows if r["recon_ms"]])
    errors = np.array([float(r["align_rmse_ratio"]) for r in rows if r["align_rmse_ratio"] not in ("", "nan")])
    reasons = sorted({r["reason"] for r in rows if r["accepted"] == "0"})
    summary = [
        ("windows", str(len(rows))),
        ("accepted", str(sum(r["accepted"] == "1" for r in rows))),
        ("Deja View ms mean / p95", _mean_p95(recon)),
        ("alignment RMSE / depth mean / p95", _mean_p95(errors, digits=4)),
        ("rejection reasons", "; ".join(reasons) or "none"),
    ]
    return _table(("measure", "value"), summary)


def _mean_p95(values: np.ndarray, digits: int = 0) -> str:
    """Return 'mean / p95' for an array, or 'n/a' when it is empty."""
    if values.size == 0:
        return "n/a"
    return f"{values.mean():.{digits}f} / {np.percentile(values, 95):.{digits}f}"


def _table(header: tuple[str, ...], rows: Sequence[Sequence[object]]) -> list[str]:
    """Return a Markdown table as lines."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines

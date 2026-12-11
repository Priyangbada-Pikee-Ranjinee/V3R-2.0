"""Turn a helper's progress line into the short status text shown in the app and Blender.

The mesher and the showcase print {"event": "progress", "stage", "done", "total"} lines; this
module formats them as "Mesh 2/5 · fusing depth frames into 3D 7/13 [######----] 54% · 0:42".
This module does NOT run processes or touch the UI.
"""

from __future__ import annotations

import json

BAR_CELLS = 12


def parse(line: str) -> dict[str, object] | None:
    """Return the progress dict of a printed line, or None when the line is not progress."""
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        return None
    return reply if isinstance(reply, dict) and reply.get("event") == "progress" else None


def describe(progress: dict[str, object], elapsed_s: float, step: str = "") -> str:
    """Return the one-line status for a progress dict, with a bar when the stage has a count."""
    done, total = int(progress.get("done", 0)), max(int(progress.get("total", 1)), 1)  # type: ignore[call-overload]
    text = f"{step} · {progress.get('stage', '')}" if step else str(progress.get("stage", ""))
    if total > 1:
        fraction = min(done / total, 1.0)
        filled = int(round(fraction * BAR_CELLS))
        text += f" {done}/{total} [{'#' * filled}{'-' * (BAR_CELLS - filled)}] {fraction:.0%}"
    minutes, seconds = divmod(int(elapsed_s), 60)
    return f"{text} · {minutes}:{seconds:02d}"

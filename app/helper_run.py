"""Run a V3R helper (python -m mesher / showcase) from the app and show its progress live.

The helper prints {"event": "progress", ...} lines; each one becomes the status text through
on_progress (formatted by core.progress_text). When the helper ends, on_done gets its exit
code and every line it printed. Output is read on a thread; the UI is updated with root.after.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
import tkinter as tk
from collections.abc import Callable
from pathlib import Path

from core.progress_text import describe, parse

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0  # type: ignore[attr-defined]
_POLL_MS = 300


def run_helper(
    root: tk.Misc,
    commands: list[list[str]],
    cwd: Path,
    on_progress: Callable[[str], None],
    on_done: Callable[[int, list[str]], None],
    steps: list[str] | None = None,
) -> None:
    """Run the commands one after another (stopping at the first failure), reporting progress."""
    lines: list[str] = []
    state: dict[str, object] = {"code": None, "step": 0, "from": 0}
    started = time.monotonic()

    def work() -> None:
        code = 0
        for index, command in enumerate(commands):
            state["step"], state["from"] = index, len(lines)
            try:
                process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1, creationflags=_NO_WINDOW)  # fmt: skip
            except OSError as exc:
                lines.append(str(exc))
                code = 1
                break
            for text in process.stdout or []:
                lines.append(text)
            code = process.wait()
            if code != 0:
                break
        state["code"] = code

    def check() -> None:
        step = int(state["step"])  # type: ignore[call-overload]
        label = steps[step] if steps and step < len(steps) else ""
        mine = lines[int(state["from"]) :]  # type: ignore[call-overload]
        progress = next((p for p in map(parse, reversed(mine)) if p is not None), None)
        if progress is not None:
            on_progress(describe(progress, time.monotonic() - started, label))
        if state["code"] is None:
            root.after(_POLL_MS, check)
        else:
            on_done(int(state["code"]), lines)  # type: ignore[call-overload]

    threading.Thread(target=work, name="v3r-helper", daemon=True).start()
    root.after(_POLL_MS, check)


def last_error(lines: list[str]) -> str:
    """The most useful failure text: the last JSON error, else the tail of the output."""
    for text in reversed(lines):
        if '"error"' in text:
            return text.strip()[-240:]
    return "".join(lines).strip()[-240:]

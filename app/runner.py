"""Run the V3R worker from the desktop app: write the run config, start it, read its messages.

A reader thread queues stdout lines; the window polls the queue. The app never waits on the
worker, so the window stays responsive. This module does NOT draw anything.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import IO

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0  # type: ignore[attr-defined]


class RunController:
    """One worker run at a time."""

    def __init__(self, repo: Path, python: str) -> None:
        """Remember the repository folder and the interpreter of the V3R environment."""
        self.repo, self.python = repo, python
        self.run_folder: Path | None = None
        self._process: subprocess.Popen[str] | None = None
        self._log: IO[str] | None = None
        self._lines: queue.Queue[dict[str, object]] = queue.Queue()
        self._reader: threading.Thread | None = None

    def start(self, config: dict[str, object], runs: Path) -> Path:
        """Write the config, start the worker and return the run folder it will create."""
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        runs.mkdir(parents=True, exist_ok=True)
        config = {**config, "runs_root": str(runs), "run_id": run_id}
        config_path = runs / f"{run_id}.config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        self._log = (runs / f"{run_id}.stderr.log").open("a", encoding="utf-8")
        command = [self.python, "-m", "worker", "--config", str(config_path)]
        self._process = subprocess.Popen(
            command,
            cwd=self.repo,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=_NO_WINDOW,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self.run_folder = runs / run_id
        return self.run_folder

    def poll(self, limit: int = 200) -> list[dict[str, object]]:
        """Return up to limit waiting messages (never blocks)."""
        messages: list[dict[str, object]] = []
        while len(messages) < limit:
            try:
                messages.append(self._lines.get_nowait())
            except queue.Empty:
                break
        return messages

    def is_running(self) -> bool:
        """Return True while the worker runs or its output is still being read."""
        if self._process is None:
            return False
        alive = self._process.poll() is None or (self._reader is not None and self._reader.is_alive())
        return alive or not self._lines.empty()

    def exit_code(self) -> int | None:
        """Return the worker's exit code once it has finished."""
        return None if self._process is None else self._process.poll()

    def stop(self) -> None:
        """Ask the worker to stop; it writes its report and exits."""
        process = self._process
        if process is not None and process.poll() is None and process.stdin is not None:
            try:
                process.stdin.write("stop\n")
                process.stdin.flush()
            except OSError:
                process.kill()

    def kill(self) -> None:
        """End the worker immediately (window closed)."""
        if self._process is not None and self._process.poll() is None:
            self._process.kill()

    def _read(self) -> None:
        """Queue every JSON line the worker prints."""
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            text = line.strip()
            if not text:
                continue
            try:
                message = json.loads(text)
            except json.JSONDecodeError:
                message = {"type": "error", "code": "BadLine", "message": text[:200], "fatal": False}
            self._lines.put(message)
        if self._log is not None:
            self._log.flush()


def probe(python: str, repo: Path, url: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    """Return (ok, message) for a stream URL using the worker's probe command (blocking; run on a thread)."""
    try:
        done = subprocess.run(
            [python, "-m", "worker", "probe", "--url", url, "--timeout", str(timeout_s)],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=timeout_s * 3,
            creationflags=_NO_WINDOW,
        )
        reply = json.loads(done.stdout.strip().splitlines()[-1])
        return bool(reply.get("ok")), str(reply.get("message"))
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, IndexError) as exc:
        return False, f"check failed: {exc}"

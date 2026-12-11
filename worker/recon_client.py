"""Client for the Deja View reconstruction server process (recon_server package).

The server runs PyTorch (torch-directml) in its own process so its DirectML runtime never
shares a process with ONNX Runtime's. Requests and replies are JSON lines; a reader thread
fills a queue so the worker never blocks on the server. This module does NOT run models.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import IO


class ReconError(RuntimeError):
    """Raised when the reconstruction server fails to start, crashes or reports an error."""


class ReconClient:
    """Owns one recon_server subprocess and its reply queue."""

    def __init__(self, command: list[str], cwd: Path, log: IO[str]) -> None:
        """Start the server process; stderr goes to the run log."""
        try:
            self._process = subprocess.Popen(
                command,
                cwd=str(cwd),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except OSError as exc:
            raise ReconError(f"cannot start recon server {command}: {exc}") from exc
        self._replies: queue.Queue[dict[str, object]] = queue.Queue()
        self._reader = threading.Thread(target=self._read_replies, name="v3r-recon-reader", daemon=True)
        self._reader.start()

    def wait_ready(self, timeout_s: float, should_stop: threading.Event) -> dict[str, object] | None:
        """Return the server's ready reply, or None if stopped; raise ReconError on error or timeout."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not should_stop.is_set():
            reply = self.poll(timeout_s=0.2)
            if reply is None:
                continue
            if reply.get("event") == "ready":
                return reply
            raise ReconError(f"recon server failed to start: {reply.get('error', reply)}")
        if should_stop.is_set():
            return None
        raise ReconError("recon server did not become ready in time (see worker.log)")

    def submit(self, window: int, frames: list[str], out_path: str) -> None:
        """Send one window of frame paths to the server."""
        request = {"op": "reconstruct", "window": window, "frames": frames, "out": out_path}
        self._send(json.dumps(request))

    def poll(self, timeout_s: float = 0.0) -> dict[str, object] | None:
        """Return the next reply or None; raises ReconError if the process died with none left."""
        try:
            return self._replies.get(timeout=timeout_s) if timeout_s > 0 else self._replies.get_nowait()
        except queue.Empty:
            if self._process.poll() is not None and self._replies.empty():
                raise ReconError(f"recon server exited with code {self._process.returncode} (see worker.log)") from None
            return None

    def close(self, timeout_s: float) -> None:
        """Ask the server to stop, then kill it if it has not exited within timeout_s."""
        if self._process.poll() is None:
            try:
                self._send("stop")
            except ReconError:
                pass  # already gone; the wait below confirms it
            try:
                self._process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=timeout_s)

    def _send(self, line: str) -> None:
        """Write one line to the server's stdin."""
        stdin = self._process.stdin
        if stdin is None or self._process.poll() is not None:
            raise ReconError("recon server is not running")
        try:
            stdin.write(line + "\n")
            stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise ReconError(f"recon server pipe closed: {exc}") from exc

    def _read_replies(self) -> None:
        """Parse every stdout line as a JSON reply; a non-JSON line becomes an error reply."""
        stdout = self._process.stdout
        if stdout is None:
            return
        for line in stdout:
            text = line.strip()
            if not text:
                continue
            try:
                reply = json.loads(text)
            except json.JSONDecodeError:
                reply = {"event": "error", "error": f"non-JSON line from recon server: {text[:200]}"}
            self._replies.put(reply if isinstance(reply, dict) else {"event": "error", "error": text})

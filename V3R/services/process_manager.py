"""Start and talk to the V3R worker process without ever blocking Blender's main thread.

A reader thread moves stdout lines into a queue; the timer drains it. Blender -> worker is only
the line "stop". This module does NOT touch bpy (it is safe to use from any thread).
"""

import os
import queue
import subprocess
import threading


class WorkerProcess:
    """One running worker: stdout lines queued, stderr appended to a log file."""

    def __init__(self, command, cwd, stderr_path):
        """Spawn the worker; raises OSError if the interpreter cannot be started."""
        self._log = open(stderr_path, "a", encoding="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self._process = subprocess.Popen(
                command,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                text=True,
                encoding="utf-8",
                bufsize=1,
                creationflags=flags,
            )
        except OSError:
            self._log.close()
            raise
        self._lines = queue.Queue()
        self._reader = threading.Thread(target=self._read, name="v3r-worker-reader", daemon=True)
        self._reader.start()

    def next_line(self):
        """Return the next stdout line or None when none is waiting (never blocks)."""
        try:
            return self._lines.get_nowait()
        except queue.Empty:
            return None

    def has_lines(self):
        """Return True when lines are still waiting to be applied."""
        return not self._lines.empty()

    def send_stop(self):
        """Ask the worker to stop; returns False if it is already gone."""
        if self._process.poll() is not None or self._process.stdin is None:
            return False
        try:
            self._process.stdin.write("stop\n")
            self._process.stdin.flush()
        except (BrokenPipeError, OSError):
            return False
        return True

    def exit_code(self):
        """Return the exit code, or None while the worker runs (or its output is still being read)."""
        code = self._process.poll()
        if code is None or self._reader.is_alive():
            return None
        return code

    def kill(self):
        """Terminate the worker immediately."""
        if self._process.poll() is None:
            self._process.kill()

    def close(self):
        """Release pipes and the log file once the worker has exited."""
        for stream in (self._process.stdin, self._process.stdout):
            if stream is not None:
                stream.close()
        self._log.close()

    def _read(self):
        """Queue every non-empty stdout line until the worker closes stdout."""
        stdout = self._process.stdout
        if stdout is None:
            return
        for line in stdout:
            if line.strip():
                self._lines.put(line.strip())

"""Open a V3R run in Blender: find blender.exe and start it with the run loader script.

Blender gets `--python app/blender_open_run.py -- <run folder> <repo>`; the script enables the
V3R add-on (installed copy, or straight from the repository) and imports the run.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path

_SEARCH = (
    r"C:\Program Files\Blender Foundation\Blender *\blender.exe",
    r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Blender Foundation\Blender *\blender.exe"),
)


def find_blender() -> str:
    """Return the newest blender executable found on this computer, or '' when none is found."""
    found = shutil.which("blender")
    if found:
        return found
    candidates = sorted({path for pattern in _SEARCH for path in glob.glob(pattern)}, reverse=True)
    return candidates[0] if candidates else ""


def blender_command(blender: str, run_folder: Path, repo: Path) -> list[str]:
    """Return the command that opens Blender and loads the run."""
    script = repo / "app" / "blender_open_run.py"
    return [blender, "--python", str(script), "--", str(run_folder), str(repo)]


def open_in_blender(blender: str, run_folder: Path, repo: Path) -> subprocess.Popen[bytes]:
    """Start Blender with the run loaded and return the process (the app does not wait for it)."""
    if not blender or not Path(blender).is_file():
        raise FileNotFoundError("blender.exe not found; choose it with 'Blender location'")
    return subprocess.Popen(blender_command(blender, run_folder, repo), cwd=str(repo))

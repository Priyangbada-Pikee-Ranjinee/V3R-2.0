"""Make the Solv3R-style showcase of a run.

python -m showcase runs\\run_YYYYMMDD_HHMMSS            # dense scene + browser viewer
python -m showcase runs\\run_YYYYMMDD_HHMMSS --film     # ... and the fly-around film with pins
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from showcase.scene import ShowcaseError, build_scene


def main(argv: list[str] | None = None) -> int:
    """Build the scene (unless --film-only) and optionally the film; print one JSON line per step."""
    parser = argparse.ArgumentParser(prog="python -m showcase", description=__doc__.splitlines()[0])
    parser.add_argument("run_folder")
    parser.add_argument("--film", action="store_true", help="also render solv3r/film.mp4")
    parser.add_argument("--film-only", action="store_true", help="render the film from an existing scene")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--size", default="1280x720")
    parser.add_argument("--no-viewer", action="store_true", help="skip the browser viewer")
    args = parser.parse_args(argv)
    run = Path(args.run_folder)
    try:
        if not args.film_only:
            scene = build_scene(run, viewer=not args.no_viewer, progress=_progress)
            print(json.dumps({"event": "scene", "points": scene.points, "ply": scene.ply, "viewer": scene.viewer}))
        if args.film or args.film_only:
            from showcase.film import make_film

            width, height = (int(v) for v in args.size.lower().split("x"))

            def progress(done: int, total: int) -> None:
                if done % 12 == 0 or done == total:
                    print(json.dumps({"event": "film_progress", "done": done, "total": total}), flush=True)
                    _progress("rendering the 3D film", done, total)

            film = make_film(run, seconds=args.seconds, size=(width, height), progress=progress)
            print(json.dumps({"event": "film", "file": str(film)}))
    except (ShowcaseError, OSError, ValueError) as exc:
        print(json.dumps({"event": "error", "error": str(exc)}))
        return 2
    return 0


def _progress(stage: str, done: int, total: int) -> None:
    """Print one progress line (shown by the app and the worker)."""
    print(json.dumps({"event": "progress", "stage": stage, "done": done, "total": total}), flush=True)


if __name__ == "__main__":
    sys.exit(main())

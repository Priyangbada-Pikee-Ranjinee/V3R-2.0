"""Build the textured mesh of a finished run:  python -m mesher runs\\run_YYYYMMDD_HHMMSS"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from mesher.build import MeshError, MeshOptions, build_mesh


def main(argv: list[str] | None = None) -> int:
    """Run the mesher on one run folder and print the result as JSON."""
    parser = argparse.ArgumentParser(prog="python -m mesher", description="V3R textured mesh from a run's bundle")
    parser.add_argument("run_folder")
    parser.add_argument("--voxel-ratio", type=float, default=MeshOptions.voxel_ratio, help="voxel / median depth")
    parser.add_argument("--faces", type=int, default=MeshOptions.face_budget, help="face budget after decimation")
    parser.add_argument("--low-res-colours", action="store_true", help="colour from model-size frames only")
    args = parser.parse_args(argv)
    options = MeshOptions(voxel_ratio=args.voxel_ratio, face_budget=args.faces, full_res=not args.low_res_colours)
    try:
        result = build_mesh(args.run_folder, options, progress=_progress)
    except MeshError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps({"ok": True, **asdict(result)}))
    return 0


def _progress(stage: str, done: int, total: int) -> None:
    """Print one progress line the app and the worker show while the mesh is built."""
    print(json.dumps({"event": "progress", "stage": stage, "done": done, "total": total}), flush=True)


if __name__ == "__main__":
    sys.exit(main())

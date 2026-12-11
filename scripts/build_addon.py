"""Build dist/V3R_addon.zip: the V3R add-on folder with blender_manifest.toml at the archive root.

python scripts/build_addon.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> Path:
    """Write the add-on zip and return its path."""
    target = ROOT / "dist" / "V3R_addon.zip"
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "V3R").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(ROOT / "V3R").as_posix())
    print(f"wrote {target}")
    return target


if __name__ == "__main__":
    main()

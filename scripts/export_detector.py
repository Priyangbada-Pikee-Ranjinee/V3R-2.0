"""Export the YOLO rescue detectors to ONNX (run once, in .venv-export; never at runtime).

    python scripts/export_detector.py --out models            # both models
    python scripts/export_detector.py --out models --only coco

yolo_rescue.onnx  YOLO-World v2 (open vocabulary) with RESCUE_CLASSES baked in: humans, animals,
                  trees, boats, vehicles. Default model for the add-on.
yolo_coco.onnx    YOLO11s on the 80 COCO classes (person, 10 animals, vehicles, boat; no trees).
Both are standard Ultralytics exports: (1, 4+nc, N) output, class names in the ONNX metadata,
which is exactly what worker/detector.py reads. This script is the only place Ultralytics (and
therefore torch) is used for detection, and it runs in its own environment (docs/DECISIONS.md D-013).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

RESCUE_CLASSES = [
    "person", "child", "dog", "cat", "cow", "goat", "sheep", "horse", "buffalo", "chicken", "duck", "bird",
    "tree", "palm tree", "boat", "car", "truck", "motorcycle", "bicycle",
]  # fmt: skip
IMAGE_SIZE = 640


def export_world(out: Path) -> Path:
    """Export YOLO-World v2 small with the rescue vocabulary and return the ONNX path."""
    from ultralytics import YOLOWorld

    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes(RESCUE_CLASSES)
    exported = Path(model.export(format="onnx", imgsz=IMAGE_SIZE, simplify=True))
    return _move(exported, out / "yolo_rescue.onnx")


def export_coco(out: Path) -> Path:
    """Export YOLO11s (COCO classes) and return the ONNX path."""
    from ultralytics import YOLO

    exported = Path(YOLO("yolo11s.pt").export(format="onnx", imgsz=IMAGE_SIZE, simplify=True))
    return _move(exported, out / "yolo_coco.onnx")


def _move(source: Path, target: Path) -> Path:
    """Move the exported file into the models folder and return its new path."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), target)
    print(f"wrote {target}")
    return target


def main() -> None:
    """Parse arguments and export the requested models."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="models")
    parser.add_argument("--only", choices=("world", "coco"), default=None)
    args = parser.parse_args()
    out = Path(args.out)
    if args.only in (None, "world"):
        export_world(out)
    if args.only in (None, "coco"):
        export_coco(out)


if __name__ == "__main__":
    main()

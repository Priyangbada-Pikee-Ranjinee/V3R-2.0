"""Export the YOLO rescue detectors to ONNX (run once, in .venv-export; never at runtime).

    python scripts/export_detector.py --out models            # both models
    python scripts/export_detector.py --out models --only coco
    python scripts/export_detector.py --out models --only world --objects models/objects.json \
        --class-map worker/rescue_classes.json               # the app's "What to find" list

yolo_rescue.onnx  YOLO-World v2 (open vocabulary) with RESCUE_CLASSES baked in: humans, animals,
                  trees, boats, vehicles. Default model for the add-on.
yolo_coco.onnx    YOLO11s on the 80 COCO classes (person, 10 animals, vehicles, boat; no trees).
Both are standard Ultralytics exports: (1, 4+nc, N) output, class names in the ONNX metadata,
which is exactly what worker/detector.py reads. This script is the only place Ultralytics (and
therefore torch) is used for detection, and it runs in its own environment (docs/DECISIONS.md D-013).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

RESCUE_CLASSES = [
    "person", "child", "pedestrian", "dog", "cat", "cow", "goat", "sheep", "horse", "buffalo", "chicken", "duck", "bird",
    "tree", "palm tree", "boat", "car", "truck", "motorcycle", "bicycle",
]  # fmt: skip
IMAGE_SIZE = 640


def export_world(out: Path, words: list[str] | None = None) -> Path:
    """Export YOLO-World v2 small with the given words (default: the rescue vocabulary)."""
    from ultralytics import YOLOWorld

    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes(words or RESCUE_CLASSES)
    exported = Path(model.export(format="onnx", imgsz=IMAGE_SIZE, simplify=True))
    return _move(exported, out / "yolo_rescue.onnx")


def export_coco(out: Path) -> Path:
    """Export YOLO11s (COCO classes) and return the ONNX path."""
    from ultralytics import YOLO

    exported = Path(YOLO("yolo11s.pt").export(format="onnx", imgsz=IMAGE_SIZE, simplify=True))
    return _move(exported, out / "yolo_coco.onnx")


def read_objects(path: Path) -> dict[str, str]:
    """Return {word: category} of the ticked words in the app's objects.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    chosen = {str(o["word"]).lower(): str(o["category"]) for o in data["objects"] if o.get("on", True)}
    if not chosen:
        raise SystemExit("objects.json has no ticked words")
    return chosen


def merge_class_map(path: Path, words: dict[str, str]) -> None:
    """Add or update the words' categories in the worker's class map (other labels are kept)."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"labels": {}}
    data.setdefault("labels", {}).update(words)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"updated {path} ({len(words)} words)")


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
    parser.add_argument("--objects", default="", help="objects.json from the app (ticked words only)")
    parser.add_argument("--class-map", default="", help="class map JSON to add the words to")
    args = parser.parse_args()
    out = Path(args.out)
    if args.only in (None, "world"):
        words = read_objects(Path(args.objects)) if args.objects else None
        export_world(out, list(words) if words else None)
        if words and args.class_map:
            merge_class_map(Path(args.class_map), words)
    if args.only in (None, "coco"):
        export_coco(out)


if __name__ == "__main__":
    main()

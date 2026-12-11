"""The editable list of things YOLO-World looks for (models/objects.json) and the detector rebuild.

YOLO-World is open-vocabulary: it detects whatever words it is exported with, with no training.
Each word maps to a rescue category (pin colour). Rebuilding runs scripts/export_detector.py in
.venv-export (Ultralytics), which bakes the ticked words into models/yolo_rescue.onnx and adds
them to worker/rescue_classes.json. This module does NOT run any model.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

CATEGORIES = ("human", "animal", "tree", "vehicle", "boat", "building", "hazard", "other")
_DEFAULTS: tuple[tuple[str, str, bool], ...] = (
    ("person", "human", True),
    ("child", "human", True),
    ("pedestrian", "human", True),
    ("dog", "animal", True),
    ("cat", "animal", True),
    ("cow", "animal", True),
    ("goat", "animal", True),
    ("sheep", "animal", True),
    ("horse", "animal", True),
    ("buffalo", "animal", True),
    ("chicken", "animal", True),
    ("duck", "animal", True),
    ("bird", "animal", True),
    ("tree", "tree", True),
    ("palm tree", "tree", True),
    ("boat", "boat", True),
    ("car", "vehicle", True),
    ("truck", "vehicle", True),
    ("motorcycle", "vehicle", True),
    ("bicycle", "vehicle", True),
    ("fire", "hazard", True),
    ("smoke", "hazard", True),
    ("building", "building", False),
    ("collapsed building", "building", False),
    ("debris", "hazard", False),
    ("flood water", "hazard", False),
    ("gas cylinder", "hazard", False),
)


@dataclass
class DetectObject:
    """One word YOLO-World looks for, its rescue category and whether it is ticked."""

    word: str
    category: str
    on: bool = True


@dataclass
class ObjectList:
    """All words, plus the detection sensitivity (the detector confidence cut)."""

    objects: list[DetectObject]
    confidence: float = 0.25

    @staticmethod
    def load(path: Path) -> ObjectList:
        """Return the saved list, or the defaults when the file is missing or unreadable."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            objects = [
                DetectObject(str(o["word"]), str(o["category"]), bool(o.get("on", True))) for o in data["objects"]
            ]
            return ObjectList(objects, float(data.get("confidence", 0.25)))
        except (OSError, ValueError, KeyError, TypeError):
            return ObjectList([DetectObject(w, c, on) for w, c, on in _DEFAULTS])

    def save(self, path: Path) -> None:
        """Write models/objects.json."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"objects": [asdict(o) for o in self.objects], "confidence": self.confidence}
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    def add(self, word: str, category: str) -> DetectObject:
        """Add (or re-tick) a word; raises ValueError for an empty word or unknown category."""
        word = " ".join(word.lower().split())
        if not word:
            raise ValueError("type a word, e.g. 'stretcher' or 'water tank'")
        if category not in CATEGORIES:
            raise ValueError(f"unknown category {category!r}")
        for item in self.objects:
            if item.word == word:
                item.category, item.on = category, True
                return item
        item = DetectObject(word, category, True)
        self.objects.append(item)
        return item

    def ticked(self) -> list[DetectObject]:
        """Return the words the detector should be built with."""
        return [o for o in self.objects if o.on]


def export_python(repo: Path) -> Path:
    """Return the Python of .venv-export (Ultralytics), which rebuilds the detector."""
    sub = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return repo.joinpath(".venv-export", *sub)


def rebuild_command(repo: Path, objects_file: Path) -> list[str]:
    """Return the command that bakes the ticked words into models/yolo_rescue.onnx."""
    script = repo / "scripts" / "export_detector.py"
    return [str(export_python(repo)), str(script), "--out", str(repo / "models"), "--only", "world",
            "--objects", str(objects_file), "--class-map", str(repo / "worker" / "rescue_classes.json")]  # fmt: skip

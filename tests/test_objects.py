"""The 'What to find' list: defaults, adding words, saving, and what the detector rebuild receives."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from app.objects import ObjectList, rebuild_command

REPO = Path(__file__).resolve().parents[1]


def _export_script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("export_detector", REPO / "scripts" / "export_detector.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_defaults_add_save_and_rebuild_inputs(tmp_path: Path) -> None:
    items = ObjectList.load(tmp_path / "missing.json")
    assert "person" in [o.word for o in items.ticked()] and "building" not in [o.word for o in items.ticked()]
    items.add("  Water   Tank ", "hazard")
    with pytest.raises(ValueError):
        items.add("   ", "other")
    with pytest.raises(ValueError):
        items.add("drone", "spaceship")
    next(o for o in items.objects if o.word == "person").on = False
    items.confidence = 0.2
    path = tmp_path / "objects.json"
    items.save(path)
    again = ObjectList.load(path)
    assert again.confidence == 0.2 and "water tank" in [o.word for o in again.ticked()]
    command = rebuild_command(REPO, path)
    assert command[-4:] == ["--objects", str(path), "--class-map", str(REPO / "worker" / "rescue_classes.json")]

    script = _export_script()
    words = script.read_objects(path)
    assert words["water tank"] == "hazard" and "person" not in words
    class_map = tmp_path / "classes.json"
    class_map.write_text(json.dumps({"labels": {"person": "human"}}), encoding="utf-8")
    script.merge_class_map(class_map, words)
    labels = json.loads(class_map.read_text(encoding="utf-8"))["labels"]
    assert labels["person"] == "human" and labels["water tank"] == "hazard"  # old labels kept, new ones added

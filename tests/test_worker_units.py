"""Unit tests for the window planner, keyframe sampler and both YOLO output layouts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.fakes.detector_onnx import constant_end_to_end
from worker.detector import DetectorError, YoloDetector, letterbox, make_session
from worker.keyframes import KeyframeSampler
from worker.planner import WindowPlanner
from worker.records import KeyframeRecord


def _kf(index: int) -> KeyframeRecord:
    return KeyframeRecord(index, float(index), f"frame_{index:06d}.jpg", 320, 240, ())


def test_planner_chains_windows_through_the_reference_tail() -> None:
    """Windows of 5 with overlap 2: second window starts with the first window's last two frames."""
    planner = WindowPlanner(frames=5, overlap=2, max_backlog=50, is_live=False)
    for index in range(8):
        planner.add(_kf(index))
    first = planner.next_plan(final=False)
    assert first is not None and [f.frame_index for f in first.frames] == [0, 1, 2, 3, 4] and first.new_from == 0
    planner.accepted(first)
    second = planner.next_plan(final=False)
    assert second is not None and [f.frame_index for f in second.frames] == [3, 4, 5, 6, 7]
    assert second.new_from == 2
    assert planner.next_plan(final=True) is None


def test_planner_reuses_last_accepted_tail_after_a_rejection() -> None:
    """A rejected window does not become the reference; the next window reuses the older tail."""
    planner = WindowPlanner(frames=4, overlap=2, max_backlog=50, is_live=False)
    for index in range(8):
        planner.add(_kf(index))
    first = planner.next_plan(final=False)
    assert first is not None
    planner.accepted(first)
    planner.next_plan(final=False)  # frames 2,3 + 4,5 -> rejected (not accepted)
    third = planner.next_plan(final=False)
    assert third is not None and [f.frame_index for f in third.frames] == [2, 3, 6, 7]


def test_live_planner_drops_oldest_beyond_backlog_and_counts_them() -> None:
    """A stream keeps only the newest max_backlog pending keyframes."""
    planner = WindowPlanner(frames=5, overlap=2, max_backlog=4, is_live=True)
    dropped = [d.frame_index for i in range(7) for d in planner.add(_kf(i))]
    assert dropped == [0, 1, 2]
    assert planner.dropped == 3
    assert [p.frame_index for p in planner.pending] == [3, 4, 5, 6]


def test_file_planner_never_drops_but_reports_backlog_full() -> None:
    """A file waits instead of dropping."""
    planner = WindowPlanner(frames=5, overlap=2, max_backlog=3, is_live=False)
    assert all(planner.add(_kf(i)) == [] for i in range(3))
    assert planner.backlog_full()


def test_keyframe_sampler_rejects_blur_and_respects_interval() -> None:
    """A flat frame is blurry; a sharp frame is taken; the next one too soon is refused."""
    sampler = KeyframeSampler(interval_s=1.0, min_sharpness=10.0, long_side=128)
    flat = np.full((120, 160, 3), 128, dtype=np.uint8)
    sharp = (np.indices((120, 160)).sum(axis=0) % 2 * 255).astype(np.uint8)[..., None].repeat(3, axis=2)
    assert sampler.decide(0.0, flat).reason == "blurry"
    assert sampler.decide(0.1, sharp).accepted
    assert sampler.decide(0.5, sharp).reason == "too_soon"
    assert sampler.next_time() == pytest.approx(1.1)


def test_end_to_end_layout_is_decoded_without_extra_nms(tmp_path: Path) -> None:
    """YOLOv10-style (1, N, 6) rows map back from the 640 letterbox to a 1280x720 frame."""
    rows = np.array([[100, 220, 200, 320, 0.9, 0], [300, 220, 340, 260, 0.2, 2]], dtype=np.float32)
    session = make_session(constant_end_to_end(tmp_path / "e2e.onnx", rows), "cpu_reference")
    detector = YoloDetector(session, 640, conf=0.3, iou=0.5)
    found = detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert [d.label for d in found] == ["person"]
    assert found[0].box == pytest.approx((200.0, 160.0, 400.0, 360.0))  # pad top = (640 - 360) / 2


def test_letterbox_pads_to_square_with_centred_image() -> None:
    """A 2:1 frame is scaled to fit and centred vertically."""
    tensor, ratio, pad = letterbox(np.zeros((100, 200, 3), dtype=np.uint8), 64)
    assert tensor.shape == (1, 3, 64, 64)
    assert ratio == pytest.approx(0.32)
    assert pad == (0, 16)


def test_unknown_backend_is_an_error() -> None:
    """Backends are explicit; a typo is not quietly mapped to CPU."""
    with pytest.raises(DetectorError):
        make_session(Path("missing.onnx"), "vulkan_magic")


def test_probe_reports_a_dead_stream_quickly() -> None:
    """The probe command answers with ok=false for an unreachable URL instead of hanging."""
    import json
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-m", "worker", "probe", "--url", "rtsp://127.0.0.1:9/none", "--timeout", "2"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
    )
    reply = json.loads(done.stdout.strip().splitlines()[-1])
    assert done.returncode == 1 and reply["ok"] is False


def test_tiles_find_a_small_person_the_whole_frame_misses(tmp_path: Path) -> None:
    """A 24-px person in a 1920x1080 frame is too small at 640 px; 3x3 tiles find it once, in frame pixels."""
    from tests.fakes.detector_onnx import colour_blob_detector
    from worker.detector import tile_boxes

    session = make_session(colour_blob_detector(tmp_path / "blobs.onnx"), "cpu_reference")
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[700:724, 1300:1324] = (0, 0, 255)  # red in BGR: 8 px at 640 (score <= 0.25), >= 10 px per tile cell
    assert YoloDetector(session, 640, conf=0.3, iou=0.5, tiles=1).detect(frame) == []
    found = YoloDetector(session, 640, conf=0.3, iou=0.5, tiles=3).detect(frame)
    assert [d.label for d in found] == ["person"]
    x0, y0, x1, y1 = found[0].box
    assert x0 < 1312 < x1 and y0 < 712 < y1
    tiles = tile_boxes(1920, 1080, 3)
    assert len(tiles) == 9 and tiles[0][:2] == (0, 0) and tiles[-1][2:] == (1920, 1080)
    assert YoloDetector(session, 640, 0.3, 0.5, tiles=0)._grid(1920, 1080) == 2

"""The two per-event stages of the live pipeline: a new frame arrives, a window comes back.

KeyframeStage turns a frame into a kept keyframe with rescue detections (or a rejection row).
WindowStage turns a Deja View reply into map updates, files and Blender messages.
This module does NOT own the loop, the processes or the run folder lifetime.
"""

from __future__ import annotations

import time

import numpy as np

from core.debugio import RunFolder
from core.live_messages import CloudMessage, TargetUpsertMessage
from core.targets import Target
from worker.artifacts import RunArtifacts
from worker.bundle_writer import BundleWriter
from worker.detector import YoloDetector
from worker.keyframes import KeyframeSampler
from worker.mapping import GlobalMap, load_recon
from worker.planner import WindowPlanner
from worker.publisher import Channel, write_npz_atomic, write_ply
from worker.records import KeyframeRecord, PlacedDetection, RescueDetection, WindowOutcome, WindowPlan
from worker.report import Counters
from worker.source import VideoFrame


class KeyframeStage:
    """Keyframe decision, detection and snapshot saving for one incoming frame."""

    def __init__(
        self,
        sampler: KeyframeSampler,
        detector: YoloDetector,
        class_map: dict[str, str],
        artifacts: RunArtifacts,
        counters: Counters,
    ) -> None:
        """Wire the stage to its sampler, detector, label map, artefact writer and counters."""
        self.sampler, self.detector, self.class_map = sampler, detector, class_map
        self.artifacts, self.counters = artifacts, counters

    def handle(self, frame: VideoFrame) -> KeyframeRecord | None:
        """Return the keyframe record for an accepted frame, or None for a rejected one."""
        self.counters.frames_read += 1
        decision = self.sampler.decide(frame.t_s, frame.image)
        self.artifacts.keyframes.append_row(
            [frame.index, f"{frame.t_s:.3f}", int(decision.accepted), decision.reason, f"{decision.sharpness:.1f}"]
        )
        if not decision.accepted:
            self.counters.keyframes_blurry += decision.reason == "blurry"
            return None
        self.counters.keyframes += 1
        path = self.artifacts.save_keyframe(frame.index, frame.image)
        found: list[RescueDetection] = []
        for detection in self.detector.detect(frame.image):
            category = self.class_map.get(detection.label.lower())
            if category is None:
                continue
            snapshot = self.artifacts.save_crop(frame.index, len(found), frame.image, detection)
            found.append(RescueDetection(detection, category, str(snapshot)))
        self.counters.detections += len(found)
        self.artifacts.save_boxes(frame.index, frame.image, found)
        height, width = frame.image.shape[:2]
        return KeyframeRecord(frame.index, frame.t_s, str(path), width, height, tuple(found))


class WindowStage:
    """Integrates one Deja View reply into the map and publishes the result."""

    def __init__(
        self,
        global_map: GlobalMap,
        planner: WindowPlanner,
        run: RunFolder,
        artifacts: RunArtifacts,
        channel: Channel,
        counters: Counters,
    ) -> None:
        """Wire the stage to the map, planner, run folder, artefact writer, channel and counters."""
        self.map, self.planner, self.run = global_map, planner, run
        self.artifacts, self.channel, self.counters = artifacts, channel, counters
        self.bundle = BundleWriter(run)

    def handle(self, plan: WindowPlan, reply: dict[str, object], submitted_at: float) -> None:
        """Process the server reply for plan: integrate, write files, send messages, log rows."""
        recon_ms = float(reply.get("ms", 0.0))  # type: ignore[arg-type]
        recon = None
        if reply.get("ok") is True:
            recon = load_recon(str(reply["file"]))
            outcome = self.map.integrate(plan, recon)
        else:
            outcome = WindowOutcome(False, f"recon error: {reply.get('error')}", float("nan"), *_empty())
        if outcome.accepted:
            if recon is not None and self.map.level is not None:
                self.bundle.add_window(plan, recon, self.map.last_sim, self.map.level)
            self.planner.accepted(plan)
            self.counters.windows_done += 1
            self._publish(plan, outcome)
        else:
            self.counters.windows_rejected += 1
            self.log_unplaced(plan.frames[plan.new_from :], plan.window_id)
        total_ms = (time.monotonic() - submitted_at) * 1000.0
        self.artifacts.windows.append_row(
            [
                plan.window_id,
                len(plan.frames),
                len(plan.frames) - plan.new_from,
                f"{recon_ms:.0f}",
                f"{outcome.rmse_ratio:.5f}",
                int(outcome.accepted),
                outcome.reason,
                len(outcome.points),
                f"{total_ms:.0f}",
            ]
        )

    def log_unplaced(self, frames: tuple[KeyframeRecord, ...] | list[KeyframeRecord], window: int) -> None:
        """Log detections of frames that never reached the map (rejected window or dropped)."""
        for frame in frames:
            for rescue in frame.detections:
                self.counters.detections_unplaced += 1
                self.artifacts.log_detection(PlacedDetection(frame, rescue, None, None, 0.0), window)

    def _publish(self, plan: WindowPlan, outcome: WindowOutcome) -> None:
        """Write the window cloud, send it and every touched target to Blender."""
        assert self.map.level is not None
        units = self.map.level.units
        cloud = write_npz_atomic(
            self.run.cloud_npz(plan.window_id), points=outcome.points, colors=outcome.colors, cameras=outcome.cameras
        )
        if self.artifacts.write_debug_images:
            write_ply(self.run.window_ply(plan.window_id), outcome.points, outcome.colors)
        self.channel.send(CloudMessage(plan.window_id, str(cloud), len(outcome.points), units))
        touched: dict[int, Target] = {}
        for placed in outcome.placed:
            self.artifacts.log_detection(placed, plan.window_id)
            if placed.target is None:
                self.counters.detections_unplaced += 1
            else:
                touched[placed.target.target_id] = placed.target
        for target in touched.values():
            self.channel.send(_target_message(target))


def _target_message(t: Target) -> TargetUpsertMessage:
    """Return the Blender message for one target."""
    return TargetUpsertMessage(
        t.target_id,
        t.category,
        t.label,
        round(t.confidence, 3),
        round(t.x, 3),
        round(t.y, 3),
        round(t.z, 3),
        round(t.extent, 3),
        t.sightings,
        t.first_t_s,
        t.last_t_s,
        t.snapshot,
    )


def _empty() -> tuple:
    """Return empty points, colours, cameras and placements for a rejected window."""
    return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), np.zeros((0, 3), np.float32), ()

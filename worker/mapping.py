"""The global map: chain reconstructed windows into one frame, level it, and place detections.

Window 0 defines the map. Each later window shares its first frames with the previous accepted
window; the same pixels give two 3D estimates, and a robust Sim(3) fit maps the new window onto
the map. A bad-fit window is rejected and counted. No video, models, messages or bpy here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from core.align import AlignmentError, Sim3, robust_sim3
from core.ground import GroundFitError, LevelFrame, fit_plane_trimmed, level_frame
from core.localize import box_to_grid, locate_box, model_grid
from core.targets import Sighting, TargetTracker
from worker.live_settings import LiveSettings
from worker.records import PlacedDetection, WindowOutcome, WindowPlan

_GROUND_SAMPLE = 20000


@dataclass(frozen=True, eq=False)
class Recon:
    """Reconstruction of one window: per-frame world points, confidence, cameras, colours.

    Solv3R also returns per-frame z-depth and intrinsics (used for the mesh) and a stretch grid.
    """

    points: NDArray[np.float32]
    conf: NDArray[np.float32]
    c2w: NDArray[np.float32]
    colors: NDArray[np.uint8]
    image_size: int
    patch_size: int
    depth: NDArray[np.float32] | None = None
    intrinsics: NDArray[np.float32] | None = None
    stretch: bool = False


def load_recon(path: str) -> Recon:
    """Return the Recon stored in a recon_server NPZ file."""
    with np.load(path) as data:
        has_depth = "depth" in data.files and "K" in data.files
        return Recon(
            data["points"].astype(np.float32),
            data["conf"].astype(np.float32),
            data["c2w"].astype(np.float32),
            data["colors"],
            int(data["image_size"]),
            int(data["patch_size"]),
            data["depth"].astype(np.float32) if has_depth else None,
            data["K"].astype(np.float32) if has_depth else None,
            "grid" in data.files and str(data["grid"]) == "stretch",
        )


class GlobalMap:
    """Holds the level frame, the target tracker and the reference frames of the last window."""

    def __init__(self, settings: LiveSettings) -> None:
        """Create an empty map using the typed live settings."""
        self.settings = settings
        self.level: LevelFrame | None = None
        self.tracker: TargetTracker | None = None
        self._tail: dict[int, tuple[NDArray[np.float64], NDArray[np.float32]]] = {}
        self._tail_depth = 1.0
        self.last_sim = Sim3.identity()

    def integrate(self, plan: WindowPlan, recon: Recon) -> WindowOutcome:
        """Return the outcome of adding one reconstructed window to the map."""
        if recon.points.shape[0] != len(plan.frames):
            raise ValueError(f"recon has {recon.points.shape[0]} frames, plan has {len(plan.frames)}")
        if self.level is None:
            sim, ratio = Sim3.identity(), 0.0
        else:
            try:
                sim, ratio = self._align(plan, recon)
            except AlignmentError as exc:
                return _rejected(f"alignment failed: {exc}", float("nan"))
            limit = self.settings.align_max_error_ratio
            if ratio > limit:
                return _rejected(f"alignment error {ratio:.3f} > {limit:.3f}", ratio)
        self.last_sim = sim
        world = sim.apply(recon.points)
        centres = sim.apply(recon.c2w[:, :, 3])
        if self.level is None:
            try:
                self._anchor(world, recon, sim, centres)
            except GroundFitError as exc:
                return _rejected(f"ground fit failed: {exc}", float("nan"))
        level = self.level
        assert level is not None
        cloud, colors = self._cloud(world, recon, plan.new_from)
        placed = self._place(plan, recon, world)
        self._remember_tail(plan, world, recon, centres)
        cameras = level.transform.apply(centres[plan.new_from :]).astype(np.float32)
        return WindowOutcome(True, "", ratio, cloud, colors, cameras, tuple(placed))

    def _align(self, plan: WindowPlan, recon: Recon) -> tuple[Sim3, float]:
        """Return the window-to-map transform and its RMSE relative to the scene depth."""
        src, dst, weight = [], [], []
        for slot, frame in enumerate(plan.frames[: plan.new_from]):
            if frame.frame_index not in self._tail:
                raise AlignmentError(f"shared frame {frame.frame_index} is not in the reference window")
            ref_points, ref_conf = self._tail[frame.frame_index]
            both = np.minimum(recon.conf[slot], ref_conf)
            mask = np.isfinite(recon.points[slot]).all(-1) & np.isfinite(ref_points).all(-1) & (both > 0)
            src.append(recon.points[slot][mask])
            dst.append(ref_points[mask])
            weight.append(both[mask])
        src_all, dst_all, w_all = _subsample(
            np.vstack(src), np.vstack(dst), np.concatenate(weight), self.settings.align_sample_points
        )
        result = robust_sim3(
            src_all.astype(np.float64), dst_all, w_all.astype(np.float64), self.settings.align_trim_fraction
        )
        return result.sim, result.rmse / self._tail_depth

    def _anchor(self, world: NDArray[np.float64], recon: Recon, sim: Sim3, centres: NDArray[np.float64]) -> None:
        """Fit the ground plane on window 0; create the level frame and the tracker (merging over half the
        viewing distance when that exceeds the flight height, as in oblique footage)."""
        mask = recon.conf >= np.quantile(recon.conf, self.settings.cloud_conf_quantile)
        ground_points = world[mask & np.isfinite(world).all(-1)]
        step = max(1, len(ground_points) // _GROUND_SAMPLE)
        plane = fit_plane_trimmed(ground_points[::step], self.settings.ground_keep_fraction)
        right = sim.rotation @ recon.c2w[0, :, 0].astype(np.float64)
        self.level = level_frame(plane, centres, right, self.settings.flight_altitude_m)
        view = np.median(np.linalg.norm(ground_points[::step] - centres[0], axis=1)) * self.level.transform.scale
        self.tracker = TargetTracker(self.settings.target_merge_ratio * max(self.level.flight_height, 0.5 * view))

    def _cloud(self, world: NDArray[np.float64], recon: Recon, new_from: int) -> tuple[NDArray, NDArray]:
        """Return confident, evenly subsampled points and colours of the new frames, levelled."""
        assert self.level is not None
        cut = np.quantile(recon.conf, self.settings.cloud_conf_quantile)
        per_frame = self.settings.cloud_points_per_frame
        points, colors = [], []
        for slot in range(new_from, recon.points.shape[0]):
            mask = (recon.conf[slot] >= cut) & np.isfinite(world[slot]).all(-1)
            chosen_points, chosen_colors = world[slot][mask], recon.colors[slot][mask]
            step = max(1, len(chosen_points) // per_frame)
            points.append(chosen_points[::step][:per_frame])
            colors.append(chosen_colors[::step][:per_frame])
        cloud = self.level.transform.apply(np.vstack(points)) if points else np.zeros((0, 3))
        return cloud.astype(np.float32), (np.vstack(colors) if colors else np.zeros((0, 3), np.uint8))

    def _place(self, plan: WindowPlan, recon: Recon, world: NDArray[np.float64]) -> list[PlacedDetection]:
        """Return every new-frame detection placed in the level frame and merged into a target."""
        assert self.level is not None and self.tracker is not None
        inner = self.settings.locate_inner_fraction
        placed: list[PlacedDetection] = []
        for slot in range(plan.new_from, len(plan.frames)):
            frame = plan.frames[slot]
            grid = model_grid(frame.width, frame.height, recon.image_size, recon.patch_size, recon.stretch)
            for rescue in frame.detections:
                location = locate_box(world[slot], recon.conf[slot], box_to_grid(rescue.detection.box, grid), inner)
                if location is None:
                    placed.append(PlacedDetection(frame, rescue, None, None, 0.0))
                    continue
                x, y, z = (float(v) for v in self.level.transform.apply(location.position))
                extent = location.extent * self.level.transform.scale
                det = rescue.detection
                target = self.tracker.add(
                    Sighting(
                        rescue.category,
                        det.label,
                        det.confidence,
                        x,
                        y,
                        z,
                        extent,
                        frame.t_s,
                        frame.frame_index,
                        rescue.snapshot,
                    )
                )
                placed.append(PlacedDetection(frame, rescue, target, (x, y, z), extent))
        return placed

    def _remember_tail(self, plan: WindowPlan, world: NDArray, recon: Recon, centres: NDArray) -> None:
        """Keep the last window_overlap frames as the reference for the next window."""
        overlap = self.settings.window_overlap
        slots = range(max(0, len(plan.frames) - overlap), len(plan.frames))
        self._tail = {plan.frames[s].frame_index: (world[s], recon.conf[s]) for s in slots}
        depths = [np.nanmedian(np.linalg.norm(world[s] - centres[s], axis=-1)) for s in slots]
        self._tail_depth = float(max(np.median(depths), 1e-9))


def _subsample(src: NDArray, dst: NDArray, weight: NDArray, count: int) -> tuple[NDArray, NDArray, NDArray]:
    """Return an evenly strided subset of at most count correspondences."""
    step = max(1, len(src) // max(count, 1))
    return src[::step], dst[::step], weight[::step]


def _rejected(reason: str, ratio: float) -> WindowOutcome:
    """Return an outcome for a window that was not added to the map."""
    empty = np.zeros((0, 3), dtype=np.float32)
    return WindowOutcome(False, reason, ratio, empty, np.zeros((0, 3), np.uint8), empty, ())

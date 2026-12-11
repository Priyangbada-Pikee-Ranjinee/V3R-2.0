"""Run-folder paths and creation for one V3R run (plan 5.1).

This module is a private helper of core/debugio.py: it is the only place that builds
run-folder paths. It does NOT write artifacts, run the pipeline, or import bpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TELEMETRY_COLUMNS: tuple[str, ...] = tuple(
    "frame_index t_video_s lat lon alt roll pitch yaw h_agl_m footprint_w_m d_since_last_m "
    "blur_score is_keyframe skip_reason depth_ms fit_scale fit_mad_m ground_frac cloud_pts "
    "fuse_ms regions mesh_ms total_ms gpu_mem_mb".split()
)
_TREE: tuple[str, ...] = tuple(
    "ingest/keyframes depth/raw depth/png diff ground cloud/text heightmap/png objects detect graphs "
    "windows targets".split()
)
WINDOW_COLUMNS: tuple[str, ...] = tuple(
    "window frames new_frames recon_ms align_rmse_ratio accepted reason points total_ms".split()
)
DETECTION_COLUMNS: tuple[str, ...] = tuple(
    "frame_index t_s category label confidence x0 y0 x1 y1 window located x y z extent target_id".split()
)
TARGET_COLUMNS: tuple[str, ...] = tuple(
    "target_id category label confidence x y z extent sightings first_t_s last_t_s snapshot".split()
)
KEYFRAME_COLUMNS: tuple[str, ...] = ("frame_index", "t_s", "decision", "reason", "sharpness")


class RunFolderExistsError(FileExistsError):
    """Raised when a run folder already exists; run ids must be unique."""


@dataclass(frozen=True)
class RunFolder:
    """Paths for one run folder; every artifact path is derived here and nowhere else."""

    runs_root: Path
    run_id: str
    root: Path

    def telemetry_csv(self) -> Path:
        """Return the telemetry CSV path."""
        return self.root / "telemetry.csv"

    def skipped_csv(self) -> Path:
        """Return the skipped-frames CSV path."""
        return self.root / "ingest" / "skipped.csv"

    def depth_stats_csv(self) -> Path:
        """Return the depth stats CSV path."""
        return self.root / "depth" / "stats.csv"

    def diff_metrics_csv(self) -> Path:
        """Return the frame-diff metrics CSV path."""
        return self.root / "diff" / "metrics.csv"

    def detections_csv(self) -> Path:
        """Return the detection results CSV path."""
        return self.root / "detect" / "detections.csv"

    def keyframe_jpg(self, index: int) -> Path:
        """Return the keyframe JPEG path for one frame index."""
        return self.root / "ingest" / "keyframes" / _frame_name(index, "jpg")

    def depth_raw_npz(self, index: int) -> Path:
        """Return the raw relative-depth NPZ path for one frame index."""
        return self.root / "depth" / "raw" / _frame_name(index, "npz")

    def depth_png(self, index: int) -> Path:
        """Return the depth PNG path for one frame index."""
        return self.root / "depth" / "png" / _frame_name(index, "png")

    def diff_png(self, index: int) -> Path:
        """Return the frame-diff PNG path for one frame index."""
        return self.root / "diff" / _frame_name(index, "png")

    def ground_png(self, index: int) -> Path:
        """Return the ground-mask overlay PNG path for one frame index."""
        return self.root / "ground" / _frame_name(index, "png")

    def cloud_ply(self, index: int) -> Path:
        """Return the per-keyframe point-cloud PLY path for one frame index."""
        return self.root / "cloud" / _frame_name(index, "ply")

    def cloud_text(self, index: int) -> Path:
        """Return the per-keyframe point-cloud text sample path for one frame index."""
        return self.root / "cloud" / "text" / _frame_name(index, "txt")

    def heightmap_npz(self) -> Path:
        """Return the fused height-map NPZ path."""
        return self.root / "heightmap" / "latest.npz"

    def heightmap_png(self, step: int) -> Path:
        """Return the height-map relief PNG path for one fusion step."""
        return self.root / "heightmap" / "png" / f"step_{step:04d}.png"

    def objects_dir(self, step: int) -> Path:
        """Create and return the per-step object artifact directory."""
        directory = self.root / "objects" / f"step_{step:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def window_frames_dir(self, window: int) -> Path:
        """Create and return the folder holding the frames sent to Deja View for one window."""
        directory = self.root / "windows" / f"w_{window:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def recon_npz(self, window: int) -> Path:
        """Return the raw Deja View output NPZ path for one window."""
        return self.root / "windows" / f"w_{window:04d}" / "recon.npz"

    def cloud_npz(self, window: int) -> Path:
        """Return the aligned point-cloud NPZ path Blender loads for one window."""
        return self.root / "cloud" / f"window_{window:04d}.npz"

    def window_ply(self, window: int) -> Path:
        """Return the aligned point-cloud PLY path for one window."""
        return self.root / "cloud" / f"window_{window:04d}.ply"

    def windows_csv(self) -> Path:
        """Return the per-window reconstruction CSV path."""
        return self.root / "windows" / "windows.csv"

    def targets_csv(self) -> Path:
        """Return the final rescue-target table CSV path."""
        return self.root / "targets" / "targets.csv"

    def target_snapshot(self, frame_index: int, detection: int) -> Path:
        """Return the JPEG crop path for one detection on one frame."""
        return self.root / "targets" / f"frame_{frame_index:06d}_det_{detection:02d}.jpg"

    def detect_jpg(self, frame_index: int) -> Path:
        """Return the boxed-detections JPEG path for one keyframe."""
        return self.root / "detect" / _frame_name(frame_index, "jpg")

    def worker_log(self) -> Path:
        """Return the worker log path (stderr of the worker and the recon server)."""
        return self.root / "worker.log"

    def meta_json(self) -> Path:
        """Return the run metadata JSON path."""
        return self.root / "meta.json"

    def report_md(self) -> Path:
        """Return the end-of-run report Markdown path."""
        return self.root / "report.md"

    def graphs_dir(self) -> Path:
        """Return the graphs directory path."""
        return self.root / "graphs"

    def bundle_dir(self) -> Path:
        """Return the per-frame RGB-D bundle folder (V3RSEMG layout: 00000.npz, 00001.npz, ...)."""
        return self.root / "bundle"

    def bundle_npz(self, sequence: int) -> Path:
        """Return the bundle NPZ path of the sequence-th reconstructed frame."""
        return self.bundle_dir() / f"{sequence:05d}.npz"

    def level_json(self) -> Path:
        """Return the JSON file holding the map-to-level Sim(3) (so a mesh lines up with the targets)."""
        return self.bundle_dir() / "level.json"

    def mesh_dir(self) -> Path:
        """Return the textured-mesh output folder."""
        return self.root / "mesh"


def create_run_folder(runs_root: Path, run_id: str) -> RunFolder:
    """Create a new run folder with the full plan 5.1 tree, refusing an existing folder."""
    root = Path(runs_root) / run_id
    if root.exists():
        raise RunFolderExistsError(f"run folder already exists: {root}")
    for relative in _TREE:
        (root / relative).mkdir(parents=True, exist_ok=True)
    return RunFolder(runs_root=Path(runs_root), run_id=run_id, root=root)


def _frame_name(index: int, extension: str) -> str:
    """Return a zero-padded frame filename with the given extension."""
    return f"frame_{index:06d}.{extension}"

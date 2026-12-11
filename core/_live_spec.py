"""Settings rows for the live Solv3R/Deja View + YOLO rescue pipeline (merged into core/settings.py).

This module does NOT validate values or hold state; it is a constant table of plain tuples in
the same column order as core/settings._SPEC: key, label, type, default, unit, allowed,
provisional, reason.
"""

from __future__ import annotations

LIVE_SPEC: tuple[tuple, ...] = (
    ("keyframe_interval_s", "Keyframe interval", float, 1.0, "s", (0.05, 30.0), True, "parallax for Deja View"),
    ("min_sharpness", "Min sharpness", float, 30.0, "var", (0.0, None), True, "Laplacian blur floor; measure"),
    ("window_frames", "Window frames", int, 8, "frames", (3, 32), True, "views per Deja View call; VRAM-bound"),
    ("window_overlap", "Window overlap", int, 2, "frames", (1, 8), False, "shared frames chain the windows"),
    ("recon_backend", "3D engine", str, "solv3r", None, ("solv3r", "dvlt"), False, "Solv3R streams; Deja View windows"),
    ("solv3r_preset", "Solv3R preset", str, "S4", None, ("S4", "L4", "L8"), False, "paper Table 8; S4 lightest"),
    ("solv3r_checkpoint", "Solv3R weights", str, "jgkwak/solv3r", None, None, False, "HF repo id or .safetensors"),
    ("build_mesh", "Build textured mesh", str, "on", None, ("on", "off"), False, "TSDF mesh after the run"),
    ("mesh_voxel_ratio", "Mesh voxel", float, 0.01, "ratio", (0.001, 0.1), True, "voxel / median scene depth"),
    ("mesh_face_budget", "Mesh faces", int, 200000, "faces", (1000, 2000000), False, "QEM decimation target"),
    ("dvlt_image_size", "3D image size", int, 448, "px", (224, 518), True, "long side; speed vs detail"),
    ("dvlt_steps", "Deja View steps", int, 8, "steps", (1, 32), True, "inference-time loop count K"),
    (
        "dvlt_device",
        "3D device",
        str,
        "directml",
        None,
        ("directml", "cuda", "cpu"),
        False,
        "AMD first; cuda on NVIDIA",
    ),
    ("dvlt_checkpoint", "Deja View weights", str, "nvidia/dvlt", None, None, False, "HF repo id or local dir"),
    ("detector_input_size", "Detector size", int, 640, "px", (320, 1280), False, "YOLO export resolution"),
    ("detector_conf", "Detector confidence", float, 0.30, "ratio", (0.01, 1.0), True, "recall first for rescue"),
    ("detector_iou", "Detector NMS IoU", float, 0.50, "ratio", (0.05, 0.95), False, "standard NMS overlap"),
    ("detector_tiles", "Detector tiles", int, 0, "n x n", (0, 4), True, "0 auto; small people from high up"),
    ("flight_altitude_m", "Flight altitude AGL", float, 0.0, "m", (0.0, 2000.0), False, "0 keeps relative units"),
    ("cloud_conf_quantile", "Cloud conf cut", float, 0.30, "ratio", (0.0, 0.95), True, "drop least-sure points"),
    ("cloud_points_per_frame", "Points per frame", int, 8000, "points", (100, 200000), False, "bounds Blender"),
    ("align_sample_points", "Align samples", int, 4000, "points", (100, 100000), False, "correspondences used"),
    ("align_trim_fraction", "Align trim", float, 0.2, "ratio", (0.0, 0.9), False, "robust re-fit drops worst"),
    ("align_max_error_ratio", "Align max error", float, 0.05, "ratio", (0.0, 1.0), True, "RMSE / scene depth"),
    ("ground_keep_fraction", "Ground keep", float, 0.6, "ratio", (0.1, 1.0), True, "ground is the majority"),
    ("locate_inner_fraction", "Box inner part", float, 0.5, "ratio", (0.05, 1.0), True, "box centre sampled"),
    ("target_merge_ratio", "Target merge", float, 0.05, "ratio", (0.0, 1.0), True, "radius x flight height"),
    ("max_backlog_keyframes", "Max backlog", int, 24, "frames", (4, 1000), False, "stream drops, file waits"),
    ("recon_start_timeout_s", "Recon start timeout", float, 900.0, "s", (1.0, None), False, "first run downloads"),
)

"""Textured mesh from a V3R run's RGB-D bundle (the V3RSEMG TSDF + full-res projection method).

build_mesh(run_folder) fuses every bundle frame into a TSDF volume, extracts a marching-cubes
mesh, decimates it to a face budget (QEM), colours it from the ORIGINAL full-resolution keyframes
using the Solv3R cameras, and moves it into the level frame of the run, so the rescue targets
sit on it. CPU only (Open3D + NumPy). Adapted from V3RSEMG (src/v3rsemg/tsdf_fusion.py and
texture_project.py) with the camera conventions made exact for V3R bundles.
"""

from mesher.build import MeshError, MeshOptions, MeshResult, build_mesh

__all__ = ["MeshError", "MeshOptions", "MeshResult", "build_mesh"]

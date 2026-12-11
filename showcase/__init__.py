"""The Solv3R-style showcase of a run: a dense photo-real point scene, Solv3R's browser viewer and a fly-around film.

build_scene(run) turns the run's RGB-D bundle (Solv3R depth + cameras, in the level frame where the
rescue pins live) into run/solv3r/scene.ply, scene.npz (for the app and Blender) and viewer.html
(Solv3R's own stream viewer). make_film(run) renders run/solv3r/film.mp4 with Solv3R's renderer and
the rescue pins drawn on top. Uses torch on the CPU, so it runs in its own process
(python -m showcase), never inside the worker.
"""

from showcase.scene import SceneResult, ShowcaseError, build_scene

__all__ = ["SceneResult", "ShowcaseError", "build_scene"]

"""Runs INSIDE Blender (started by the V3R app): enable the add-on and load one run folder.

blender --python app/blender_open_run.py -- <run folder> <repository>
"""

import sys

import addon_utils
import bpy


def _enable_addon(repo: str) -> None:
    """Use the installed V3R add-on if it is enabled, otherwise load it from the repository."""
    if hasattr(bpy.types, "V3R_PT_main_panel"):
        return
    if repo not in sys.path:
        sys.path.insert(0, repo)
    addon_utils.enable("V3R", default_set=False)


def _frame_view() -> None:
    """Zoom the 3D view to the loaded map and switch to Material Preview so point colours show."""
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            region = next(r for r in area.regions if r.type == "WINDOW")
            area.spaces.active.shading.type = "MATERIAL"
            with bpy.context.temp_override(window=window, area=area, region=region):
                bpy.ops.view3d.view_all()
            return None
    return None


def main() -> None:
    """Load the run given after '--' on the command line."""
    run_folder, repo = sys.argv[sys.argv.index("--") + 1 :][:2]
    _enable_addon(repo)
    for name in ("Cube", "Light", "Camera"):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.v3r.load_run(directory=run_folder)
    if not bpy.app.background:
        bpy.app.timers.register(_frame_view, first_interval=0.5)


main()

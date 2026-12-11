"""Load a finished (or still running) V3R run folder into the scene: clouds, mesh, flight path, targets.

Used by the panel's "Load Run Folder" button and by the V3R desktop app's "Open in Blender".
"""

import csv
import glob
import os
import re

from bpy.props import StringProperty
from bpy.types import Operator

from ..services import reconstruction_service, rescue_area, scene_applier

_UNITS = re.compile(r"Units: \*\*(\w+)\*\*")
_TARGET_FLOATS = ("confidence", "x", "y", "z", "extent", "first_t_s", "last_t_s")


class V3R_OT_LoadRun(Operator):
    """Show a V3R run folder (point clouds, flight path, rescue targets) in the 3D view"""

    bl_idname = "v3r.load_run"
    bl_label = "Load Run Folder"
    bl_options = {"REGISTER", "UNDO"}

    directory: StringProperty(name="Run Folder", subtype="DIR_PATH")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = context.scene.v3r_settings
        folder = self.directory.rstrip("\\/")
        if settings.is_running:
            self.report({"WARNING"}, "Stop the live run first")
            return {"CANCELLED"}
        clouds = sorted(glob.glob(os.path.join(folder, "cloud", "window_*.npz")))
        if not clouds:
            self.report({"ERROR"}, f"No point clouds in {folder} (is this a V3R run folder?)")
            return {"CANCELLED"}
        scene_applier.clear_results()
        settings.targets.clear()
        settings.mesh_faces, settings.show_points = 0, True
        for path in clouds:
            window = int(re.search(r"window_(\d+)", os.path.basename(path)).group(1))
            reconstruction_service.apply_cloud_message(settings, {"window": window, "file": path})
        targets = _read_targets(os.path.join(folder, "targets", "targets.csv"))
        for message in targets:
            scene_applier.apply_target(message, settings.marker_size)
            reconstruction_service.upsert_target_item(settings, message)
        settings.dense_points = 0
        reconstruction_service.apply_dense_file(settings, os.path.join(folder, "solv3r", "scene.npz"))
        meshed = reconstruction_service.apply_mesh_file(settings, os.path.join(folder, "mesh", "mesh.npz"))
        settings.run_folder = folder
        settings.units = _read_units(os.path.join(folder, "report.md"))
        settings.base_x = settings.base_y = 0.0
        rescue_area.load_scale(settings, folder)
        rescue_area.apply_range(settings)
        settings.state, settings.target_count = "loaded", len(targets)
        mesh_note = f", a mesh of {settings.mesh_faces} faces" if meshed else ""
        mesh_note += f", {settings.dense_points} dense Solv3R points" if settings.dense_points else ""
        settings.status_text = f"loaded {len(clouds)} map chunks{mesh_note} and {len(targets)} targets"
        return {"FINISHED"}


def _read_targets(path):
    """Return target messages from targets.csv (empty when the run has not written it yet)."""
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    messages = []
    for row in rows:
        message = dict(row)
        message["target_id"], message["sightings"] = int(row["target_id"]), int(row["sightings"])
        message.update({key: float(row[key]) for key in _TARGET_FLOATS})
        messages.append(message)
    return messages


def _read_units(path):
    """Return the units label from report.md, or 'relative' when it is not there yet."""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            match = _UNITS.search(handle.read())
        if match:
            return match.group(1)
    return "relative"

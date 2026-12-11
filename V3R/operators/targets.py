"""Operators for the rescue workflow: focus a target, open its snapshot, open the run, clear, probe."""

import os

import bpy
from bpy.props import IntProperty
from bpy.types import Operator

from ..services import scene_applier, stream_probe


class V3R_OT_FocusTarget(Operator):
    """Select a rescue target and frame it in the 3D viewport"""

    bl_idname = "v3r.focus_target"
    bl_label = "Focus Target"
    bl_options = {"REGISTER"}

    target_id: IntProperty(name="Target ID", default=-1)

    def execute(self, context):
        settings = context.scene.v3r_settings
        target_id = self.target_id
        if target_id < 0 and 0 <= settings.target_index < len(settings.targets):
            target_id = settings.targets[settings.target_index].target_id
        obj = bpy.data.objects.get(f"V3R_target_{target_id:04d}")
        if obj is None:
            self.report({"WARNING"}, "Target not in the scene yet")
            return {"CANCELLED"}
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        area = next((a for a in context.screen.areas if a.type == "VIEW_3D"), None)
        region = next((r for r in area.regions if r.type == "WINDOW"), None) if area else None
        if region is not None:
            with context.temp_override(area=area, region=region):
                bpy.ops.view3d.view_selected()
        return {"FINISHED"}


class V3R_OT_OpenSnapshot(Operator):
    """Open the best camera snapshot of the active rescue target"""

    bl_idname = "v3r.open_snapshot"
    bl_label = "Open Snapshot"

    def execute(self, context):
        settings = context.scene.v3r_settings
        if not 0 <= settings.target_index < len(settings.targets):
            return {"CANCELLED"}
        path = settings.targets[settings.target_index].snapshot
        if not os.path.isfile(path):
            self.report({"WARNING"}, f"Snapshot not found: {path}")
            return {"CANCELLED"}
        bpy.ops.wm.path_open(filepath=path)
        return {"FINISHED"}


class V3R_OT_OpenRunFolder(Operator):
    """Open the run folder (report.md, targets.csv, debug images)"""

    bl_idname = "v3r.open_run_folder"
    bl_label = "Open Run Folder"

    def execute(self, context):
        folder = context.scene.v3r_settings.run_folder
        if not os.path.isdir(folder):
            self.report({"WARNING"}, "No run folder yet")
            return {"CANCELLED"}
        bpy.ops.wm.path_open(filepath=folder)
        return {"FINISHED"}


class V3R_OT_ClearResults(Operator):
    """Delete all V3R point clouds, markers and the flight path from the scene"""

    bl_idname = "v3r.clear_results"
    bl_label = "Clear Results"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.v3r_settings
        if settings.is_running:
            self.report({"WARNING"}, "Stop the run first")
            return {"CANCELLED"}
        scene_applier.clear_results()
        settings.targets.clear()
        return {"FINISHED"}


class V3R_OT_ProbeStream(Operator):
    """Check whether the stream link delivers video"""

    bl_idname = "v3r.probe_stream"
    bl_label = "Check Stream"

    def execute(self, context):
        stream_probe.start(context)
        return {"FINISHED"}

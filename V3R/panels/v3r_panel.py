import bpy
from bpy.types import Panel, UIList

_CATEGORY_ICONS = {
    "human": "USER",
    "animal": "OUTLINER_OB_ARMATURE",
    "tree": "OUTLINER_OB_FORCE_FIELD",
    "vehicle": "AUTO",
    "boat": "MOD_OCEAN",
    "building": "HOME",
    "hazard": "ERROR",
    "other": "QUESTION",
}
_STREAM_ICONS = {"UNKNOWN": "QUESTION", "CHECKING": "TIME", "OK": "CHECKMARK", "FAILED": "CANCEL"}


class V3R_UL_targets(UIList):
    """Rescue targets: category, id, sightings and confidence."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.label(text=item.name, icon=_CATEGORY_ICONS.get(item.category, "OBJECT_DATA"))
        row.label(text=f"x{item.sightings}  {item.confidence:.0%}")
        op = row.operator("v3r.focus_target", text="", icon="VIEWZOOM", emboss=False)
        op.target_id = item.target_id


class V3R_PT_MainPanel(Panel):
    bl_label = "V3R"
    bl_idname = "V3R_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "V3R"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.v3r_settings
        self._draw_source(layout, settings)
        self._draw_status(layout, settings)
        self._draw_targets(layout, settings)
        self._draw_rescue_tools(layout, settings)
        self._draw_settings(layout, settings)

    def _draw_source(self, layout, settings):
        col = layout.column(align=True)
        row = col.row(align=True)
        row.label(text="Video Path:")
        row.operator("v3r.select_video", text="Open File", icon="FILE_FOLDER")
        if settings.video_path:
            col.label(text=settings.video_path, icon="FILE")
        row = col.row(align=True)
        row.prop(settings, "stream_link", text="Stream Link")
        row.operator("v3r.probe_stream", text="", icon=_STREAM_ICONS.get(settings.stream_state, "QUESTION"))
        if settings.stream_message:
            col.label(text=settings.stream_message)
        col.prop(settings, "flight_altitude_m")
        row = col.row()
        row.scale_y = 1.4
        if settings.is_running:
            row.alert = True
            row.operator("v3r.toggle_reconstruction", text="Stop", icon="PAUSE")
        else:
            row.operator("v3r.toggle_reconstruction", text="Start", icon="PLAY")

    def _draw_status(self, layout, settings):
        box = layout.box()
        box.label(text=f"State: {settings.state}  ({settings.units or 'units pending'})", icon="INFO")
        if settings.status_text:
            box.label(text=settings.status_text)
        grid = box.grid_flow(columns=2, align=True)
        grid.label(text=f"Frames: {settings.frames_read}")
        grid.label(text=f"Keyframes: {settings.keyframes}")
        grid.label(text=f"Windows: {settings.windows_done}")
        grid.label(text=f"Rejected: {settings.windows_rejected}")
        if settings.mesh_faces:
            row = box.row(align=True)
            row.prop(settings, "show_mesh", text=f"Mesh ({settings.mesh_faces} faces)", icon="MESH_DATA", toggle=True)
            points = f"Points ({settings.dense_points // 1000}k dense)" if settings.dense_points else "Points"
            row.prop(settings, "show_points", text=points, icon="POINTCLOUD_DATA", toggle=True)
        box.operator("v3r.load_run", icon="IMPORT")
        row = box.row(align=True)
        row.operator("v3r.open_run_folder", icon="FILE_FOLDER")
        row.operator("v3r.clear_results", icon="TRASH")

    def _draw_targets(self, layout, settings):
        header, body = layout.panel("V3R_PT_targets_panel", default_closed=False)
        header.label(text=f"Rescue Targets ({len(settings.targets)})", icon="ERROR")
        if not body:
            return
        body.template_list("V3R_UL_targets", "", settings, "targets", settings, "target_index", rows=6)
        if 0 <= settings.target_index < len(settings.targets):
            item = settings.targets[settings.target_index]
            x, y, z = item.position
            from ..services import rescue_area

            body.label(text=f"{item.label}: {rescue_area.distance_text(settings, item.position)} from base")
            body.label(text=f"height {z:.1f} {settings.units}, last seen {item.last_seen_s:.0f} s")
            row = body.row(align=True)
            row.operator("v3r.focus_target", text="Focus", icon="VIEWZOOM").target_id = item.target_id
            row.operator("v3r.open_snapshot", text="Snapshot", icon="IMAGE_DATA")

    def _draw_rescue_tools(self, layout, settings):
        header, body = layout.panel("V3R_PT_rescue_tools", default_closed=False)
        header.label(text="Rescue Tools", icon="TRACKING")
        if not body:
            return
        row = body.row(align=True)
        row.operator("v3r.set_base", icon="PIVOT_CURSOR")
        row.prop(settings, "range_m", text="Range (m)")
        if settings.range_summary:
            body.label(text=settings.range_summary, icon="INFO")
        if settings.scale_source == "none":
            body.label(text="No metres yet: enter the drone height, or use Scale in the V3R app", icon="INFO")
        row = body.row(align=True)
        row.operator("v3r.plan_route", text="Plan Route (people)", icon="CURVE_PATH").include_animals = False
        row.operator("v3r.plan_route", text="+ Animals").include_animals = True
        row.operator("v3r.clear_route", text="", icon="X")
        if settings.route_summary:
            body.label(text=settings.route_summary, icon="INFO")
        row = body.row(align=True)
        row.prop(settings, "show_flood", text="Flood Level", icon="MOD_OCEAN", toggle=True)
        sub = row.row(align=True)
        sub.enabled = settings.show_flood
        sub.prop(settings, "flood_level", text=f"Water ({settings.units or 'units'})")
        if settings.flood_summary:
            body.label(text=settings.flood_summary, icon="ERROR")
        body.label(text="Measure distances: Measure tool (ruler) in the left toolbar", icon="DRIVER_DISTANCE")

    def _draw_settings(self, layout, settings):
        header, body = layout.panel("V3R_PT_settings_panel", default_closed=True)
        header.label(text="Settings")
        if not body:
            return
        row = body.row(align=True)
        row.operator("v3r.apply_preset", text="Laptop Preset", icon="DESKTOP").preset = "LAPTOP"
        row.operator("v3r.apply_preset", text="Desktop Preset", icon="WINDOW").preset = "DESKTOP"
        body.prop(settings, "debug_mode", text="Debug Mode")
        body.prop(settings, "stm_frames", text="STM Frames")
        body.prop(settings, "keyframe_interval_s")
        body.prop(settings, "dvlt_device")
        body.prop(settings, "dvlt_image_size")
        body.prop(settings, "dvlt_steps")
        body.prop(settings, "compute_backend")
        body.prop(settings, "detector_conf", slider=True)
        body.prop(settings, "point_size")
        body.prop(settings, "marker_size")

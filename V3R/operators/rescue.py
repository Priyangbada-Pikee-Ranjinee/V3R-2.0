"""Operators for the rescue tools: plan a route through the targets, clear it, set the rescue base."""

from bpy.props import BoolProperty
from bpy.types import Operator

from ..services import rescue_area, rescue_tools


class V3R_OT_PlanRoute(Operator):
    """Draw the nearest-first route from the drone's start point through the targets, with distances"""

    bl_idname = "v3r.plan_route"
    bl_label = "Plan Rescue Route"
    bl_options = {"REGISTER", "UNDO"}

    include_animals: BoolProperty(name="Include animals", default=False)

    def execute(self, context):
        settings = context.scene.v3r_settings
        categories = {"human", "animal"} if self.include_animals else {"human"}
        stops, total, walked = rescue_tools.plan_route(settings, categories)
        if stops == 0:
            self.report({"WARNING"}, "No targets to visit yet (load a run first)")
            return {"CANCELLED"}
        around = ", around obstacles" if walked else ""
        settings.route_summary = f"Route: {stops} stops, {rescue_tools._length(settings, total)} in total{around}"
        self.report({"INFO"}, settings.route_summary)
        return {"FINISHED"}


class V3R_OT_ClearRoute(Operator):
    """Remove the rescue route and its labels"""

    bl_idname = "v3r.clear_route"
    bl_label = "Clear Route"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        rescue_tools.remove_route()
        context.scene.v3r_settings.route_summary = ""
        return {"FINISHED"}


class V3R_OT_SetBase(Operator):
    """Put the rescue base (where the team stands) at the 3D cursor; distances and the range ring use it"""

    bl_idname = "v3r.set_base"
    bl_label = "Set Base at 3D Cursor"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.v3r_settings
        rescue_area.set_base(settings, context.scene.cursor.location)
        self.report({"INFO"}, f"Rescue base at ({settings.base_x:.1f}, {settings.base_y:.1f})")
        return {"FINISHED"}

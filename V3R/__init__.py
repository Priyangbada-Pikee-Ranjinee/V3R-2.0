bl_info = {
    "name": "V3R",
    "author": "V3R",
    "version": (2, 0, 0),
    "blender": (5, 2, 0),
    "location": "View3D > Sidebar > V3R",
    "description": "Live drone 3D mapping (Deja View) with YOLO rescue-target detection",
    "warning": "",
    "doc_url": "",
    "category": "3D View",
}

import bpy
from bpy.types import Scene

from .operators.load_run import V3R_OT_LoadRun
from .operators.presets import V3R_OT_ApplyPreset
from .operators.reconstruction import V3R_OT_ToggleReconstruction
from .operators.rescue import V3R_OT_ClearRoute, V3R_OT_PlanRoute, V3R_OT_SetBase
from .operators.select_video import V3R_OT_SelectVideo
from .operators.targets import (
    V3R_OT_ClearResults,
    V3R_OT_FocusTarget,
    V3R_OT_OpenRunFolder,
    V3R_OT_OpenSnapshot,
    V3R_OT_ProbeStream,
)
from .panels.v3r_panel import V3R_PT_MainPanel, V3R_UL_targets
from .preferences import V3RPreferences
from .properties.v3r_settings import V3RSettings, V3RTargetItem
from .services import reconstruction_service

_CLASSES = (
    V3RPreferences,
    V3RTargetItem,
    V3RSettings,
    V3R_OT_SelectVideo,
    V3R_OT_ToggleReconstruction,
    V3R_OT_FocusTarget,
    V3R_OT_OpenSnapshot,
    V3R_OT_OpenRunFolder,
    V3R_OT_ClearResults,
    V3R_OT_ProbeStream,
    V3R_OT_ApplyPreset,
    V3R_OT_LoadRun,
    V3R_OT_PlanRoute,
    V3R_OT_ClearRoute,
    V3R_OT_SetBase,
    V3R_UL_targets,
    V3R_PT_MainPanel,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    Scene.v3r_settings = bpy.props.PointerProperty(type=V3RSettings)


def unregister():
    reconstruction_service.shutdown()
    del Scene.v3r_settings
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()

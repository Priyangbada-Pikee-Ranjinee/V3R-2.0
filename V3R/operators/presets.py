"""Hardware presets: one click sets Deja View and detector settings for the machine running V3R."""

from bpy.props import EnumProperty
from bpy.types import Operator

# Integrated GPU with ~4 GB borrowed from 8 GB RAM (e.g. Ryzen 5 4600H laptop) vs 8 GB desktop GPU (RX 5700 XT).
PRESETS = {
    "LAPTOP": {"stm_frames": 4, "dvlt_image_size": 336, "dvlt_steps": 6, "keyframe_interval_s": 1.5},
    "DESKTOP": {"stm_frames": 8, "dvlt_image_size": 448, "dvlt_steps": 8, "keyframe_interval_s": 1.0},
}


class V3R_OT_ApplyPreset(Operator):
    """Set window size, image size, loop steps and keyframe interval for this computer"""

    bl_idname = "v3r.apply_preset"
    bl_label = "Apply Hardware Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        name="Preset",
        items=[
            ("LAPTOP", "Laptop (integrated GPU, 8 GB)", "4 frames, 336 px, 6 steps, 1.5 s interval"),
            ("DESKTOP", "Desktop (8 GB GPU)", "8 frames, 448 px, 8 steps, 1.0 s interval"),
        ],
        default="LAPTOP",
    )

    def execute(self, context):
        settings = context.scene.v3r_settings
        if settings.is_running:
            self.report({"WARNING"}, "Stop the run before changing presets")
            return {"CANCELLED"}
        for key, value in PRESETS[self.preset].items():
            setattr(settings, key, value)
        self.report({"INFO"}, f"Applied {self.preset.lower()} preset")
        return {"FINISHED"}

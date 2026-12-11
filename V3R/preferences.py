"""Add-on preferences: where the worker environment, the repository and the models are."""

from bpy.props import StringProperty
from bpy.types import AddonPreferences


class V3RPreferences(AddonPreferences):
    bl_idname = __package__

    python_path: StringProperty(
        name="Worker Python",
        description="python.exe of the V3R environment (created by scripts/setup_windows.ps1)",
        subtype="FILE_PATH",
        default="",
    )
    repo_path: StringProperty(
        name="V3R Repository",
        description="Folder that contains worker/ and recon_server/",
        subtype="DIR_PATH",
        default="",
    )
    runs_path: StringProperty(
        name="Runs Folder",
        description="Where run folders are written (default: <repository>/runs)",
        subtype="DIR_PATH",
        default="",
    )
    detector_model: StringProperty(
        name="Detector Model",
        description="YOLO ONNX file (scripts/export_detector.py writes models/yolo_rescue.onnx)",
        subtype="FILE_PATH",
        default="",
    )
    class_map: StringProperty(
        name="Class Map",
        description="Optional label -> category JSON (default worker/rescue_classes.json)",
        subtype="FILE_PATH",
        default="",
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "python_path")
        layout.prop(self, "repo_path")
        layout.prop(self, "runs_path")
        layout.prop(self, "detector_model")
        layout.prop(self, "class_map")

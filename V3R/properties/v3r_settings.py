import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import PropertyGroup


def _point_size_changed(self, context):
    from ..services import scene_applier

    scene_applier.set_point_size(self.point_size)


def _flood_changed(self, context):
    from ..services import rescue_tools

    below = rescue_tools.set_flood_level(self)
    self.flood_summary = f"{below} people below the water level" if self.show_flood else ""


def _layers_changed(self, context):
    from ..services import scene_applier

    scene_applier.show_layers(self.show_points, self.show_mesh)


def _range_changed(self, context):
    from ..services import rescue_area

    outside = rescue_area.apply_range(self)
    self.range_summary = f"{outside} targets outside {self.range_m:.0f} m" if self.range_m > 0 else ""


def _stream_link_changed(self, context):
    from ..services import stream_probe

    stream_probe.start(context)


class V3RTargetItem(PropertyGroup):
    """One rescue target shown in the panel list (name is the display label)."""

    target_id: IntProperty(name="Target ID")
    category: StringProperty(name="Category")
    label: StringProperty(name="Detector Label")
    confidence: FloatProperty(name="Confidence")
    sightings: IntProperty(name="Sightings")
    position: FloatVectorProperty(name="Position", size=3)
    last_seen_s: FloatProperty(name="Last Seen (s)")
    snapshot: StringProperty(name="Snapshot", subtype="FILE_PATH")


class V3RSettings(PropertyGroup):
    """V3R addon settings stored on the scene."""

    video_path: StringProperty(
        name="Video Path",
        description="Path to the drone video file used for 3D reconstruction",
        default="",
        subtype="FILE_PATH",
    )
    stream_link: StringProperty(
        name="Stream Link",
        description="Live drone stream URL (rtsp://, rtmp://, udp://, http://). Overrides the video file",
        default="",
        update=_stream_link_changed,
    )
    stream_state: EnumProperty(
        name="Stream State",
        items=[
            ("UNKNOWN", "Unknown", ""),
            ("CHECKING", "Checking", ""),
            ("OK", "Connected", ""),
            ("FAILED", "Failed", ""),
        ],
        default="UNKNOWN",
    )
    stream_message: StringProperty(name="Stream Message", default="")
    is_running: BoolProperty(name="Running", default=False)
    debug_mode: BoolProperty(
        name="Debug Mode",
        description="Write every debug image (boxed keyframes, PLY clouds) to the run folder",
        default=False,
    )
    flight_altitude_m: FloatProperty(
        name="Flight Altitude (m)",
        description="Height above ground from the flight controller. 0 = map in relative units, not metres",
        default=0.0,
        min=0.0,
        max=2000.0,
    )
    stm_frames: IntProperty(
        name="STM Frames",
        description="Short Term Memory: frames Deja View reconstructs together in one window",
        default=8,
        min=3,
        max=32,
    )
    keyframe_interval_s: FloatProperty(
        name="Keyframe Interval (s)",
        description="Time between frames sent to Deja View; more parallax with a larger interval",
        default=1.0,
        min=0.05,
        max=30.0,
    )
    dvlt_device: EnumProperty(
        name="Deja View Device",
        items=[("directml", "GPU (DirectML)", "RX 5700 XT via torch-directml"), ("cpu", "CPU", "slow, for debugging")],
        default="directml",
    )
    dvlt_image_size: IntProperty(
        name="Deja View Size", description="Long side in px (multiple of 14)", default=448, min=224, max=518, step=14
    )
    dvlt_steps: IntProperty(
        name="Deja View Steps", description="Loop steps K: more = better, slower", default=8, min=1, max=32
    )
    detector_conf: FloatProperty(name="Detector Confidence", default=0.30, min=0.01, max=1.0)
    compute_backend: EnumProperty(
        name="Detector Backend",
        items=[("directml", "GPU (DirectML)", ""), ("cpu_reference", "CPU", "")],
        default="directml",
    )
    point_size: FloatProperty(name="Point Size", default=0.15, min=0.0001, soft_max=2.0, update=_point_size_changed)
    marker_size: FloatProperty(name="Marker Size", default=3.0, min=0.01, soft_max=20.0)
    show_points: BoolProperty(name="Points", description="Show the point cloud", default=True, update=_layers_changed)
    show_mesh: BoolProperty(name="Mesh", description="Show the textured mesh", default=True, update=_layers_changed)
    mesh_faces: IntProperty(name="Mesh Faces", default=0)
    dense_points: IntProperty(name="Dense Points", default=0)
    base_x: FloatProperty(name="Base X", default=0.0)
    base_y: FloatProperty(name="Base Y", default=0.0)
    range_m: FloatProperty(
        name="Range", description="Show only targets within this many metres of the base (0 = all)",
        default=0.0, min=0.0, soft_max=2000.0, step=500, update=_range_changed,
    )
    range_summary: StringProperty(name="Range Summary", default="")
    metres_per_unit: FloatProperty(name="Metres per Unit", default=1.0, min=1e-9)
    scale_source: StringProperty(name="Scale Source", default="none")
    show_flood: BoolProperty(name="Show Flood Level", default=False, update=_flood_changed)
    flood_level: FloatProperty(
        name="Water Level", default=0.5, soft_min=-5.0, soft_max=20.0, step=10, update=_flood_changed
    )
    flood_summary: StringProperty(name="Flood Summary", default="")
    route_summary: StringProperty(name="Route Summary", default="")

    # Run state written by the timer (read-only in the UI)
    state: StringProperty(name="State", default="idle")
    status_text: StringProperty(name="Status", default="")
    units: StringProperty(name="Units", default="")
    run_folder: StringProperty(name="Run Folder", subtype="DIR_PATH", default="")
    frames_read: IntProperty(name="Frames")
    keyframes: IntProperty(name="Keyframes")
    windows_done: IntProperty(name="Windows")
    windows_rejected: IntProperty(name="Rejected")
    target_count: IntProperty(name="Targets")
    targets: CollectionProperty(type=V3RTargetItem)
    target_index: IntProperty(name="Active Target", default=0)

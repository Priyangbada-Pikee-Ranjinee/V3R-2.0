"""The app's 3D VIEW tab: the dense Solv3R scene of a run, orbit with the mouse, rescue pins on top.

A small NumPy point renderer in the style of Solv3R's viewer: nearest point wins per pixel, 2x2
splats, eye-dome lighting on the log depth, navy background, the flight path in luminous blue.
Drag = orbit, Shift+drag = pan, wheel = zoom. Reads run/solv3r/scene.npz (python -m showcase).
"""

from __future__ import annotations

import base64
import math
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from app.map_render import CATEGORY_BGR

_BACKGROUND = np.array([22, 11, 6], np.float32)  # BGR #060b16
_PATH_BGR = (248, 189, 56)


@dataclass
class Orbit:
    """Camera around the scene centre: yaw/pitch in degrees, distance in scene radii, pan offset."""

    yaw: float = -30.0
    pitch: float = 35.0
    distance: float = 2.2
    pan: tuple[float, float] = (0.0, 0.0)


def render_scene(
    points: NDArray[np.float32],
    colors: NDArray[np.uint8],
    path: NDArray[np.float32],
    pins: list[tuple[str, str, NDArray[np.float64]]],
    size: tuple[int, int],
    orbit: Orbit,
) -> NDArray[np.uint8]:
    """Return a BGR image of the scene (z up) seen from the orbit camera, with the path and pins."""
    width, height = size
    image = np.empty((height, width, 3), np.float32)
    image[:] = _BACKGROUND
    if not len(points):
        return image.astype(np.uint8)
    centre = np.median(points, axis=0).astype(np.float64)
    radius = float(np.quantile(np.linalg.norm(points - centre, axis=1), 0.9)) or 1.0
    rotation, eye = _camera(centre, radius, orbit)
    focal = 0.9 * width
    u, v, z = _project(points, rotation, eye, focal, width, height)
    inside = (z > 1e-6) & (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
    order = np.argsort(-z[inside])  # far first, near last: the nearest point ends up on top
    ui, vi, zi = u[inside][order], v[inside][order], z[inside][order]
    ci = colors[inside][order][:, ::-1].astype(np.float32)
    depth = np.full((height, width), np.inf, np.float32)
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        image[vi + dv, ui + du] = ci
        depth[vi + dv, ui + du] = zi
    hit = np.isfinite(depth)
    image *= _eye_dome(depth, hit)[..., None]
    image[~hit] = _BACKGROUND
    out = image.clip(0, 255).astype(np.uint8)
    if len(path) > 1:
        pu, pv, pz = _project(path.astype(np.float64), rotation, eye, focal, width, height)
        line = np.stack([pu, pv], 1)[pz > 0].astype(np.int32)
        if len(line) > 1:
            cv2.polylines(out, [line], False, _PATH_BGR, 2, cv2.LINE_AA)
    for label, category, position in pins:
        pu, pv, pz = _project(position[None], rotation, eye, focal, width, height)
        if pz[0] > 0:
            _pin(out, (int(pu[0]), int(pv[0])), label, CATEGORY_BGR.get(category, (200, 200, 200)))
    return out


def _camera(centre: NDArray, radius: float, orbit: Orbit) -> tuple[NDArray, NDArray]:
    """Return the world-to-camera rotation (rows right, down, forward) and the eye position."""
    yaw, pitch = math.radians(orbit.yaw), math.radians(orbit.pitch)
    back = np.array([math.cos(pitch) * math.sin(yaw), -math.cos(pitch) * math.cos(yaw), math.sin(pitch)])
    target = centre + radius * np.array([orbit.pan[0], orbit.pan[1], 0.0])
    eye = target + back * orbit.distance * radius
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right) or 1.0
    down = np.cross(forward, right)
    return np.stack([right, down, forward]), eye


def _project(points: NDArray, rotation: NDArray, eye: NDArray, focal: float, width: int, height: int) -> tuple:
    """Return integer pixel u, v and depth z of points."""
    camera = (points - eye) @ rotation.T
    z = camera[:, 2]
    safe = np.where(z > 1e-6, z, 1e-6)
    u = (focal * camera[:, 0] / safe + width / 2).astype(np.int64)
    v = (focal * camera[:, 1] / safe + height / 2).astype(np.int64)
    return u, v, z


def _eye_dome(depth: NDArray, hit: NDArray) -> NDArray[np.float32]:
    """Darken depth edges (eye-dome lighting on log2 depth), as in Solv3R's renderer."""
    logz = np.where(hit, np.log2(np.where(hit, depth, 1.0)), 0.0)
    far = logz[hit].max() + 3.0 if hit.any() else 0.0
    logz = np.where(hit, logz, far)
    response = np.zeros_like(logz)
    for shift in ((0, 2), (0, -2), (2, 0), (-2, 0)):
        response += np.clip(logz - np.roll(logz, shift, axis=(0, 1)), 0.0, 1.0)
    return np.exp(-2.5 * response).astype(np.float32)


def _pin(image: NDArray[np.uint8], centre: tuple[int, int], text: str, colour: tuple[int, int, int]) -> None:
    """Draw a glowing pin with its label."""
    glow = image.copy()
    cv2.circle(glow, centre, 18, colour, -1, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35, image, 0.65, 0, dst=image)
    cv2.circle(image, centre, 7, colour, -1, cv2.LINE_AA)
    cv2.circle(image, centre, 7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, (centre[0] + 12, centre[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                cv2.LINE_AA)  # fmt: skip


def mesh_samples(
    vertices: NDArray, faces: NDArray, colors: NDArray, count: int = 500_000, seed: int = 0
) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
    """Return points spread evenly over the mesh surface (by face area) with the colour of the nearest corner,
    so the point renderer shows the mesh as a solid, filled surface."""
    vertices = np.asarray(vertices, np.float64)
    faces = np.asarray(faces, np.int64)
    colors = np.asarray(colors)
    if colors.dtype != np.uint8:
        colors = (np.clip(colors, 0.0, 1.0) * 255).astype(np.uint8) if colors.max() <= 1.0 else colors.astype(np.uint8)
    colors = colors[:, :3]
    if len(faces) == 0:
        return vertices.astype(np.float32), colors
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    chosen = (
        rng.choice(len(faces), size=count, p=area / area.sum())
        if area.sum() > 0
        else rng.integers(0, len(faces), count)
    )
    r1, r2 = rng.random(count), rng.random(count)
    flip = r1 + r2 > 1.0
    r1[flip], r2[flip] = 1.0 - r1[flip], 1.0 - r2[flip]
    weights = np.stack([1.0 - r1 - r2, r1, r2], 1)
    corners = np.stack([a[chosen], b[chosen], c[chosen]], 1)
    points = (corners * weights[..., None]).sum(1)
    nearest = faces[chosen, weights.argmax(1)]
    return points.astype(np.float32), colors[nearest]


class SceneView:
    """The 3D VIEW tab widget: holds the loaded scene and the orbit, redraws on mouse input."""

    def __init__(self, parent: tk.Misc, message: str, pins: Callable[[], list[tuple[str, str, NDArray]]]) -> None:
        """Create the view; pins() returns (label, category, xyz) of the targets to draw."""
        self.label = tk.Label(parent, bg="#060b16", fg="#8aa0c6", text=message, cursor="fleur", bd=0)
        self.label.pack(fill="both", expand=True, padx=1, pady=(0, 1))
        self.pins, self.orbit = pins, Orbit()
        self.folder: Path | None = None
        self.points = np.zeros((0, 3), np.float32)
        self.colors = np.zeros((0, 3), np.uint8)
        self.path = np.zeros((0, 3), np.float32)
        self.layers: dict[str, tuple[NDArray, NDArray]] = {}
        self.mode = "points"
        self._drag: tuple[int, int, Orbit, bool] | None = None
        self._photo: tk.PhotoImage | None = None
        self._pending = False
        self.label.bind("<ButtonPress-1>", lambda e: self._press(e, False))
        self.label.bind("<Shift-ButtonPress-1>", lambda e: self._press(e, True))
        self.label.bind("<B1-Motion>", self._motion)
        self.label.bind("<ButtonRelease-1>", lambda _e: setattr(self, "_drag", None))
        self.label.bind("<MouseWheel>", lambda e: self.zoom(0.85 if e.delta > 0 else 1 / 0.85))
        self.label.bind("<Button-4>", lambda _e: self.zoom(0.85))
        self.label.bind("<Button-5>", lambda _e: self.zoom(1 / 0.85))
        self.label.bind("<Configure>", lambda _e: self.schedule())

    def load(self, folder: Path, keep_view: bool = False) -> bool:
        """Load the run's dense scene (solv3r/scene.npz) and its mesh (mesh/mesh.npz); True if either exists."""
        scene, mesh = folder / "solv3r" / "scene.npz", folder / "mesh" / "mesh.npz"
        self.layers = {}
        if scene.is_file():
            with np.load(scene) as data:
                self.layers["points"] = (data["points"], data["colors"])
                self.path = data["cameras"]
        if mesh.is_file():
            with np.load(mesh) as data:
                self.layers["mesh"] = mesh_samples(data["vertices"], data["faces"], data["colors"])
        if not self.layers:
            return False
        if self.mode not in self.layers:
            self.mode = next(iter(self.layers))
        same = keep_view and self.folder == folder
        self.folder, self.orbit = folder, self.orbit if same else Orbit()
        self.show(self.mode)
        return True

    def show(self, mode: str) -> bool:
        """Show the 'points' (dense Solv3R scene) or the 'mesh' layer; False when the run has no such layer."""
        if mode not in self.layers:
            return False
        self.mode = mode
        self.points, self.colors = self.layers[mode]
        self.schedule()
        return True

    def clear(self, message: str) -> None:
        """Forget the shown scene (a new run started) and show a message instead."""
        self.points = np.zeros((0, 3), np.float32)
        self.colors = np.zeros((0, 3), np.uint8)
        self.path = np.zeros((0, 3), np.float32)
        self.layers = {}
        self.folder = None
        self._photo = None
        self.label.config(image="", text=message)

    def reset(self) -> None:
        """Return to the starting view."""
        self.orbit = Orbit()
        self.schedule()

    def zoom(self, factor: float) -> None:
        """Move the camera closer (factor < 1) or farther."""
        self.orbit.distance = min(max(self.orbit.distance * factor, 0.3), 8.0)
        self.schedule()

    def schedule(self) -> None:
        """Redraw soon (mouse moves are merged into one render)."""
        if not self._pending:
            self._pending = True
            self.label.after(40, self.draw)

    def draw(self) -> None:
        """Render at the label's size."""
        self._pending = False
        if not len(self.points):
            return
        size = (max(self.label.winfo_width(), 200), max(self.label.winfo_height(), 150))
        image = render_scene(self.points, self.colors, self.path, self.pins(), size, self.orbit)
        ok, png = cv2.imencode(".png", image)
        if ok:
            photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode("ascii"), format="png")
            self._photo = photo
            self.label.config(image=photo, text="")

    def _press(self, event: tk.Event, pan: bool) -> None:
        self._drag = (event.x, event.y, Orbit(**vars(self.orbit)), pan)

    def _motion(self, event: tk.Event) -> None:
        if self._drag is None:
            return
        x0, y0, start, pan = self._drag
        dx, dy = event.x - x0, event.y - y0
        if pan:
            scale = start.distance / max(self.label.winfo_width(), 1)
            yaw = math.radians(start.yaw)
            right, forward = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))
            px = start.pan[0] - scale * (dx * right[0] - dy * forward[0])
            py = start.pan[1] - scale * (dx * right[1] - dy * forward[1])
            self.orbit.pan = (px, py)
        else:
            self.orbit.yaw = start.yaw + dx * 0.4
            self.orbit.pitch = min(max(start.pitch + dy * 0.3, 5.0), 89.0)
        self.schedule()

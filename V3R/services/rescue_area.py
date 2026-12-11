"""Rescue area in Blender: base point, range ring, metres from a two-point scale, routes around obstacles.

Mirrors core/rescue_geo.py (the add-on does not import core, D-015). The base is where the
rescue team stands (default: ground under the drone's first position). scale.json (written by
the app's Scale tool) sets metres per map unit; Blender's scene unit scale is set to it, so the
Measure tool shows real metres too. mesh/heightmap.npz (from the mesher) gives the obstacle grid
that routes avoid (A* on free ground). Main thread only.
"""

import heapq
import json
import math
import os

import bpy
import numpy as np

from . import scene_applier

RING_NAME = "V3R_range_ring"
BASE_NAME = "V3R_base"
_GRID_CACHE = {}


def load_scale(settings, folder):
    """Read run/scale.json (if any) and apply it to the panel and the scene's unit scale."""
    settings.metres_per_unit, settings.scale_source = 1.0, "flight height" if settings.units == "m" else "none"
    path = os.path.join(folder, "scale.json")
    if settings.units != "m" and os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        settings.metres_per_unit, settings.scale_source = float(data["metres_per_unit"]), "two points"
    unit = bpy.context.scene.unit_settings
    unit.system, unit.length_unit = "METRIC", "METERS"
    unit.scale_length = settings.metres_per_unit if settings.scale_source != "none" else 1.0


def distance_text(settings, position):
    """Return 'distance, clock direction' from the base to a position, in metres when known."""
    dx, dy = position[0] - settings.base_x, position[1] - settings.base_y
    units = math.hypot(dx, dy)
    if settings.scale_source == "none":
        text = f"{units:.2f} u"
    else:
        text = f"{units * settings.metres_per_unit:.1f} m"
    if units < 1e-9:
        return text
    hour = int(((math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0 + 15.0) // 30.0) % 12
    return f"{text}, {12 if hour == 0 else hour} o'clock"


def set_base(settings, location):
    """Put the rescue base at a location (e.g. the 3D cursor) and redraw the base mark and ring."""
    settings.base_x, settings.base_y = float(location[0]), float(location[1])
    apply_range(settings)


def apply_range(settings):
    """Draw the base mark and the range ring; hide target pins outside the range."""
    _base_mark(settings)
    ring = bpy.data.objects.get(RING_NAME)
    radius = settings.range_m / settings.metres_per_unit if settings.scale_source != "none" else 0.0
    if radius <= 0.0:
        if ring is not None:
            ring.hide_viewport = ring.hide_render = True
        outside = set()
    else:
        ring = ring or _make_ring(settings)
        ring.hide_viewport = ring.hide_render = False
        ring.location = (settings.base_x, settings.base_y, settings.marker_size * 0.2)
        ring.scale = (radius, radius, 1.0)
        outside = {
            t.target_id
            for t in settings.targets
            if math.hypot(t.position[0] - settings.base_x, t.position[1] - settings.base_y) > radius
        }
    for target in settings.targets:
        obj = bpy.data.objects.get(f"V3R_target_{target.target_id:04d}")
        if obj is not None:
            obj.hide_viewport = target.target_id in outside
    return len(outside)


def heightmap(folder):
    """Return the obstacle grid of a run (cached), or None when the mesher has not made one."""
    path = os.path.join(folder, "mesh", "heightmap.npz") if folder else ""
    if not path or not os.path.isfile(path):
        return None
    stamp = os.path.getmtime(path)
    if _GRID_CACHE.get(path, (None,))[0] != stamp:
        with np.load(path) as data:
            grid = {key: data[key] for key in ("origin", "cell", "ground", "obstacle", "known")}
        _GRID_CACHE[path] = (stamp, grid)
    return _GRID_CACHE[path][1]


def walk(grid, start, goal):
    """Return (points, length) of the shortest 8-connected path over free ground, or None if blocked."""
    origin, cell = grid["origin"], float(grid["cell"])
    blocked = grid["obstacle"] | ~grid["known"]
    rows, cols = blocked.shape
    a, b = _cell(origin, cell, start, rows, cols), _cell(origin, cell, goal, rows, cols)
    blocked = blocked.copy()
    blocked[a], blocked[b] = False, False  # a person on a roof is still a destination
    came, cost, queue = {a: None}, {a: 0.0}, [(0.0, a)]
    while queue:
        _, here = heapq.heappop(queue)
        if here == b:
            break
        for dr, dc, step in _STEPS:
            nxt = (here[0] + dr, here[1] + dc)
            if not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols) or blocked[nxt]:
                continue
            new = cost[here] + step
            if new < cost.get(nxt, math.inf):
                cost[nxt], came[nxt] = new, here
                heapq.heappush(queue, (new + math.hypot(nxt[0] - b[0], nxt[1] - b[1]), nxt))
    if b not in came:
        return None
    path, node = [], b
    while node is not None:
        path.append(node)
        node = came[node]
    path.reverse()
    ground = grid["ground"]
    points = [
        np.array([origin[0] + (c + 0.5) * cell, origin[1] + (r + 0.5) * cell, float(ground[r, c])]) for r, c in path
    ]
    points[0], points[-1] = np.array(start, float), np.array(goal, float)
    return points, cost[b] * cell


_STEPS = [(dr, dc, math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]


def _cell(origin, cell, point, rows, cols):
    """Return the (row, col) of a world point, clipped to the grid."""
    col = int(min(max((point[0] - origin[0]) / cell, 0), cols - 1))
    row = int(min(max((point[1] - origin[1]) / cell, 0), rows - 1))
    return row, col


def _make_ring(settings):
    """Create a unit-radius white circle curve (scaled to the range)."""
    curve = bpy.data.curves.new(RING_NAME, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = settings.marker_size * 0.04
    spline = curve.splines.new("POLY")
    angles = np.linspace(0, 2 * np.pi, 97)
    spline.points.add(len(angles) - 1)
    spline.points.foreach_set("co", np.array([(np.cos(a), np.sin(a), 0, 1) for a in angles], np.float32).ravel())
    obj = bpy.data.objects.new(RING_NAME, curve)
    from .rescue_tools import _emission_material

    curve.materials.append(_emission_material("V3R_ring", (1.0, 1.0, 1.0, 1.0)))
    scene_applier.collection(scene_applier.ROOT).objects.link(obj)
    obj.show_in_front = True
    return obj


def _base_mark(settings):
    """Show the rescue base as a white plain-axes empty."""
    obj = bpy.data.objects.get(BASE_NAME)
    if obj is None:
        obj = bpy.data.objects.new(BASE_NAME, None)
        obj.empty_display_type = "PLAIN_AXES"
        scene_applier.collection(scene_applier.ROOT).objects.link(obj)
    obj.empty_display_size = settings.marker_size * 1.5
    obj.location = (settings.base_x, settings.base_y, 0.0)

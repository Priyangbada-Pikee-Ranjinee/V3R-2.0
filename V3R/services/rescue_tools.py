"""Rescue planning tools in Blender: a nearest-first route to the targets and a flood-level surface.

The route starts at the rescue base (default: ground under the drone's first position) and visits
the chosen targets nearest-first, labelling each stop with its leg distance. When the run has an
obstacle grid (mesh/heightmap.npz) each leg walks around buildings, walls and rubble (A*);
otherwise legs are straight. The flood surface is a translucent plane at a chosen height;
targets below it are counted. Main thread only.
"""

import bpy
import numpy as np

from . import rescue_area, scene_applier

ROUTE_NAME = "V3R_rescue_route"
FLOOD_NAME = "V3R_flood_level"
LABEL_PREFIX = "V3R_route_label_"


def plan_route(settings, categories):
    """Draw the route through every target in categories; return (stops, total distance, walked around)."""
    remove_route()
    remaining = [t for t in settings.targets if t.category in categories]
    if not remaining:
        return 0, 0.0, False
    grid = rescue_area.heightmap(settings.run_folder)
    base = np.array([settings.base_x, settings.base_y, 0.0])
    order, here, total, line, walked = [], base, 0.0, [base], False
    while remaining:
        nearest = min(remaining, key=lambda t: np.linalg.norm(np.array(t.position) - here))
        goal = np.array(nearest.position)
        path = rescue_area.walk(grid, here, goal) if grid is not None else None
        points, leg = path if path is not None else ([here, goal], float(np.linalg.norm(goal - here)))
        walked = walked or path is not None
        total += leg
        line += points[1:]
        order.append((nearest, leg))
        here = goal
        remaining.remove(nearest)
    _draw_route(line, settings.marker_size)
    for stop, (target, leg) in enumerate(order, start=1):
        _label(f"{LABEL_PREFIX}{stop:03d}", f"{stop}. {target.name}  +{_length(settings, leg)}",
               np.array(target.position), settings.marker_size)  # fmt: skip
    _label(f"{LABEL_PREFIX}000", "BASE", base, settings.marker_size)
    return len(order), total, walked


def _length(settings, units):
    """Return a route length as text (metres when the scale is known)."""
    if settings.scale_source == "none":
        return f"{units:.1f} units"
    return f"{units * settings.metres_per_unit:.1f} m"


def remove_route():
    """Delete the route curve and its labels."""
    for obj in [o for o in bpy.data.objects if o.name == ROUTE_NAME or o.name.startswith(LABEL_PREFIX)]:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            bpy.data.curves.remove(data)


def set_flood_level(settings):
    """Show the water surface at settings.flood_level and return how many people are below it."""
    obj = bpy.data.objects.get(FLOOD_NAME)
    if not settings.show_flood:
        if obj is not None:
            obj.hide_viewport = obj.hide_render = True
        return 0
    if obj is None:
        obj = _make_flood_plane()
    low, high = _map_bounds()
    centre, size = (low + high) / 2.0, (high - low) * 1.3
    obj.hide_viewport = obj.hide_render = False
    obj.location = (float(centre[0]), float(centre[1]), settings.flood_level)
    obj.scale = (max(float(size[0]), 1.0) / 2.0, max(float(size[1]), 1.0) / 2.0, 1.0)
    return sum(1 for t in settings.targets if t.category == "human" and t.position[2] < settings.flood_level)


def _draw_route(points, marker_size):
    """Create the route as a thick yellow poly curve slightly above the ground."""
    curve = bpy.data.curves.new(ROUTE_NAME, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = marker_size * 0.06
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    lift = marker_size * 0.3
    spline.points.foreach_set("co", np.array([(p[0], p[1], p[2] + lift, 1.0) for p in points], np.float32).ravel())
    obj = bpy.data.objects.new(ROUTE_NAME, curve)
    obj.color = (1.0, 0.85, 0.1, 1.0)
    curve.materials.append(_emission_material("V3R_route", (1.0, 0.85, 0.1, 1.0)))
    scene_applier.collection(scene_applier.ROOT).objects.link(obj)
    obj.show_in_front = True


def _label(name, text, position, marker_size):
    """Create a flat text label above a point."""
    font = bpy.data.curves.new(name, "FONT")
    font.body = text
    font.size = marker_size * 0.7
    obj = bpy.data.objects.new(name, font)
    obj.location = (float(position[0]) + marker_size * 0.5, float(position[1]), float(position[2]) + marker_size * 1.3)
    font.materials.append(_emission_material("V3R_label", (1.0, 1.0, 1.0, 1.0)))
    scene_applier.collection(scene_applier.ROOT).objects.link(obj)
    obj.show_in_front = True


def _make_flood_plane():
    """Create the translucent blue water plane (2 x 2 units, scaled to the map later)."""
    mesh = bpy.data.meshes.new(FLOOD_NAME)
    mesh.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    material = bpy.data.materials.get("V3R_water") or bpy.data.materials.new("V3R_water")
    material.diffuse_color = (0.1, 0.45, 1.0, 0.45)
    principled = material.node_tree.nodes.get("Principled BSDF") if material.node_tree else None
    if principled is not None:
        principled.inputs["Base Color"].default_value = (0.05, 0.35, 0.9, 1.0)
        principled.inputs["Alpha"].default_value = 0.45
    if hasattr(material, "surface_render_method"):
        material.surface_render_method = "BLENDED"
    mesh.materials.append(material)
    obj = bpy.data.objects.new(FLOOD_NAME, mesh)
    obj.color = (0.1, 0.45, 1.0, 0.45)
    scene_applier.collection(scene_applier.ROOT).objects.link(obj)
    return obj


def _map_bounds():
    """Return (low, high) corners of all V3R point clouds and targets in world space."""
    chunks = []
    for obj in bpy.data.objects:
        if obj.name.startswith("V3R_cloud_") and len(obj.data.vertices):
            coords = np.empty(len(obj.data.vertices) * 3, np.float32)
            obj.data.vertices.foreach_get("co", coords)
            local = coords.reshape(-1, 3)
            matrix = np.array(obj.matrix_world)
            chunks.append(local @ matrix[:3, :3].T + matrix[:3, 3])
    chunks += [np.array([tuple(o.location)]) for o in bpy.data.objects if o.name.startswith("V3R_target_")]
    if not chunks:
        return np.array([-10.0, -10.0, 0.0]), np.array([10.0, 10.0, 0.0])
    array = np.vstack(chunks)
    return array.min(axis=0), array.max(axis=0)


def _emission_material(name, colour):
    """Return a glowing material so lines and labels stay readable in Material Preview."""
    material = bpy.data.materials.get(name)
    if material is not None:
        return material
    material = bpy.data.materials.new(name)
    material.diffuse_color = colour
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    emission, output = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    emission.inputs["Color"].default_value = colour
    emission.inputs["Strength"].default_value = 2.0
    links.new(emission.outputs[0], output.inputs[0])
    return material

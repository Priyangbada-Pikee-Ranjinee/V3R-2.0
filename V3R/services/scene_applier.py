"""Apply worker messages to the Blender scene: point-cloud chunks, flight path, rescue targets.

Runs only on the main thread (from the timer). Every V3R object lives in the "V3R" collection
with stable names (V3R_cloud_0003, V3R_target_0007) so updates replace data instead of
duplicating objects. This module does NOT start processes or read the worker's stdout.
"""

import bpy
import numpy as np

ROOT = "V3R"
CLOUDS = "V3R Point Cloud"
MESHES = "V3R Mesh"
MESH_NAME = "V3R_mesh"
MESH_MATERIAL = "V3R_MeshColor"
TARGETS = "V3R Rescue Targets"
POINTS_GROUP = "V3R_Points"
POINT_MATERIAL = "V3R_PointColor"
PATH_NAME = "V3R_flight_path"
COLOR_ATTRIBUTE = "Col"

CATEGORY_COLORS = {
    "human": (1.0, 0.08, 0.05, 1.0),
    "animal": (1.0, 0.65, 0.0, 1.0),
    "tree": (0.1, 0.75, 0.2, 1.0),
    "vehicle": (0.15, 0.45, 1.0, 1.0),
    "boat": (0.0, 0.85, 0.9, 1.0),
    "building": (0.75, 0.76, 0.8, 1.0),
    "hazard": (0.8, 0.2, 0.9, 1.0),
    "other": (0.9, 0.9, 0.2, 1.0),
}
FALLBACK_COLOR = (0.8, 0.8, 0.8, 1.0)


def collection(name, parent=None):
    """Return the named collection, creating and linking it under parent (or the scene) if needed."""
    found = bpy.data.collections.get(name)
    if found is None:
        found = bpy.data.collections.new(name)
        (parent.children if parent else bpy.context.scene.collection.children).link(found)
    return found


def apply_cloud(scene, window, path, point_size, name=None, extend_path=True):
    """Create the point-cloud object of one window, extend the flight path; return the flight height (0 if unknown)."""
    with np.load(path) as data:
        points = data["points"].astype(np.float32)
        colors = data["colors"].astype(np.float32) / 255.0
        cameras = data["cameras"].astype(np.float32)
    name = name or f"V3R_cloud_{window:04d}"
    mesh = bpy.data.meshes.get(name) or bpy.data.meshes.new(name)
    mesh.clear_geometry()
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.ravel())
    rgba = np.concatenate((colors, np.ones((len(colors), 1), np.float32)), axis=1)
    attribute = mesh.color_attributes.get(COLOR_ATTRIBUTE) or mesh.color_attributes.new(
        COLOR_ATTRIBUTE, "FLOAT_COLOR", "POINT"
    )
    attribute.data.foreach_set("color", rgba.ravel())
    mesh.update()
    obj = bpy.data.objects.get(name) or bpy.data.objects.new(name, mesh)
    if obj.name not in collection(CLOUDS, collection(ROOT)).objects:
        collection(CLOUDS, collection(ROOT)).objects.link(obj)
    if obj.modifiers.get(POINTS_GROUP) is None:
        modifier = obj.modifiers.new(POINTS_GROUP, "NODES")
        modifier.node_group = points_group(point_size)
    if extend_path:
        _extend_path(cameras)
    return float(np.median(cameras[:, 2])) if len(cameras) else 0.0


DENSE_NAME = "V3R_cloud_dense"


def apply_dense(path, point_size):
    """Load the dense Solv3R scene (run/solv3r/scene.npz) and show it instead of the per-window clouds."""
    apply_cloud(bpy.context.scene, 0, path, point_size, name=DENSE_NAME, extend_path=False)
    for obj in bpy.data.objects:
        if obj.name.startswith("V3R_cloud_"):
            obj.hide_viewport = obj.hide_render = obj.name != DENSE_NAME
    return len(bpy.data.objects[DENSE_NAME].data.vertices)


def points_group(point_size):
    """Return the shared Geometry Nodes group that shows mesh vertices as coloured points."""
    group = bpy.data.node_groups.get(POINTS_GROUP)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(POINTS_GROUP, "GeometryNodeTree")
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = group.nodes, group.links
    source, sink = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    to_points, set_material = nodes.new("GeometryNodeMeshToPoints"), nodes.new("GeometryNodeSetMaterial")
    radius = nodes.new("ShaderNodeValue")
    radius.name = radius.label = "Point Radius"
    radius.outputs[0].default_value = point_size
    set_material.inputs["Material"].default_value = point_material()
    links.new(source.outputs[0], to_points.inputs["Mesh"])
    links.new(radius.outputs[0], to_points.inputs["Radius"])
    links.new(to_points.outputs["Points"], set_material.inputs["Geometry"])
    links.new(set_material.outputs["Geometry"], sink.inputs[0])
    return group


def set_point_size(point_size):
    """Change the radius of every V3R point cloud at once."""
    group = bpy.data.node_groups.get(POINTS_GROUP)
    if group is not None and "Point Radius" in group.nodes:
        group.nodes["Point Radius"].outputs[0].default_value = point_size


def point_material():
    """Return the emission material that shows the per-point colour attribute."""
    material = bpy.data.materials.get(POINT_MATERIAL)
    if material is not None:
        return material
    material = bpy.data.materials.new(POINT_MATERIAL)
    if material.node_tree is None:  # Blender < 5 needs nodes switched on; 5.x always has them
        material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    attribute, emission, output = (
        nodes.new("ShaderNodeAttribute"),
        nodes.new("ShaderNodeEmission"),
        nodes.new("ShaderNodeOutputMaterial"),
    )
    attribute.attribute_name = COLOR_ATTRIBUTE
    links.new(attribute.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def _extend_path(cameras):
    """Append camera centres to the flight-path curve."""
    if len(cameras) == 0:
        return
    curve = bpy.data.curves.get(PATH_NAME) or bpy.data.curves.new(PATH_NAME, "CURVE")
    curve.dimensions = "3D"
    old = [tuple(p.co)[:3] for p in curve.splines[0].points] if curve.splines else []
    curve.splines.clear()
    spline = curve.splines.new("POLY")
    coords = old + [tuple(map(float, c)) for c in cameras]
    spline.points.add(len(coords) - 1)
    spline.points.foreach_set("co", np.array([(*c, 1.0) for c in coords], np.float32).ravel())
    obj = bpy.data.objects.get(PATH_NAME) or bpy.data.objects.new(PATH_NAME, curve)
    if obj.name not in collection(ROOT).objects:
        collection(ROOT).objects.link(obj)


def apply_target(message, marker_size):
    """Create or move the marker of one rescue target and return its object."""
    name = f"V3R_target_{int(message['target_id']):04d}"
    category = message["category"]
    obj = bpy.data.objects.get(name)
    if obj is None:
        obj = bpy.data.objects.new(name, marker_mesh(category))
        collection(TARGETS, collection(ROOT)).objects.link(obj)
        obj.show_name = True
        obj.show_in_front = True
    obj.location = (message["x"], message["y"], message["z"])
    obj.scale = (marker_size,) * 3
    obj.color = CATEGORY_COLORS.get(category, FALLBACK_COLOR)
    for key in ("category", "label", "confidence", "sightings", "first_t_s", "last_t_s", "snapshot", "extent"):
        obj[f"v3r_{key}"] = message[key]
    return obj


def marker_mesh(category):
    """Return the shared pin mesh (downward cone, tip at the origin) coloured for one category."""
    name = f"V3R_marker_{category}"
    mesh = bpy.data.meshes.get(name)
    if mesh is not None:
        return mesh
    mesh = bpy.data.meshes.new(name)
    sides = 12
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ring = [(0.35 * np.cos(a), 0.35 * np.sin(a), 1.0) for a in angles]
    vertices = [(0.0, 0.0, 0.0), *ring, (0.0, 0.0, 1.0)]
    faces = [(0, i + 1, (i + 1) % sides + 1) for i in range(sides)]
    faces += [(sides + 1, (i + 1) % sides + 1, i + 1) for i in range(sides)]
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(category_material(category))
    return mesh


def category_material(category):
    """Return the glowing material of one target category (coloured in Solid and Material Preview)."""
    name = f"V3R_{category}"
    material = bpy.data.materials.get(name)
    if material is not None:
        return material
    colour = CATEGORY_COLORS.get(category, FALLBACK_COLOR)
    material = bpy.data.materials.new(name)
    material.diffuse_color = colour
    if material.node_tree is None:  # Blender < 5 needs nodes switched on
        material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    emission, output = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    emission.inputs["Color"].default_value = colour
    emission.inputs["Strength"].default_value = 1.0  # higher strengths clip orange to yellow
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def apply_mesh(path):
    """Load run/mesh/mesh.npz (level frame, vertex colours) as one object; return its face count."""
    with np.load(path) as data:
        vertices = data["vertices"].astype(np.float32)
        faces = data["faces"].astype(np.int32)
        colors = data["colors"].astype(np.float32) / 255.0
    old = bpy.data.objects.get(MESH_NAME)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    stale = bpy.data.meshes.get(MESH_NAME)
    if stale is not None and stale.users == 0:
        bpy.data.meshes.remove(stale)
    mesh = bpy.data.meshes.new(MESH_NAME)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    rgba = np.concatenate((colors, np.ones((len(colors), 1), np.float32)), axis=1)
    attribute = mesh.color_attributes.new(COLOR_ATTRIBUTE, "BYTE_COLOR", "POINT")
    attribute.data.foreach_set("color_srgb", rgba.ravel())
    mesh.update(calc_edges=True)
    mesh.validate(clean_customdata=False)
    mesh.materials.append(mesh_material())
    obj = bpy.data.objects.new(MESH_NAME, mesh)
    collection(MESHES, collection(ROOT)).objects.link(obj)
    return len(faces)


def mesh_material():
    """Return the material that shows the mesh's vertex colours (lit, so slopes read in Material Preview)."""
    material = bpy.data.materials.get(MESH_MATERIAL)
    if material is not None:
        return material
    material = bpy.data.materials.new(MESH_MATERIAL)
    if hasattr(material, "use_nodes") and not material.use_nodes:
        material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Roughness"].default_value = 1.0
    source = nodes.new("ShaderNodeVertexColor")
    source.layer_name = COLOR_ATTRIBUTE
    links.new(source.outputs["Color"], shader.inputs["Base Color"])
    return material


def show_layers(points, mesh):
    """Show or hide the point cloud and the mesh collections in the viewport."""
    for name, visible in ((CLOUDS, points), (MESHES, mesh)):
        found = bpy.data.collections.get(name)
        if found is not None:
            found.hide_viewport = found.hide_render = not visible


def clear_results():
    """Delete every V3R object, mesh and curve created by previous runs."""
    for obj in [o for o in bpy.data.objects if o.name.startswith("V3R_")]:
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in [m for m in bpy.data.meshes if m.name.startswith("V3R_") and m.users == 0]:
        bpy.data.meshes.remove(mesh)
    for curve in [c for c in bpy.data.curves if c.name.startswith("V3R_") and c.users == 0]:
        bpy.data.curves.remove(curve)

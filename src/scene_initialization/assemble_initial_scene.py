"""Build the measured room, render calibrated candidate poses and assemble the editable scene in Blender."""

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

# Blender executes this file directly from the source tree or installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene_initialization.build_room_geometry import (
    COLL_SHELL,
    WALL_THICK,
    RoomGeometry,
    _floor_triangles,
    box_frame,
    clear_scene,
    get_or_make_collection,
    import_glb,
    mesh_descendants,
    move_to_collection,
    set_camera_intrinsics,
    thicken_walls,
    world_bbox,
)

OPENING_FILL = 1.10
CUT_DEPTH = 1.0
CUT_MARGIN = 1.04
CHAIR_YAW = 0.0
COLL_FURN = "Furniture"
COLL_OPEN = "Openings"
MEASURED_PANEL_CATS = {"bulletin_board", "whiteboard", "blackboard", "pinboard", "noticeboard"}
CATEGORIES = {}


def category_of(name):
    return CATEGORIES.get(name) or re.sub(r"\d+$", "", name).lower()


def _unit_cube_mesh(name):
    verts = [
        (-0.5, -0.5, -0.5),
        (0.5, -0.5, -0.5),
        (0.5, 0.5, -0.5),
        (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5),
        (0.5, -0.5, 0.5),
        (0.5, 0.5, 0.5),
        (-0.5, 0.5, 0.5),
    ]
    faces = [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    return me


def cut_opening(opening_name, wall_name):
    op = bpy.data.objects.get(opening_name)
    wall = bpy.data.objects.get(wall_name)
    if op is None or wall is None:
        return False
    M = op.matrix_world.copy()
    cols = [M.to_3x3().col[i] for i in range(3)]
    thin = min(range(3), key=lambda i: cols[i].length)
    nc = [cols[i].normalized() * CUT_DEPTH if i == thin else cols[i] * CUT_MARGIN for i in range(3)]
    L4 = Matrix(
        (
            (nc[0].x, nc[1].x, nc[2].x, 0.0),
            (nc[0].y, nc[1].y, nc[2].y, 0.0),
            (nc[0].z, nc[1].z, nc[2].z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    cutter = bpy.data.objects.new(
        "cutter_" + opening_name, _unit_cube_mesh("cutter_" + opening_name)
    )
    bpy.context.scene.collection.objects.link(cutter)
    cutter.matrix_world = Matrix.Translation(M.translation) @ L4
    mod = wall.modifiers.new("cut_" + opening_name, "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = cutter

    _solvers = {i.identifier for i in mod.bl_rna.properties["solver"].enum_items}
    mod.solver = next((s for s in ("FAST", "FLOAT", "EXACT") if s in _solvers), "EXACT")
    bpy.context.view_layer.objects.active = wall
    wall.hide_viewport = False
    ok = True

    saved = wall.data.copy()
    bpy.context.view_layer.update()
    dim0 = max(wall.dimensions)
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.context.view_layer.update()

        if dim0 > 1e-6 and max(wall.dimensions) < 0.6 * dim0:
            print(
                f"  ! cut {opening_name} collapsed {wall_name} "
                f"({max(wall.dimensions):.2f}<{0.6 * dim0:.2f}m) — keeping solid wall"
            )
            wall.data = saved
            ok = False
        else:
            bpy.data.meshes.remove(saved)
    except Exception as e:
        print(f"  ! boolean failed {opening_name}->{wall_name}: {e}")
        wall.modifiers.remove(mod)
        wall.data = saved
        ok = False
    bpy.data.objects.remove(cutter, do_unlink=True)
    return ok


class InitialSceneBuilder(RoomGeometry):
    """Fit frame-zero GLB geometry to measured upright boxes in a metric Blender scene."""

    category_of = staticmethod(category_of)
    unit_cube_mesh = staticmethod(_unit_cube_mesh)

    GROUND_CATS = ("chair", "table", "sofa", "desk", "stool", "bench", "bed")

    def __init__(self, scene_id, out_glb):
        self.scene_id = scene_id
        self.out_glb = out_glb
        self.objects = {}

    def _place_in_box(self, glb_path, box_name, wall=None, view_center_xy=None):
        box = bpy.data.objects.get(box_name)
        if box is None:
            return False
        cat = category_of(box_name)
        is_open = cat in ("door", "window", "opening")
        is_panel = cat in MEASURED_PANEL_CATS
        imported = import_glb(glb_path)
        meshes = [o for o in imported if o.type == "MESH"]
        if not meshes:
            raise ValueError(f"Model contains no meshes: {glb_path}")
        roots = [o for o in imported if o.parent not in imported]

        amn, amx = world_bbox(meshes)
        asize = amx - amn
        acenter = (amn + amx) / 2.0
        aw, ad, ah = max(asize.x, 1e-6), max(asize.y, 1e-6), max(asize.z, 1e-6)
        center, up, wdir, ddir, W, D, H = box_frame(box)
        height_len = (H * OPENING_FILL) / ah if is_open else H / ah

        dirX, dirY = wdir, ddir
        # A vertical sheet is thin relative to both its height and its horizontal span.
        # Match only the undirected thickness axis; the box cannot identify a display face.
        swap_panel_axes = (
            not is_open
            and wall is None
            and 5 * min(aw, ad) <= min(max(aw, ad), ah)
            and 5 * min(W, D) <= min(max(W, D), H)
            and (aw < ad) != (W < D)
        )
        if swap_panel_axes:
            # Keep the short axis positive and the local frame right-handed.
            dirX, dirY = (ddir, -wdir) if aw < ad else (-ddir, wdir)
        if is_open:
            sxlen = (W * OPENING_FILL) / aw
            sylen = max(sxlen, (WALL_THICK + 0.05) / ad)
        elif is_panel and wall is not None:
            # A detection box bounds the observed surface; its depth can include empty space.
            start = Vector((*wall["start"][:2], 0))
            tangent = (Vector((*wall["end"][:2], 0)) - start).normalized()
            if tangent.length_squared == 0:
                raise ValueError(f"Degenerate host wall for panel {box_name}")
            front = up.cross(tangent)
            if front.dot(Vector((*view_center_xy, 0)) - start) < 0:
                front.negate()
            if aw >= ad:
                dirY = -front  # Procedural panels are authored with the display face toward -Y.
                dirX = dirY.cross(up)
            else:
                dirX = front if wdir.dot(front) >= 0 else -front
                dirY = up.cross(dirX)
            width = W if abs(wdir.dot(tangent)) >= abs(ddir.dot(tangent)) else D
            uniform = math.hypot(width, H) / math.hypot(max(aw, ad), ah)
            sxlen = sylen = height_len = uniform
        elif is_panel:
            sxlen, sylen = (D / aw, W / ad) if swap_panel_axes else (W / aw, D / ad)
        else:
            uniform = math.sqrt(W * W + D * D + H * H) / math.sqrt(aw * aw + ad * ad + ah * ah)
            sxlen = sylen = height_len = uniform

        colX, colY, colZ = dirX * sxlen, dirY * sylen, up * height_len
        L4 = Matrix(
            (
                (colX.x, colY.x, colZ.x, 0.0),
                (colX.y, colY.y, colZ.y, 0.0),
                (colX.z, colY.z, colZ.z, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        placement_center = center.copy()
        if not is_open:
            placement_center += up * ((ah * height_len - H) / 2)
        Mw = Matrix.Translation(placement_center) @ L4 @ Matrix.Translation(-acenter)

        if cat == "door":
            Mw = Matrix.Translation(up * (H * (OPENING_FILL - 1.0) / 2.0)) @ Mw
        for r in roots:
            r.matrix_world = Mw @ r.matrix_world

        if cat == "chair" and CHAIR_YAW:
            Rz = Matrix.Rotation(math.radians(CHAIR_YAW), 4, up)
            Yw = Matrix.Translation(center) @ Rz @ Matrix.Translation(-center)
            for r in roots:
                r.matrix_world = Yw @ r.matrix_world

        bpy.data.objects.remove(box, do_unlink=True)
        coll = get_or_make_collection(COLL_OPEN if is_open else COLL_FURN)
        handle = self._wrap_handle(
            box_name, cat, roots, imported, coll, source=os.path.basename(glb_path)
        )
        bpy.data.objects[box_name]["scale_fit_json"] = json.dumps(
            {
                "policy": "opening_fill"
                if is_open
                else "wall_panel_native_proportions"
                if is_panel and wall is not None
                else "measured_panel_local_axes"
                if is_panel
                else "native_proportions_target_diagonal",
                **({"horizontal_axes_swapped": True} if swap_panel_axes else {}),
                "native_size_xyz_m_or_normalized": [aw, ad, ah],
                "target_box_size_xyz_m": [W, D, H],
                "applied_scale_xyz": [sxlen, sylen, height_len],
                "anisotropy": max(sxlen, sylen, height_len) / min(sxlen, sylen, height_len),
                "measured_panel_dimensions_matched": is_panel and wall is None,
                "absolute_size_verified": False,
            }
        )
        return handle is not None

    def _apply_shell_transforms(self):
        shell = [
            o
            for o in bpy.data.objects
            if o.type == "MESH" and re.match(r"(Wall|Floor|Ceiling)\d+$", o.name)
        ]
        if not shell:
            return
        bpy.ops.object.select_all(action="DESELECT")
        for o in shell:
            o.hide_set(False)
            o.select_set(True)
        bpy.context.view_layer.objects.active = shell[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.ops.object.select_all(action="DESELECT")

    def _ground_visual_furniture(self):
        floor = self.objects.get("Floor0")
        if floor is None:
            return 0
        bpy.context.view_layer.update()

        floor_z = floor["top_z"]
        n = 0
        for rec in self.objects.values():
            category = str(rec.get("category", "")).lower()
            if not (
                category in self.GROUND_CATS
                or category == "armchair"
                or any(category.endswith("_" + family) for family in self.GROUND_CATS)
            ):
                continue
            h = bpy.data.objects.get(rec["handle"])
            if h is None:
                continue
            meshes = [o for o in h.children_recursive if o.type == "MESH"]
            if not meshes:
                continue
            mn, _ = world_bbox(meshes)
            dz = floor_z - mn.z
            if abs(dz) > 1e-3:
                h.location.z += dz
                n += 1
        bpy.context.view_layer.update()
        return n

    def export_glb(self):
        self.index()
        os.makedirs(os.path.dirname(self.out_glb), exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in bpy.data.objects:
            if o.type in {"MESH", "EMPTY"} and not o.hide_get():
                o.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=self.out_glb,
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_animations=True,
            export_extras=True,
            export_cameras=False,
            export_lights=False,
        )
        print(f"  EXPORTED -> {self.out_glb} ({os.path.getsize(self.out_glb) // 1024} KB)")

    def export_layout(self, path=None, cameras=()):
        path = path or os.path.join(os.path.dirname(self.out_glb), "scene_layout.json")
        mn, mx = world_bbox([o for o in bpy.data.objects if o.type == "MESH"])
        for rec in self.objects.values():
            root = bpy.data.objects.get(rec["handle"])
            if root is not None:
                rec["matrix_world"] = [[float(value) for value in row] for row in root.matrix_world]
                if root.get("scale_fit_json"):
                    rec["scale_fit"] = json.loads(root["scale_fit_json"])
        doc = {
            "scene": self.scene_id,
            "coordinate_frame": {
                "up": "Z",
                "units": "meters",
                "note": "Metric Z-up layout; the exported GLB uses Y-up.",
            },
            "bounds": {
                "min": [round(v, 4) for v in mn],
                "max": [round(v, 4) for v in mx],
                "size": [round(mx[i] - mn[i], 4) for i in range(3)],
            },
            "collections": {
                "Room_Shell": "walls + floor (blank neutral grey)",
                "Furniture": "tables, chairs, ...",
                "Openings": "doors, windows",
            },
            "note": "Measured room shell with editable object materials.",
            "objects": [self.objects[k] for k in sorted(self.objects)],
            "cameras": list(cameras),
        }
        with open(path, "w") as fh:
            json.dump(doc, fh, indent=2)
        print(f"  LAYOUT   -> {path} ({len(self.objects)} objects)")
        return path


def apply_object_orientations(orientations):
    """Apply the accepted Blender Z-up matrices without modifying internal joint transforms."""
    roots = {obj["room_id"]: obj for obj in bpy.context.scene.objects if obj.get("room_id")}
    for oid, row in orientations.items():
        if oid not in roots:
            raise ValueError(f"Missing imported object for orientation: {oid}")
        values = row["matrix_world"]
        if (
            len(values) != 4
            or any(len(line) != 4 for line in values)
            or any(not math.isfinite(v) for line in values for v in line)
        ):
            raise ValueError(f"Invalid orientation matrix: {oid}")
        matrix = Matrix(values)
        if (
            abs(matrix.determinant()) < 1e-10
            or matrix.determinant() < 0
            or any(abs(values[3][i] - (1 if i == 3 else 0)) > 1e-7 for i in range(4))
        ):
            raise ValueError(f"Invalid orientation affine transform: {oid}")
        roots[oid].matrix_world = matrix
    bpy.context.view_layer.update()
    return sorted(orientations)


def matrix_rows(matrix):
    return [list(row) for row in matrix]


def ancestors(obj):
    result = []
    parent = obj.parent
    while parent is not None:
        result.append(parent)
        parent = parent.parent
    return result


def configure_render_device(scene, device="CPU"):
    if device not in ("CPU", "CUDA", "OPTIX"):
        raise ValueError("Expected CPU, CUDA or OPTIX")
    if device == "CPU":
        scene.cycles.device = "CPU"
        scene.cycles.denoising_use_gpu = False
        return
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = device
    preferences.get_devices()
    available = [item for item in preferences.devices if item.type == device]
    if not available:
        raise RuntimeError(f"Requested Cycles device {device} is unavailable")
    for item in preferences.devices:
        item.use = item.type == device
    scene.cycles.device = "GPU"
    scene.cycles.denoising_use_gpu = True
    print(
        f"[orientation-render] {device}: " + ", ".join(item.name for item in available), flush=True
    )


def prepare_scene(config, *, reuse_loaded_scene=False):
    """Prepare fixed calibrated views and a world-space support pivot for one candidate search."""
    if not reuse_loaded_scene:
        bpy.ops.wm.open_mainfile(filepath=config["scene"])
    scene = bpy.context.scene
    scene.frame_set(config.get("source_frame", 0))
    for obj in scene.objects:
        if obj.constraints or obj.rigid_body or (obj.animation_data and obj.animation_data.drivers):
            raise ValueError(f"Unsupported rig, constraints or driver on {obj.name}")
    snapshots = {obj: obj.matrix_world.copy() for obj in scene.objects}
    for obj in scene.objects:
        obj.animation_data_clear()
    for obj in sorted(scene.objects, key=lambda o: len(ancestors(o))):
        obj.matrix_world = snapshots[obj]
    matches = [obj for obj in scene.objects if obj.get("room_id") == config["object_id"]]
    root = matches[0] if len(matches) == 1 else bpy.data.objects.get(config["object_id"])
    if root is None or len(matches) > 1:
        raise ValueError("Target ID missing or ambiguous")
    own_meshes = mesh_descendants(root)
    if not own_meshes:
        raise ValueError("Target has no evaluable geometry")
    roots = [root]
    for name in config.get("follow_objects", []):
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"Missing follower: {name}")
        if obj != root and root not in ancestors(obj):
            roots.append(obj)
    roots = [obj for obj in roots if not any(parent in roots for parent in ancestors(obj))]
    for obj in roots:
        _, rotation, scale = obj.matrix_world.decompose()
        rebuilt = Matrix.LocRotScale(obj.matrix_world.translation, rotation, scale)
        if (
            min(scale) <= 0
            or max(abs(obj.matrix_world[i][j] - rebuilt[i][j]) for i in range(4) for j in range(4))
            > 1e-5
        ):
            raise ValueError(f"Reflection or shear in root: {obj.name}")
    pivot = bpy.data.objects.new("OrientationSupportPivot", None)
    scene.collection.objects.link(pivot)
    pivot.location = config["support_center_world"]
    pivot.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    for obj in roots:
        world = obj.matrix_world.copy()
        obj.parent = pivot
        obj.matrix_world = world
    bpy.context.view_layer.update()
    moving = [obj for obj in pivot.children_recursive if obj.type == "MESH"]
    pivot["follow_baseline_json"] = json.dumps(
        {obj.name: matrix_rows(pivot.matrix_world.inverted() @ obj.matrix_world) for obj in moving}
    )
    if any(obj.data.shape_keys and obj.data.shape_keys.animation_data for obj in moving):
        raise ValueError("Unbaked shape animation")
    scene.render.engine = "CYCLES"
    configure_render_device(scene, config.get("render_device", "CPU"))
    scene.cycles.samples = config.get("render_samples", 16)
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = reuse_loaded_scene and config.get(
        "render_persistent_data", True
    )
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.use_border = False
    if not any(obj.type == "LIGHT" for obj in scene.objects):
        light = bpy.data.objects.new("OrientationSun", bpy.data.lights.new("OrientationSun", "SUN"))
        scene.collection.objects.link(light)
        light.rotation_euler = (math.radians(30), math.radians(-20), math.radians(-35))
        light.data.energy = 3
    return scene, root, pivot, own_meshes, moving


def configure_reference_view(scene, camera, view):
    ratio = view["K"][0][0] / view["K"][1][1]
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = view["image_size"]
    scene.render.pixel_aspect_x = max(1.0, 1.0 / ratio)
    scene.render.pixel_aspect_y = max(1.0, ratio)


def create_reference_camera(scene, view):
    width, height = view["image_size"]
    intrinsic = view["K"]
    fx, fy, cx, cy = intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2]
    data = bpy.data.cameras.new("Reference_" + view["id"])
    camera = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(camera)
    data.type = "PERSP"
    set_camera_intrinsics(data, width, height, fx, fy, cx, cy)
    data.clip_start, data.clip_end = 0.001, 10000
    camera.matrix_world = Matrix(view["camera_to_world_cv"]) @ Matrix.Diagonal((1, -1, -1, 1))
    configure_reference_view(scene, camera, view)
    bpy.context.view_layer.update()
    for x, y, z in ((0, 0, 2), (0.2, -0.1, 2), (-0.3, 0.2, 3)):
        point = Matrix(view["camera_to_world_cv"]) @ Vector((x, y, z))
        projected = world_to_camera_view(scene, camera, point)
        actual = Vector((projected.x * width, (1 - projected.y) * height))
        expected = Vector((fx * x / z + cx, fy * y / z + cy))
        if (actual - expected).length > 0.02:
            raise ValueError(f"Camera reprojection mismatch: {view['id']} {actual} vs {expected}")
    return camera


def install_observation_cameras(scene, manifest):
    """Bind training views to stable frame IDs in the final Blender scene and layout."""
    frames = json.loads(Path(manifest).read_text())["frames"]
    if not frames:
        raise ValueError("No calibrated training views")
    collection = get_or_make_collection("Observation cameras")
    records = []
    first = None
    for frame in frames:
        idx = frame["frame_index"]
        name = f"cam_{idx:05d}"
        if frame["split"] != "train" or scene.objects.get(name):
            raise ValueError(f"Unexpected split or duplicate training camera: {idx}")
        view = dict(
            id=str(idx),
            K=frame["K"],
            image_size=frame["image_size"],
            camera_to_world_cv=frame["camera_to_world_cv_source_z_up"],
        )
        camera = create_reference_camera(scene, view)
        camera.name = camera.data.name = name
        collection.objects.link(camera)
        scene.collection.objects.unlink(camera)
        camera["image_size"] = view["image_size"]
        camera["pixel_aspect_ratio"] = view["K"][0][0] / view["K"][1][1]
        pose = camera.matrix_world
        fx, fy = view["K"][0][0], view["K"][1][1]
        records.append(
            {
                "frame_index": idx,
                "name": name,
                "image": frame["image"],
                "position": [round(v, 4) for v in pose.translation],
                "forward": [round(v, 4) for v in (-pose.to_3x3().col[2]).normalized()],
                "up": [round(v, 4) for v in pose.to_3x3().col[1].normalized()],
                "intrinsics": dict(
                    fx=round(fx, 3),
                    fy=round(fy, 3),
                    cx=round(view["K"][0][2], 3),
                    cy=round(view["K"][1][2], 3),
                ),
                "lens_mm": round(fx * camera.data.sensor_width / view["image_size"][0], 4),
                "resolution": view["image_size"],
            }
        )
        if first is None:
            first = camera, view
    configure_reference_view(scene, *first)
    scene.render.resolution_percentage = 100
    return records


def compute_render_box(scene, camera, meshes):
    points = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            for vertex in mesh.vertices:
                point = world_to_camera_view(scene, camera, evaluated.matrix_world @ vertex.co)
                if point.z <= camera.data.clip_start:
                    raise ValueError("Target intersects the near clip plane")
                points.append(
                    (point.x * scene.render.resolution_x, (1 - point.y) * scene.render.resolution_y)
                )
        finally:
            evaluated.to_mesh_clear()
    if not points:
        raise ValueError("Evaluated target has no vertices")
    return [
        min(p[0] for p in points),
        min(p[1] for p in points),
        max(p[0] for p in points),
        max(p[1] for p in points),
    ]


def evaluated_tree(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        vertices = [evaluated.matrix_world @ v.co for v in mesh.vertices]
        polygons = [list(p.vertices) for p in mesh.polygons]
        tree = BVHTree.FromPolygons(vertices, polygons)
        edges = {}
        for polygon in polygons:
            for first, second in zip(polygon, polygon[1:] + polygon[:1]):
                key = tuple(sorted((first, second)))
                edges[key] = edges.get(key, 0) + 1
        closed = bool(edges) and all(count == 2 for count in edges.values())
        return tree, vertices, closed
    finally:
        evaluated.to_mesh_clear()


def point_inside(tree, point):
    direction = Vector((0.81923, 0.37139, 0.43617)).normalized()
    origin = point.copy()
    intersections = 0
    for _ in range(10000):
        location, _, _, _ = tree.ray_cast(origin, direction)
        if location is None:
            return intersections % 2 == 1
        intersections += 1
        origin = location + direction * 1e-6
    raise ValueError("Ray parity test did not converge")


def check_pose(config, own_meshes, moving, pivot):
    tolerance = config.get("contact_tolerance_m", 0.005)
    trees = {obj: evaluated_tree(obj) for obj in moving}
    minimum_z = min(v.z for obj in own_meshes for v in trees[obj][1])
    gap = minimum_z - config["support_plane_z"]
    collisions, open_meshes = [], []
    blockers = [
        obj
        for obj in bpy.context.scene.objects
        if obj.type == "MESH"
        and obj not in moving
        and obj.name not in config.get("support_objects", [])
        and not obj.hide_render
    ]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obstacle in blockers:
        obstacle_min, obstacle_max = world_bbox([obstacle.evaluated_get(depsgraph)])
        other_tree = None
        for obj in moving:
            minimum, maximum = world_bbox([obj.evaluated_get(depsgraph)])
            if any(
                min(maximum[i], obstacle_max[i]) - max(minimum[i], obstacle_min[i]) <= tolerance
                for i in range(3)
            ):
                continue
            if other_tree is None:
                other_tree = evaluated_tree(obstacle)
            tree, vertices, closed = trees[obj]
            other, other_vertices, other_closed = other_tree
            if not closed or not other_closed:
                open_meshes.append([obj.name, obstacle.name])
            if (
                tree.overlap(other)
                or (other_closed and vertices and point_inside(other, vertices[0]))
                or (closed and other_vertices and point_inside(tree, other_vertices[0]))
            ):
                collisions.append([obj.name, obstacle.name])
    baseline = json.loads(pivot["follow_baseline_json"])
    follow_errors = {}
    for obj in moving:
        relative = pivot.matrix_world.inverted() @ obj.matrix_world
        error = max(
            abs(relative[i][j] - baseline[obj.name][i][j]) for i in range(4) for j in range(4)
        )
        if error > 1e-4:
            follow_errors[obj.name] = error
    pivot_error = (pivot.matrix_world.translation - Vector(config["support_center_world"])).length
    noncollision_valid = abs(gap) <= tolerance and not follow_errors and pivot_error < 1e-6
    return {
        "valid": noncollision_valid and not collisions,
        "collision_policy": config.get("collision_policy", "enforce"),
        "acceptance_valid": noncollision_valid
        and (not collisions or config.get("collision_policy") == "report_only"),
        "support_gap_m": gap,
        "collisions": collisions,
        "open_mesh_pairs_surface_only": open_meshes,
        "follow_transform_errors": follow_errors,
        "support_center_error_m": pivot_error,
        "following": [obj.name for obj in moving],
    }


def set_yaw(pivot, yaw):
    pivot.rotation_quaternion = Quaternion((0, 0, 1), yaw)
    bpy.context.view_layer.update()


def sample_object_surface(meshes, count=12000, seed=341):
    triangles = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            vertices = np.array([vertex.co[:] for vertex in mesh.vertices])
            matrix = np.array(evaluated.matrix_world)
            vertices = vertices @ matrix[:3, :3].T + matrix[:3, 3]
            indices = np.array(
                [triangle.vertices[:] for triangle in mesh.loop_triangles], dtype=int
            )
            if len(indices):
                triangles.append(vertices[indices])
        finally:
            evaluated.to_mesh_clear()
    if not triangles:
        raise ValueError("Target has no triangle surface")
    triangles = np.concatenate(triangles)
    area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    if area.sum() <= 0:
        raise ValueError("All target triangles are degenerate")
    random = np.random.default_rng(seed)
    selected = triangles[random.choice(len(triangles), count, p=area / area.sum())]
    uv = random.random((count, 2))
    reverse = uv.sum(axis=1) > 1
    uv[reverse] = 1 - uv[reverse]
    return (
        selected[:, 0]
        + uv[:, 0, None] * (selected[:, 1] - selected[:, 0])
        + uv[:, 1, None] * (selected[:, 2] - selected[:, 0])
    )


def prepare_native_observation(config, own_meshes):
    source = config.get("native_model")
    if not source or source.get("route") != "trellis":
        return None
    path = Path(source["glb"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != source["sha256"]:
        raise ValueError("TRELLIS asset checksum mismatch")
    if len(own_meshes) != 1:
        raise ValueError("Native TRELLIS observations require one mesh")
    lower, upper = world_bbox(own_meshes)
    target_center = (lower + upper) / 2
    placed_matrix = np.array(own_meshes[0].matrix_world)
    imported = import_glb(str(path))
    proxy = None
    native_meshes = [obj for obj in imported if obj.type == "MESH"]
    try:
        if len(native_meshes) != 1 or len(native_meshes[0].data.vertices) != len(
            own_meshes[0].data.vertices
        ):
            raise ValueError("Source mesh differs from the placed mesh")
        native = native_meshes[0]
        assembly = placed_matrix @ np.linalg.inv(np.array(native.matrix_world))
        left, singular, right = np.linalg.svd(assembly[:3, :3])
        rotation = left @ right
        if min(singular) <= 0 or np.linalg.det(rotation) < 0.99999:
            raise ValueError("Reflected or degenerate assembly transform")
        native_min, native_max = world_bbox(native_meshes)
        native_size = native_max - native_min
        target_size = np.asarray(source.get("target_dimensions_m", list(upper - lower)), float)
        scale = float(np.linalg.norm(target_size) / native_size.length)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid uniform native observation scale")
        transform = np.eye(4)
        transform[:3, :3] = rotation * scale
        transform[:3, 3] = np.array(target_center) - transform[:3, :3] @ np.array(
            (native_min + native_max) / 2
        )
        raw_vertices = np.array([vertex.co[:] for vertex in native.data.vertices], dtype=np.float32)
        placed_vertices = np.array(
            [vertex.co[:] for vertex in own_meshes[0].data.vertices], dtype=np.float32
        )
        if not np.array_equal(raw_vertices, placed_vertices):
            raise ValueError("Placed mesh vertices differ from native source")
        proxy = bpy.data.objects.new("NativeAssetObservationPivot", None)
        bpy.context.scene.collection.objects.link(proxy)
        proxy.location = config["support_center_world"]
        proxy.rotation_mode = "QUATERNION"
        bpy.context.view_layer.update()
        roots = [obj for obj in imported if obj.parent not in imported]
        for root in roots:
            world = Matrix(transform.tolist()) @ root.matrix_world
            root.parent = proxy
            root.matrix_world = world
        for mesh in native_meshes:
            mesh.hide_render = True
        bpy.context.view_layer.update()
        observed_min, observed_max = world_bbox(native_meshes)
        height_ratio = (observed_max.z - observed_min.z) / max(upper.z - lower.z, 1e-8)
        report = {
            "source_glb": str(path),
            "source_sha256": digest,
            "source": "stage06_original_trellis_glb",
            "source_vertex_sha256": hashlib.sha256(raw_vertices.tobytes()).hexdigest(),
            "source_vertex_count": len(raw_vertices),
            "vertex_data_modified": False,
            "uniform_scale": scale,
            "uniform_transform": transform.tolist(),
            "observation_transform_anisotropy": 1.0,
            "placed_fit_principal_scales": singular.tolist(),
            "placed_fit_anisotropy": float(max(singular) / min(singular)),
            "scene_geometry_used_for_inference": False,
            "scene_refit_status": "needs_refit"
            if max(singular) / min(singular) > 1.25
            else "not_flagged",
            "native_to_placed_height_ratio": height_ratio,
            "requires_axis_or_dimension_review": height_ratio > 2 or height_ratio < 0.5,
            "scene_geometry_replaced": False,
            "scale_basis": "target_box_diagonal_uniform_framing_only",
        }
        return {"pivot": proxy, "meshes": native_meshes, "objects": imported, "report": report}
    except Exception:
        for obj in reversed(imported):
            bpy.data.objects.remove(obj, do_unlink=True)
        if proxy is not None:
            bpy.data.objects.remove(proxy, do_unlink=True)
        raise


def remove_native_observation(observation):
    if observation is None:
        return
    meshes = [obj.data for obj in observation["meshes"]]
    for obj in reversed(observation["objects"]):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.objects.remove(observation["pivot"], do_unlink=True)
    for mesh in meshes:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def sample_contact_vertices(vertices, direction):
    minimum = min(v.dot(direction) for v in vertices)
    candidates = [v for v in vertices if v.dot(direction) <= minimum + 0.005]
    probes = [candidates[0]]
    distances = [float("inf")] * len(candidates)
    for _ in range(min(15, len(candidates) - 1)):
        last = probes[-1]
        distances = [min(d, (v - last).length_squared) for v, d in zip(candidates, distances)]
        index = max(range(len(candidates)), key=lambda i: distances[i])
        if distances[index] < 1e-10:
            break
        probes.append(candidates[index])
    return probes


def extract_collision_body(objects):
    vertices, polygons, samples = [], [], []
    closed = True
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            offset = len(vertices)
            points = [evaluated.matrix_world @ vertex.co for vertex in mesh.vertices]
            vertices.extend(points)
            if points:
                samples.append(points[0])
            edges = Counter()
            for face in mesh.polygons:
                ids = list(face.vertices)
                polygons.append([offset + i for i in ids])
                for a, b in zip(ids, ids[1:] + ids[:1]):
                    edges[tuple(sorted((a, b)))] += 1
            centers = [
                sum((points[i] for i in face.vertices), Vector()) / len(face.vertices)
                for face in mesh.polygons
            ]
            if centers:
                samples.extend(
                    min(centers, key=lambda p: sign * p[axis])
                    for axis in range(3)
                    for sign in (-1, 1)
                )
            closed = closed and bool(edges) and all(n == 2 for n in edges.values())
        finally:
            evaluated.to_mesh_clear()
    if not vertices or not polygons:
        raise ValueError("Empty evaluated mesh")
    lower = Vector(tuple(min(v[i] for v in vertices) for i in range(3)))
    upper = Vector(tuple(max(v[i] for v in vertices) for i in range(3)))
    probes = sample_contact_vertices(vertices, Vector((0, 0, 1)))
    return dict(
        vertices=vertices,
        polygons=polygons,
        samples=samples,
        closed=closed,
        lower=lower,
        upper=upper,
        probes=probes,
        tree=None,
    )


def translated_body(body, delta):
    if delta.length < 1e-10:
        return body
    return dict(
        body,
        vertices=[v + delta for v in body["vertices"]],
        samples=[v + delta for v in body["samples"]],
        probes=[v + delta for v in body["probes"]],
        lower=body["lower"] + delta,
        upper=body["upper"] + delta,
        tree=None,
        support_cache=None,
    )


def rotated_body(body, transform):
    vertices = [transform @ v for v in body["vertices"]]
    lower = Vector(tuple(min(v[i] for v in vertices) for i in range(3)))
    upper = Vector(tuple(max(v[i] for v in vertices) for i in range(3)))
    return dict(
        body,
        vertices=vertices,
        samples=[transform @ v for v in body["samples"]],
        lower=lower,
        upper=upper,
        probes=sample_contact_vertices(vertices, Vector((0, 0, 1))),
        tree=None,
        support_cache=None,
    )


def body_tree(body):
    if body["tree"] is None:
        body["tree"] = BVHTree.FromPolygons(body["vertices"], body["polygons"])
    return body["tree"]


def support_surfaces(tree, probe, origin_z, required_height=0.0):
    """Find upward faces with enough vertical room below the next intersected surface."""
    origin = Vector((probe.x, probe.y, origin_z))
    direction = Vector((0, 0, -1))
    ceiling = math.inf
    candidates = []
    for _ in range(256):
        point, normal, _, _ = tree.ray_cast(origin, direction)
        if point is None:
            return candidates
        if normal.z >= 0.2 and ceiling - point.z >= required_height:
            candidates.append(point.copy())
        ceiling = point.z
        origin.z = point.z - 1e-5
    raise ValueError("Ambiguous support ray intersections")


def find_nearest_support_surface(tree, probe, origin_z):
    points = support_surfaces(tree, probe, origin_z)
    return min(points, key=lambda p: abs(probe.z - p.z), default=None)


def apply_repair_translations(roots, placement_matrices, offsets, linear_updates=()):
    controls = set(roots.values())
    for root in roots.values():
        obj = root.parent
        while obj is not None:
            controls.add(obj)
            obj = obj.parent
    for obj in controls:
        obj.animation_data_clear()
    bpy.context.view_layer.update()

    for oid in sorted(roots, key=lambda key: len(ancestors(roots[key]))):
        root = roots[oid]
        matrix = Matrix.Translation(offsets[oid]) @ placement_matrices[oid]
        if oid in linear_updates:
            root.matrix_world = matrix
            bpy.context.view_layer.update()
            continue
        target = matrix.translation
        if target == root.matrix_world.translation:
            continue
        if root.parent is not None:
            origin = root.matrix_basis.translation.copy()
            parent_inverse = root.matrix_parent_inverse.copy()
            parent_inverse.translation += parent_inverse.to_3x3() @ origin
            root.matrix_parent_inverse = parent_inverse
            root.location -= origin
            bpy.context.view_layer.update()
        increment = target - root.matrix_world.translation
        if root.parent is not None:
            parent = root.parent.matrix_world @ root.matrix_parent_inverse
            increment = parent.to_3x3().inverted() @ increment
        root.location += increment
        bpy.context.view_layer.update()


def verify_evaluated_repair_geometry(predicted, evaluated, predicted_keys, evaluated_keys):
    """Compare final evaluated world vertices to the search geometry before reporting contacts."""
    if predicted.keys() != evaluated.keys():
        raise ValueError("Object IDs changed during layout repair")
    maximum = 0.0
    for oid, body in predicted.items():
        actual = evaluated[oid]
        if (
            len(body["vertices"]) != len(actual["vertices"])
            or body["polygons"] != actual["polygons"]
        ):
            raise ValueError(f"Evaluated topology changed: {oid}")
        for before, after in zip(body["vertices"], actual["vertices"]):
            if not all(math.isfinite(value) for value in (*before, *after)):
                raise ValueError(f"Nonfinite evaluated vertices: {oid}")
            maximum = max(maximum, (before - after).length)
    if maximum > 1e-6:
        raise ValueError(f"Search and evaluated meshes disagree by {maximum:.9g}m")
    return {
        "checks_match": predicted_keys == evaluated_keys,
        "max_evaluated_vertex_error_m": maximum,
        "predicted_only": [list(key) for key in sorted(predicted_keys - evaluated_keys)],
        "evaluated_only": [list(key) for key in sorted(evaluated_keys - predicted_keys)],
        "final_check_source": "evaluated_scene_mesh",
        "geometry_roundoff_limit_m": 1e-6,
    }


def resolve_wall_attachment_frame(oid, nodes, bodies):
    parent = nodes[oid]["parent_id"]
    geometry = nodes[parent].get("geometry", {})
    if "start" not in geometry or "end" not in geometry:
        return None, "wall_attachment_geometry_unavailable"
    start = Vector((*geometry["start"][:2], 0))
    end = Vector((*geometry["end"][:2], 0))
    tangent = end - start
    if tangent.length < 1e-6:
        return None, "degenerate_host_wall"
    tangent.normalize()
    normal = Vector((-tangent.y, tangent.x, 0))
    midpoint = (start + end) / 2
    floor = bodies.get("Floor0")
    sides = []
    if floor:
        distance = max(0.25, float(geometry.get("thickness", 0.1)) * 2)
        for sign in (1, -1):
            probe = midpoint + normal * distance * sign
            probe.z = floor["upper"].z + 1
            hit, _, _, _ = body_tree(floor).ray_cast(probe, Vector((0, 0, -1)))
            if hit is not None:
                sides.append(sign)
    if len(sides) == 1:
        normal *= sides[0]
        side_source = "floor_coverage_one_side"
    else:
        center = (bodies[oid]["lower"] + bodies[oid]["upper"]) / 2
        side = (center - midpoint).dot(normal)
        if abs(side) < 0.005:
            return None, "ambiguous_host_wall_side"
        normal *= 1 if side > 0 else -1
        side_source = "initial_attachment_side"
    return {
        "parent": parent,
        "normal": normal,
        "tangent": tangent,
        "side_source": side_source,
    }, None


def validate_support_graph(document):
    if document.get("units", "m") != "m" or document.get("coordinate_system", "Z-up") != "Z-up":
        raise ValueError("Expected metric Z-up scene graph")
    nodes = {row["id"]: row for row in document["nodes"]}
    if len(nodes) != len(document["nodes"]):
        raise ValueError("Duplicate graph ID")
    children = {key: [] for key in nodes}
    for oid, row in nodes.items():
        parent = row.get("parent_id")
        if parent is not None:
            if parent not in nodes:
                raise ValueError(f"Missing graph parent: {oid} -> {parent}")
            if row.get("relation") not in ("supported", "attached"):
                raise ValueError(f"Unsupported graph relation: {oid}")
            children[parent].append(oid)

    pending = [oid for oid, node in nodes.items() if node.get("parent_id") is None]
    depths = dict.fromkeys(pending, 0)
    while pending:
        parent = pending.pop()
        for child in children[parent]:
            depths[child] = depths[parent] + 1
            pending.append(child)
    if len(depths) != len(nodes):
        raise ValueError("Cycle in scene graph")
    return nodes, children, depths


def place_on_graph_parents(roots, bodies, nodes, depths, tolerance, max_distance):
    """Seat assets on the assigned parent in depth order, preserving scale, yaw and tangential position."""
    placements = {}
    up = Vector((0, 0, 1))
    for oid in sorted(roots, key=lambda key: (depths[key], key)):
        node = nodes[oid]
        parent = node.get("parent_id")
        row = placements[oid] = {"parent_id": parent, "relation": node.get("relation")}
        if parent not in bodies:
            row["status"] = "missing_parent_surface" if parent else "unresolved_parent"
            continue
        child, support = bodies[oid], bodies[parent]
        if node["relation"] == "supported":
            axis = up
            probes = child["probes"]
            hits = [
                support_surfaces(
                    body_tree(support),
                    p,
                    support["upper"].z + 1,
                    max(0.0, child["upper"].z - p.z - tolerance),
                )
                for p in probes
            ]
        elif node["relation"] == "attached" and nodes[parent]["type"] == "wall":
            frame, reason = resolve_wall_attachment_frame(oid, nodes, bodies)
            if frame is None:
                row["status"] = reason
                continue
            axis = frame["normal"]
            probes = sample_contact_vertices(child["vertices"], axis)
            span = (support["upper"] - support["lower"]).length + max_distance + 1
            hits = []
            for p in probes:
                hit, normal, _, _ = body_tree(support).ray_cast(p + axis * span, -axis)
                hits.append([hit] if hit is not None and normal.dot(axis) > 0.5 else [])
        else:
            row["status"] = "unsupported_attachment_surface"
            continue
        # A shelf may expose several heights at the same XY. Keep a level near the
        # measured base only when a majority of contact probes agree on that level.
        shifts = [[(hit - p).dot(axis) for hit in points] for p, points in zip(probes, hits)]
        groups = []
        for center in sorted({v for values in shifts for v in values}):
            group = []
            for values in shifts:
                nearest = min(values, key=lambda v: abs(v - center), default=None)
                if nearest is not None and abs(nearest - center) <= tolerance:
                    group.append(nearest)
            if len(group) > len(probes) / 2:
                groups.append(group)
        row["sample_count"] = len(probes)
        if not groups:
            row["status"] = "insufficient_parent_surface_coverage"
            continue
        group = min(groups, key=lambda g: abs(max(g)))
        shift = max(group)
        row["supporting_samples"] = len(group)
        if abs(shift) > max_distance:
            row.update(status="distant_parent_surface", distance_m=shift)
            continue
        delta = axis * shift
        root = roots[oid]
        root.matrix_world = Matrix.Translation(delta) @ root.matrix_world
        bodies[oid] = translated_body(child, delta)
        row.update(status="placed", translation_m=list(delta))
    bpy.context.view_layer.update()
    return placements


def inspect_scene_contacts(scene, roots, graph, options=None, *, repair=False):
    """Place on graph parents, inspect the resulting contacts and optionally search for collision repairs."""
    options = options or {}
    tolerance = float(options.get("contact_tolerance_m", 0.005))
    clearance = float(options.get("clearance_m", 0.01))
    max_shift = float(options.get("max_translation_m", 0.5))
    rounds = int(options.get("max_rounds", 4))
    max_vertical = float(options.get("max_vertical_translation_m", 0.25))
    if (
        not all(math.isfinite(v) and v > 0 for v in (tolerance, clearance, max_shift, max_vertical))
        or not 1 <= rounds <= 20
    ):
        raise ValueError("Invalid layout repair limits")
    nodes, children, depths = validate_support_graph(graph)
    unknown = set(roots) - set(nodes)
    if unknown:
        raise ValueError(f"Unknown asset IDs: {sorted(unknown)}")
    measured_child_xy = options.get("restore_measured_child_xy", {})
    if not isinstance(measured_child_xy, dict):
        raise ValueError("Expected a mapping of object ID to measured XY")
    for oid, xy in measured_child_xy.items():
        if (
            oid not in roots
            or depths[oid] < 2
            or nodes[oid].get("relation") != "supported"
            or nodes[nodes[oid]["parent_id"]].get("type") != "object"
            or not isinstance(xy, (tuple, list))
            or len(xy) != 2
            or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in xy)
        ):
            raise ValueError(f"Invalid measured XY: {oid}")
    soft_objects = options.get("soft_support_objects", [])
    if not isinstance(soft_objects, list) or len(soft_objects) != len(set(soft_objects)):
        raise ValueError("Expected unique soft support target IDs")
    for oid in soft_objects:
        if (
            oid not in roots
            or depths[oid] < 2
            or nodes[oid].get("relation") != "supported"
            or nodes[oid].get("category") not in ("pillow", "cushion", "blanket", "cloth", "towel")
        ):
            raise ValueError(f"Unexpected soft support target: {oid}")

    def family(oid):
        members, pending = [], [oid]
        while pending:
            member = pending.pop()
            members.append(member)
            pending.extend(reversed(children[member]))
        return members

    def own_meshes(root):
        result, pending = [], [root]
        while pending:
            obj = pending.pop()
            if obj != root and obj.get("room_id") in roots:
                continue
            if obj.type == "MESH":
                result.append(obj)
            pending.extend(obj.children)
        return result

    owned = {oid: own_meshes(root) for oid, root in roots.items()}
    meshes = {mesh for group in owned.values() for mesh in group}
    bodies = {oid: extract_collision_body(group) for oid, group in owned.items()}
    for obj in scene.objects:
        if obj.type == "MESH" and obj not in meshes and not obj.hide_render:
            if obj.name in bodies:
                raise ValueError(f"Duplicate collider: {obj.name}")
            bodies[obj.name] = extract_collision_body([obj])
    placement = place_on_graph_parents(roots, bodies, nodes, depths, tolerance, max_vertical)
    offsets = {oid: Vector() for oid in roots}
    initial_matrices = {oid: root.matrix_world.copy() for oid, root in roots.items()}
    placement_matrices = {oid: matrix.copy() for oid, matrix in initial_matrices.items()}
    replay_events = []

    def rows(matrix):
        return [[float(v) for v in row] for row in matrix]

    covering_ids = options.get("floor_coverings", [])
    if not isinstance(covering_ids, list) or len(covering_ids) != len(set(covering_ids)):
        raise ValueError("Expected unique floor cover IDs")
    covering_alignment = {}
    for oid in covering_ids if repair else ():
        if (
            oid not in roots
            or nodes[oid].get("parent_id") != "Floor0"
            or nodes[oid].get("relation") != "supported"
            or nodes[oid].get("category") not in ("rug", "carpet", "runner")
            or "Floor0" not in bodies
            or bodies[oid]["upper"].z - bodies[oid]["lower"].z > 0.05
        ):
            raise ValueError(f"Unexpected floor cover target: {oid}")
        gaps = []
        for probe in bodies[oid]["probes"]:
            point = find_nearest_support_surface(
                body_tree(bodies["Floor0"]), probe, bodies["Floor0"]["upper"].z + 1
            )
            if point is None:
                raise ValueError(f"No floor beneath: {oid}")
            gaps.append(probe.z - point.z)
        delta = Vector((0, 0, -min(gaps)))
        if (
            abs(delta.z) > max_vertical
            or delta.length > max_shift
            or max(gaps) - min(gaps) > tolerance
        ):
            raise ValueError(f"Unable to seat floor cover within displacement limit: {oid}")
        members = [member for member in family(oid) if member in roots]
        before = {member: rows(initial_matrices[member]) for member in members}
        for member in members:
            bodies[member] = translated_body(bodies[member], delta)
            offsets[member] += delta
        after = {
            member: rows(Matrix.Translation(offsets[member]) @ placement_matrices[member])
            for member in members
        }
        covering_alignment[oid] = {
            "initial_sample_gaps_m": gaps,
            "delta_m": list(delta),
            "source": "explicit_floor_finish_actual_mesh",
            "before": before,
            "after": after,
        }
        if delta.length > 1e-8:
            replay_events.append(
                {
                    "type": "translation",
                    "source": "explicit_floor_finish_grounding",
                    "object_id": oid,
                    "level": 2,
                    "round": 0,
                    "affected_ids": members,
                    "delta_m": list(delta),
                    "before": before,
                    "after": after,
                }
            )
    locked, movable, wall_frames = {}, [], {}
    unresolved = {}
    for oid in roots:
        chain, current = [], oid
        while nodes[current].get("parent_id") is not None:
            parent = nodes[current]["parent_id"]
            chain.append(parent)
            current = parent
        if (
            any(p not in bodies for p in chain)
            or not chain
            or nodes[current].get("type") not in ("floor", "wall", "ceiling")
        ):
            unresolved[oid] = "missing_model_parent_or_unresolved_support_chain"
            locked[oid] = unresolved[oid]
        elif nodes[oid].get("relation") == "attached":
            parent = nodes[oid]["parent_id"]
            if nodes[parent].get("type") == "wall":
                frame, reason = resolve_wall_attachment_frame(oid, nodes, bodies)
                if frame:
                    wall_frames[oid] = frame
                    movable.append(oid)
                else:
                    locked[oid] = unresolved[oid] = reason
            else:
                locked[oid] = "attached_object_follows_parent_only"
        elif oid in covering_ids:
            locked[oid] = "explicit_floor_covering_position_preserved"
        elif nodes[oid].get("relation") == "supported":
            movable.append(oid)
        else:
            unresolved[oid] = "unsupported_graph_relation"
            locked[oid] = unresolved[oid]

    import numpy as np

    wall_alignment = {}
    panels = {
        "light_switch",
        "power_socket",
        "switch",
        "socket",
        "panel",
        "whiteboard",
        "pinboard",
        "noticeboard",
    }
    for oid, frame in wall_frames.items():
        if nodes[oid].get("category") not in panels:
            continue
        points = np.array([tuple(v) for v in bodies[oid]["vertices"]])
        eigenvalues, axes = np.linalg.eigh(np.cov(points.T))
        ratio = float(eigenvalues[0] / max(eigenvalues[1], 1e-12))
        axis = Vector(tuple(axes[:, 0]))
        if axis.dot(frame["normal"]) < 0:
            axis = -axis
        angle = math.atan2(axis.cross(frame["normal"]).z, axis.xy.dot(frame["normal"].xy))
        report = {
            "thin_axis_variance_ratio": ratio,
            "initial_normal_error_deg": math.degrees(axis.angle(frame["normal"])),
            "yaw_correction_deg": 0,
            "status": "not_applied",
        }
        if (
            repair
            and ratio <= 0.25
            and abs(axis.z) <= math.sin(math.radians(10))
            and math.radians(5) < abs(angle) <= math.radians(30)
        ):
            center = (bodies[oid]["lower"] + bodies[oid]["upper"]) / 2
            transform = (
                Matrix.Translation(center)
                @ Matrix.Rotation(angle, 4, "Z")
                @ Matrix.Translation(-center)
            )
            members = [member for member in family(oid) if member in roots]
            before = {member: rows(placement_matrices[member]) for member in members}
            for member in family(oid):
                if member in roots:
                    bodies[member] = rotated_body(bodies[member], transform)
                    placement_matrices[member] = transform @ placement_matrices[member]
            replay_events.append(
                {
                    "type": "wall_mount_alignment",
                    "object_id": oid,
                    "level": depths[oid] + 1,
                    "affected_ids": members,
                    "pivot_world": list(center),
                    "yaw_rad": angle,
                    "before": before,
                    "after": {member: rows(placement_matrices[member]) for member in members},
                }
            )
            report.update(
                yaw_correction_deg=math.degrees(angle),
                status="mounting_yaw_aligned",
                final_normal_error_deg=math.degrees(
                    (transform.to_3x3() @ axis).angle(frame["normal"])
                ),
            )
        elif report["initial_normal_error_deg"] <= 5:
            report["status"] = "already_parallel_within_tolerance"
        else:
            report["status"] = "mounting_plane_requires_review"
        wall_alignment[oid] = report

    def support_samples(oid, state):
        parent = nodes[oid].get("parent_id")
        if nodes[oid].get("relation") != "supported" or parent not in state:
            return None
        child, support = state[oid], state[parent]
        layers = (
            tuple(state[key] for key in covering_ids)
            if parent == "Floor0" and oid not in covering_ids
            else ()
        )
        cached = child.get("support_cache")
        if (
            cached
            and cached["support"] is support
            and len(cached["layers"]) == len(layers)
            and all(a is b for a, b in zip(cached["layers"], layers))
        ):
            return cached["samples"]
        if oid in soft_objects:
            points = child["vertices"] + child["samples"]
            step = max(1, math.ceil(len(points) / 2048))
            contacts = []
            for probe in points[::step]:
                hit, normal, _, _ = body_tree(support).find_nearest(probe)
                if hit is not None and normal.z >= 0.2 and (probe.xy - hit.xy).length <= tolerance:
                    contacts.append(
                        {
                            "gap_m": probe.z - hit.z,
                            "surface_owner": parent,
                            "point_world": list(hit),
                        }
                    )
            closest = min((abs(row["gap_m"]) for row in contacts), default=None)
            samples = (
                [row for row in contacts if abs(row["gap_m"]) <= closest + tolerance]
                if closest is not None
                else None
            )
            child["support_cache"] = {"support": support, "layers": layers, "samples": samples}
            return samples
        samples = []
        origin_z = max(child["upper"].z, support["upper"].z) + 1
        for p in child["probes"]:
            point = find_nearest_support_surface(body_tree(support), p, origin_z)
            if point is None:
                child["support_cache"] = {"support": support, "layers": layers, "samples": None}
                return None
            owner = parent
            if parent == "Floor0" and oid not in covering_ids:
                for covering in covering_ids:
                    layer = state[covering]
                    hit, normal, _, _ = body_tree(layer).ray_cast(
                        Vector((p.x, p.y, max(origin_z, layer["upper"].z + 1))), Vector((0, 0, -1))
                    )
                    if hit is not None and normal.z >= 0.2 and hit.z > point.z:
                        point, owner = hit, covering
            samples.append(
                {"gap_m": p.z - point.z, "surface_owner": owner, "point_world": list(point)}
            )
        child["support_cache"] = {"support": support, "layers": layers, "samples": samples}
        return samples

    def support_gap(oid, state):
        samples = support_samples(oid, state)
        return min(row["gap_m"] for row in samples) if samples else None

    def wall_gap(oid, state):
        frame = wall_frames[oid]
        normal = frame["normal"]
        child, wall = state[oid], state[frame["parent"]]
        distance = (
            (wall["upper"] - wall["lower"]).length + (child["upper"] - child["lower"]).length + 1
        )
        gaps = []
        for p in sample_contact_vertices(child["vertices"], normal):
            hit, face_normal, _, _ = body_tree(wall).ray_cast(p + normal * distance, -normal)
            if hit is None or face_normal.dot(normal) < 0.5:
                return None
            gaps.append((p - hit).dot(normal))
        return min(gaps)

    ignored = []
    for oid in roots:
        parent = nodes[oid].get("parent_id")
        if (
            nodes[oid].get("relation") == "attached"
            and parent in bodies
            and (nodes[parent].get("type") != "wall" or oid in wall_frames)
        ):
            ignored.append(tuple(sorted((oid, parent))))

    def evaluate(state):
        collisions = []
        ids = sorted(state)
        for index, first in enumerate(ids):
            for second in ids[index + 1 :]:
                if first not in roots and second not in roots or (first, second) in ignored:
                    continue
                a, b = state[first], state[second]
                overlap = [
                    min(a["upper"][i], b["upper"][i]) - max(a["lower"][i], b["lower"][i])
                    for i in range(3)
                ]
                if min(overlap) <= tolerance:
                    continue
                ta, tb = body_tree(a), body_tree(b)
                if (
                    ta.overlap(tb)
                    or b["closed"]
                    and any(point_inside(tb, p) for p in a["samples"])
                    or a["closed"]
                    and any(point_inside(ta, p) for p in b["samples"])
                ):
                    collisions.append(
                        {"ids": [first, second], "aabb_overlap_proxy_m": min(overlap)}
                    )
        support, wall_errors = [], []
        outside = []
        floor = state.get("Floor0")
        for oid in roots:
            if oid in wall_frames:
                gap = wall_gap(oid, state)
                if gap is None or abs(gap) > tolerance:
                    wall_errors.append(
                        {
                            "id": oid,
                            "parent": wall_frames[oid]["parent"],
                            "gap_m": gap,
                            "reason": "no_host_wall_surface"
                            if gap is None
                            else "wall_attachment_gap",
                        }
                    )
                if wall_alignment.get(oid, {}).get("status") == "mounting_plane_requires_review":
                    wall_errors.append(
                        {
                            "id": oid,
                            "parent": wall_frames[oid]["parent"],
                            "gap_m": None,
                            "reason": "mounting_plane_not_verified_parallel",
                        }
                    )
            if oid not in unresolved and nodes[oid].get("relation") == "supported":
                gap = support_gap(oid, state)
                if gap is None or abs(gap) > tolerance:
                    support.append(
                        {
                            "id": oid,
                            "gap_m": gap,
                            "reason": "no_support_surface" if gap is None else "support_gap",
                        }
                    )
            wall_anchored = oid in wall_frames
            ancestor = nodes[oid].get("parent_id")
            while ancestor is not None and not wall_anchored:
                wall_anchored = ancestor in wall_frames
                ancestor = nodes[ancestor].get("parent_id")
            if floor and not wall_anchored:
                for p in state[oid]["probes"]:
                    hit, _, _, _ = body_tree(floor).ray_cast(
                        Vector((p.x, p.y, floor["upper"].z + 1)), Vector((0, 0, -1))
                    )
                    if hit is None:
                        outside.append(oid)
                        break
        keys = (
            {("collision", *v["ids"]) for v in collisions}
            | {("support", v["id"]) for v in support}
            | {("outside", oid) for oid in outside}
            | {("wall_attachment", v["id"]) for v in wall_errors}
        )
        cost = (
            len(keys),
            sum(v["aabb_overlap_proxy_m"] for v in collisions)
            + sum(abs(v["gap_m"]) if v["gap_m"] is not None else 1 for v in support + wall_errors),
        )
        return dict(
            collisions=collisions,
            support_errors=support,
            wall_attachment_errors=wall_errors,
            outside_floor_ids=outside,
            keys=keys,
            cost=cost,
        )

    def summary(value):
        return {k: v for k, v in value.items() if k not in ("keys", "cost")}

    def phase_score(value, level):
        def relevant(key):
            kind, *ids = key
            if level == adjustment_levels[-1]:
                return True
            return all(
                oid not in roots or oid not in unresolved and depths[oid] + 1 <= level
                for oid in ids
            )

        keys = {key for key in value["keys"] if relevant(key)}
        gaps = sum(
            abs(row["gap_m"]) if row["gap_m"] is not None else 1
            for row in value["support_errors"] + value["wall_attachment_errors"]
            if relevant(("contact", row["id"]))
        )
        return keys, (len(keys), gaps)

    current = evaluate(bodies)
    if not repair:
        return {
            "enabled": False,
            "graph_placement": placement,
            "passed": not current["keys"] and not unresolved,
            "final": summary(current),
            "unresolved_support": unresolved,
        }
    initial = summary(current)
    history, attempts = [], []
    initial_bodies = bodies.copy()
    measurement_restorations = {}
    finished_levels = set()
    adjustment_levels = sorted({depths[i] + 1 for i in roots if i not in unresolved})
    for level, round_number in [
        (level, number) for level in adjustment_levels for number in range(rounds)
    ]:
        if round_number == 0 and measured_child_xy:
            for oid, xy in measured_child_xy.items():
                if depths[oid] + 1 != level:
                    continue
                if oid in unresolved:
                    raise ValueError(f"Unresolved parent of XY target: {oid}")
                parent = nodes[oid]["parent_id"]
                target = Vector((xy[0], xy[1], 0)) + Vector(
                    (offsets[parent].x, offsets[parent].y, 0)
                )
                center = (bodies[oid]["lower"] + bodies[oid]["upper"]) / 2
                delta = Vector((target.x - center.x, target.y - center.y, 0))
                members = [member for member in family(oid) if member in roots]
                before = {
                    member: rows(Matrix.Translation(offsets[member]) @ placement_matrices[member])
                    for member in members
                }
                for member in members:
                    bodies[member] = translated_body(bodies[member], delta)
                    placement_matrices[member] = (
                        Matrix.Translation(delta) @ placement_matrices[member]
                    )
                after = {
                    member: rows(Matrix.Translation(offsets[member]) @ placement_matrices[member])
                    for member in members
                }
                measurement_restorations[oid] = {
                    "measured_xy_m": list(xy),
                    "delta_m": list(delta),
                    "before": before,
                    "after": after,
                    "source": "explicit_stage04_layout_xy",
                }
                replay_events.append(
                    {
                        "type": "translation",
                        "source": "explicit_stage04_layout_xy",
                        "object_id": oid,
                        "level": level,
                        "round": 0,
                        "affected_ids": members,
                        "delta_m": list(delta),
                        "before": before,
                        "after": after,
                    }
                )
            current = evaluate(bodies)
        if level in finished_levels:
            continue
        changed = False
        for oid in sorted(key for key in movable if depths[key] + 1 == level):
            members = [key for key in family(oid) if key in roots]
            current_keys, current_cost = phase_score(current, level)
            involved = [
                row
                for row in current["collisions"]
                if any(key in members for key in row["ids"])
                and ("collision", *row["ids"]) in current_keys
            ]
            affected_errors = (
                any(
                    v["id"] == oid
                    for v in current["support_errors"] + current["wall_attachment_errors"]
                )
                or oid in current["outside_floor_ids"]
            )
            if not involved and not affected_errors:
                continue
            shifts = []
            for pair in involved:
                a, b = pair["ids"]
                if a in members and b in members:
                    continue
                moving, obstacle = (
                    (bodies[a], bodies[b]) if a in members else (bodies[b], bodies[a])
                )
                for axis in (0, 1):
                    for amount in (
                        obstacle["lower"][axis] - moving["upper"][axis] - clearance,
                        obstacle["upper"][axis] - moving["lower"][axis] + clearance,
                    ):
                        delta = Vector()
                        delta[axis] = amount
                        shifts.append(delta)
            direct_shifts = list(shifts)
            for step in (0.05, 0.1, 0.2, 0.3, 0.4):
                for angle in range(0, 360, 45):
                    shifts.append(
                        Vector(
                            (
                                step * math.cos(math.radians(angle)),
                                step * math.sin(math.radians(angle)),
                                0,
                            )
                        )
                    )
            if oid in wall_frames:
                tangent = wall_frames[oid]["tangent"]
                shifts = [
                    tangent * delta.dot(tangent) + Vector((0, 0, delta.z)) for delta in shifts
                ]
                direct_shifts = [
                    tangent * delta.dot(tangent) + Vector((0, 0, delta.z))
                    for delta in direct_shifts
                ]
                shifts += [
                    tangent * step + Vector((0, 0, dz))
                    for step in (-0.4, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.4)
                    for dz in (0, -0.1, 0.1, -0.2, 0.2)
                ]
            if affected_errors:
                shifts.append(Vector())
            if involved and nodes[oid].get("relation") == "supported":
                shifts.extend(
                    Vector((0, 0, lift)) for lift in (0, tolerance * 0.5, tolerance * 0.9)
                )
            if oid in soft_objects and (involved or affected_errors):
                shifts.extend(
                    Vector((0, 0, dz)) for dz in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.15, 0.2, 0.25)
                )
                for step in (0.1, 0.2, 0.3, 0.4):
                    for angle in range(0, 360, 45):
                        shifts.extend(
                            Vector(
                                (
                                    step * math.cos(math.radians(angle)),
                                    step * math.sin(math.radians(angle)),
                                    dz,
                                )
                            )
                            for dz in (-0.1, 0.1, 0.2)
                        )
            best = None
            seen = set()
            direct_keys = {tuple(round(v, 6) for v in value) for value in direct_shifts}
            for delta in sorted(
                shifts,
                key=lambda value: (
                    0
                    if value.length < 1e-8
                    else 1
                    if tuple(round(v, 6) for v in value) in direct_keys
                    else 2,
                    value.length,
                ),
            ):
                key = tuple(round(v, 6) for v in delta)
                if key in seen:
                    continue
                seen.add(key)
                if len(seen) > int(options.get("max_candidates_per_object", 36)):
                    break
                trial = dict(bodies)
                for member in members:
                    trial[member] = translated_body(bodies[member], delta)
                gap = wall_gap(oid, trial) if oid in wall_frames else support_gap(oid, trial)
                if gap is None:
                    continue
                contact_lift = (
                    delta.z
                    if oid not in wall_frames
                    and abs(delta.x) + abs(delta.y) < 1e-8
                    and 0 < delta.z < tolerance
                    else 0
                )
                if oid in soft_objects and abs(delta.z) >= tolerance:
                    contact_lift = tolerance * 0.5
                delta = (
                    delta - wall_frames[oid]["normal"] * gap
                    if oid in wall_frames
                    else delta + Vector((0, 0, -gap + contact_lift))
                )
                if abs(offsets[oid].z + delta.z) > max_vertical or any(
                    (offsets[m] + delta).length > max_shift for m in members
                ):
                    continue
                for member in members:
                    trial[member] = translated_body(bodies[member], delta)
                value = evaluate(trial)
                keys, cost = phase_score(value, level)
                accepted = keys <= current_keys and cost < current_cost
                attempts.append(
                    {
                        "level": level,
                        "round": round_number + 1,
                        "id": oid,
                        "delta_m": list(delta),
                        "eligible": accepted,
                        "issue_count": cost[0],
                        "contact_gap_cost": cost[1],
                    }
                )
                if accepted and (
                    best is None
                    or (cost, delta.length) < (phase_score(best[0], level)[1], best[1].length)
                ):
                    best = value, delta, trial
            if best:
                current, delta, bodies = best
                before = {
                    member: rows(Matrix.Translation(offsets[member]) @ placement_matrices[member])
                    for member in members
                }
                for member in members:
                    offsets[member] += delta
                replay_events.append(
                    {
                        "type": "translation",
                        "object_id": oid,
                        "level": level,
                        "round": round_number + 1,
                        "affected_ids": members,
                        "delta_m": list(delta),
                        "before": before,
                        "after": {
                            member: rows(
                                Matrix.Translation(offsets[member]) @ placement_matrices[member]
                            )
                            for member in members
                        },
                        "remaining_issue_count": current["cost"][0],
                    }
                )
                history.append(
                    {
                        "level": level,
                        "round": round_number + 1,
                        "id": oid,
                        "follow_ids": members[1:],
                        "delta_m": list(delta),
                        "remaining_issue_count": current["cost"][0],
                    }
                )
                changed = True
        if not changed:
            finished_levels.add(level)

    moved = [oid for oid, delta in offsets.items() if delta.length > 1e-8]
    if (
        moved
        or measurement_restorations
        or any(row["status"] == "mounting_yaw_aligned" for row in wall_alignment.values())
    ):
        aligned = {
            member
            for event in replay_events
            if event["type"] == "wall_mount_alignment"
            for member in event["affected_ids"]
        }
        apply_repair_translations(roots, placement_matrices, offsets, aligned)
    matrix_errors = {
        oid: max(
            abs(roots[oid].matrix_world[i][j] - placement_matrices[oid][i][j])
            for i in range(3)
            for j in range(3)
        )
        for oid in roots
    }
    if max(matrix_errors.values(), default=0) > 1e-5:
        raise ValueError("Wall attachment rotation or scale exceeded bounds")
    scale_error = max(
        (
            float(
                np.max(
                    np.abs(
                        np.linalg.svd(np.array(root.matrix_world)[:3, :3], compute_uv=False)
                        - np.linalg.svd(np.array(initial_matrices[oid])[:3, :3], compute_uv=False)
                    )
                )
            )
            for oid, root in roots.items()
        ),
        default=0,
    )
    if scale_error > 1e-5:
        raise ValueError("Layout repair changed model scale")
    final_bodies = {oid: extract_collision_body(owned[oid]) for oid in roots}
    final_bodies.update({oid: body for oid, body in initial_bodies.items() if oid not in roots})
    checked = evaluate(final_bodies)
    consistency = verify_evaluated_repair_geometry(
        bodies, final_bodies, current["keys"], checked["keys"]
    )
    return {
        "enabled": True,
        "graph_placement": placement,
        "passed": not checked["keys"] and not unresolved and consistency["checks_match"],
        "initial": initial,
        "final": summary(checked),
        "search_scene_consistency": consistency,
        "settings": {
            "contact_tolerance_m": tolerance,
            "clearance_m": clearance,
            "max_translation_m": max_shift,
            "max_vertical_translation_m": max_vertical,
            "max_rounds": rounds,
        },
        "accepted_updates": history,
        "candidate_attempts": attempts,
        "translations_m": {oid: list(v) for oid, v in offsets.items()},
        "measurement_restorations": measurement_restorations,
        "floor_coverings": covering_alignment,
        "replay_initial_matrices": {oid: rows(matrix) for oid, matrix in initial_matrices.items()},
        "replay_final_matrices": {oid: rows(root.matrix_world) for oid, root in roots.items()},
        "replay_events": replay_events,
        "locked": locked,
        "unresolved_support": unresolved,
        "open_mesh_ids": [oid for oid, body in final_bodies.items() if not body["closed"]],
        "attached_parent_contact_exemptions": [list(pair) for pair in ignored],
        "support_contacts": {
            oid: {
                "parent": nodes[oid]["parent_id"],
                "minimum_sample_gap_m": support_gap(oid, final_bodies),
                "maximum_sample_gap_m": max(
                    (row["gap_m"] for row in support_samples(oid, final_bodies) or []), default=None
                ),
                "actual_surface_owners": sorted(
                    {row["surface_owner"] for row in support_samples(oid, final_bodies) or []}
                ),
                "sample_count": len(support_samples(oid, final_bodies) or []),
                "source": (
                    "explicit_soft_mesh_surface_to_parent_contact"
                    if oid in soft_objects
                    else "evaluated_mesh_vertex_to_parent_bvh_ray"
                ),
            }
            for oid in roots
            if oid not in unresolved and nodes[oid].get("relation") == "supported"
        },
        "wall_attachments": {
            oid: {
                "parent": frame["parent"],
                "normal": list(frame["normal"]),
                "tangent": list(frame["tangent"]),
                "side_source": frame["side_source"],
                "final_gap_m": wall_gap(oid, final_bodies),
            }
            for oid, frame in wall_frames.items()
        },
        "max_linear_matrix_error": max(matrix_errors.values(), default=0),
        "max_scale_singular_value_error": scale_error,
        "wall_mount_alignment": wall_alignment,
        "initial_geometry_stage": (
            "after_recorded_floor_finish_and_mount_alignment_before_translation"
            if covering_alignment
            else "after_recorded_mount_alignment_before_translation"
        ),
        "adjusted_levels": adjustment_levels,
        "processing_order": "parent_before_child",
        "animation_policy": "final_pose_frozen_after_layout_repair"
        if moved
        or measurement_restorations
        or any(v["status"] == "mounting_yaw_aligned" for v in wall_alignment.values())
        else "unchanged",
        "limitations": [
            "Open meshes support surface intersection tests only",
            "Friction and dynamic stability require separate tests",
            "AABB overlap ranks the search and is not a penetration depth",
        ],
    }


def assemble_scene(job_file):
    """Place assets, apply accepted world transforms and publish the evaluated room in metres."""
    with open(job_file) as stream:
        job = json.load(stream)
    output = job["output"]
    os.makedirs(output, exist_ok=True)

    CATEGORIES.update({oid: obj["category"] for oid, obj in job["shell"]["objects"].items()})
    scene = InitialSceneBuilder(job["scene_id"], os.path.join(output, "room.glb"))
    clear_scene()
    bpy.context.scene.frame_set(0)
    imported, mapping = scene._build_shell_from_compact(job["shell"])
    walls = [obj for obj in imported if re.fullmatch(r"Wall\d+", obj.name)]
    floors = [obj for obj in imported if obj.name == "Floor0"]
    for obj in walls + floors:
        move_to_collection(obj, get_or_make_collection(COLL_SHELL))
    room_center = sum((obj.matrix_world.translation for obj in walls), Vector()) / max(
        len(walls), 1
    )
    thickened = thicken_walls(walls, room_center, floor_tris=_floor_triangles(floors))
    cuts = {opening: cut_opening(opening, wall) for opening, wall in mapping.items()}
    for oid, model in job["models"].items():
        target = job["shell"]["objects"][oid]
        wall = job["shell"]["walls"].get(target.get("host_wall"))
        if not scene._place_in_box(model, oid, wall, target.get("view_center_xy")):
            raise ValueError(f"Model has no target box: {oid}")
    for oid in [*job["shell"]["objects"], *mapping]:
        obj = bpy.data.objects.get(oid)
        if obj is not None and obj.type == "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)
    scene._flatten_shell()
    scene._apply_blank_shell()
    scene.index()
    grounded = scene._ground_visual_furniture()
    scene.index()
    scene._apply_shell_transforms()
    oriented = apply_object_orientations(job.get("orientations", {}))
    scene.index()
    roots = {obj["room_id"]: obj for obj in bpy.context.scene.objects if obj.get("room_id")}
    repair = None
    if "scene_graph" in job:
        if set(job["models"]) != set(oriented):
            raise ValueError("Every published model needs a verified orientation")
        graph = job["scene_graph"]
        for node in graph["nodes"]:
            if node["type"] == "wall":
                node["geometry"] = job["shell"]["walls"][node["id"]]
        repair = inspect_scene_contacts(
            bpy.context.scene, roots, graph, repair=job.get("repair_initial_contacts", False)
        )
        # The solver works in world space. Bind only the finished rest poses so that
        # its inherited parent translations are never applied a second time.
        for node in graph["nodes"]:
            if node["id"] not in roots or node["parent_id"] is None:
                continue
            parent = bpy.data.objects.get(node["parent_id"])
            if parent is None:
                if node["parent_id"] in job["shell"]["objects"]:
                    raise ValueError(f"Missing parent object: {node['parent_id']}")
                continue  # A ceiling can be authored later during background refinement.
            child = roots[node["id"]]
            world = child.matrix_world.copy()
            child.parent = parent
            child.matrix_world = world
            child["attached_to" if node["relation"] == "attached" else "rests_on"] = parent.name
            bpy.context.view_layer.update()
    scene.export_glb()
    if "scene_graph" in job:
        # Keep exported GLB node names addressable by graph ID for refinement.
        # Blender users select the same handles by the semantic asset name.
        for oid, handle in roots.items():
            label = Path(job["models"][oid]).stem
            # Some imported meshes already own the asset name. Keep part names stable.
            handle.name = f"{label} [asset]" if bpy.data.objects.get(label) else label
        scene.index()
    current = bpy.context.scene
    cameras = (
        install_observation_cameras(current, job["observations"]) if "observations" in job else []
    )
    scene.export_layout(os.path.join(output, "scene_layout.json"), cameras)
    if cameras or "preview_view" in job:
        if not cameras:
            create_reference_camera(current, job["preview_view"])
        current.render.engine = "CYCLES"
        current.cycles.samples = 16
        current.render.resolution_percentage = 60
        sun = bpy.data.objects.new("RoomSun", bpy.data.lights.new("RoomSun", "SUN"))
        current.collection.objects.link(sun)
        sun.rotation_euler = tuple(map(math.radians, (30, -20, -35)))
        sun.data.energy = 3
        current.render.filepath = os.path.join(output, "room_preview.png")
        bpy.ops.render.render(write_still=True)
        bpy.data.lights.remove(sun.data, do_unlink=True)
        current.render.resolution_percentage = 100
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(output, "room.blend"))
    with open(os.path.join(output, "assembly_report.json"), "w") as stream:
        json.dump(
            {
                "layout_repair": repair,
                "placed": list(job["models"]),
                "orientations_applied": oriented,
                "missing": job["missing"],
                "thickened_walls": thickened,
                "opening_cuts": cuts,
                "grounded_objects": grounded,
                "geometry_up": "Z",
                "glb_up": "Y",
                "units": "m",
                "semantic_front_verified": False,
            },
            stream,
            indent=2,
        )


def serve(job):
    """Keep one observation scene alive for candidate renders and parent-to-child pose updates."""
    bpy.ops.wm.open_mainfile(filepath=job["scene"])
    scene = bpy.context.scene
    scene.frame_set(job.get("source_frame", 0))
    baseline = {obj: obj.matrix_world.copy() for obj in scene.objects}
    for obj in scene.objects:
        if obj.constraints or obj.rigid_body or (obj.animation_data and obj.animation_data.drivers):
            raise ValueError(f"Unsupported rig or constraint on {obj.name}")
        obj.animation_data_clear()
    for obj in sorted(scene.objects, key=lambda obj: len(ancestors(obj))):
        obj.matrix_world = baseline[obj]
    roots = {obj["room_id"]: obj for obj in scene.objects if obj.get("room_id")}
    initial = {oid: root.matrix_world.copy() for oid, root in roots.items()}
    active = None
    cameras = []
    observation = None
    for line in sys.stdin:
        try:
            message = json.loads(line)
            operation = message["operation"]
            if operation == "close":
                break
            if operation == "begin":
                if active is not None:
                    raise ValueError("Previous target still active")
                config = message["config"]
                root = roots[config["object_id"]]
                lower, upper = world_bbox(mesh_descendants(root))
                config["support_center_world"] = [
                    (lower.x + upper.x) / 2,
                    (lower.y + upper.y) / 2,
                    lower.z,
                ]
                config["support_plane_z"] = lower.z
                config["follow_objects"] = [
                    roots[oid].name for oid in config.pop("follow_ids") if oid in roots
                ]
                support = config.pop("support_id")
                support_root = roots.get(support) or bpy.data.objects.get(support or "")
                config["support_objects"] = (
                    [obj.name for obj in mesh_descendants(support_root)] if support_root else []
                )
                if support_root and support_root.type == "MESH":
                    config["support_objects"].append(support_root.name)
                anchor = (
                    root.matrix_world
                    @ initial[config["object_id"]].inverted()
                    @ Vector(config["layout_center_world"])
                )
                offset = anchor - Vector(config["evidence_center_world"])
                for view in config["views"]:
                    pose = Matrix(view["camera_to_world_cv"])
                    pose.translation += offset
                    view["camera_to_world_cv"] = matrix_rows(pose)
                    view["camera_translation_compensation_m"] = list(offset)
                scene, root, pivot, own_meshes, moving = prepare_scene(
                    config, reuse_loaded_scene=True
                )
                observation = prepare_native_observation(config, own_meshes)
                if observation:
                    config["native_observation"] = observation["report"]
                cameras = [create_reference_camera(scene, view) for view in config["views"]]
                active = config, root, pivot, own_meshes, moving
                response = {
                    "config": config,
                    "initial_matrix_world": matrix_rows(root.matrix_world),
                }
            elif operation == "surface":
                config, root, pivot, own_meshes, moving = active
                directory = Path(message["directory"])
                directory.mkdir(parents=True, exist_ok=True)
                points = sample_object_surface(
                    observation["meshes"] if observation else own_meshes,
                    count=message.get("count", 12000),
                )
                path = directory / "model_surface.npz"
                np.savez_compressed(path, points=points.astype(np.float32))
                response = {
                    "model_surface": str(path),
                    "point_count": len(points),
                    "coordinate_frame": "Blender Z-up meters",
                    "matrix_world": matrix_rows(root.matrix_world),
                }
            elif operation in ("render", "check", "finish"):
                config, root, pivot, own_meshes, moving = active
                set_yaw(pivot, message["yaw"])
                if observation:
                    set_yaw(observation["pivot"], message["yaw"])
                response = {
                    "matrix_world": matrix_rows(root.matrix_world),
                    "geometry": check_pose(config, own_meshes, moving, pivot),
                }
                if operation == "render":
                    directory = Path(message["directory"])
                    directory.mkdir(parents=True, exist_ok=True)
                    response["views"] = []
                    subjects = observation["meshes"] if observation else own_meshes
                    if observation:
                        response["native_observation"] = observation["report"]
                    hidden = {obj: obj.hide_render for obj in scene.objects if obj.type == "MESH"}
                    try:
                        for obj in hidden:
                            obj.hide_render = obj not in subjects
                        scene.render.film_transparent = True
                        scene.render.image_settings.color_mode = "RGBA"
                        for view, camera in zip(config["views"], cameras):
                            configure_reference_view(scene, camera, view)
                            bbox = compute_render_box(scene, camera, subjects)
                            image = directory / f"{view['id']}.png"
                            scene.render.filepath = str(image)
                            bpy.ops.render.render(write_still=True)
                            response["views"].append(
                                {"id": view["id"], "image": str(image), "bbox": bbox}
                            )
                    finally:
                        for obj, value in hidden.items():
                            obj.hide_render = value
                        scene.render.film_transparent = False
                elif operation == "finish":
                    remove_native_observation(observation)
                    observation = None
                    for camera in cameras:
                        data = camera.data
                        bpy.data.objects.remove(camera, do_unlink=True)
                        bpy.data.cameras.remove(data)
                    cameras, active = [], None
            elif operation == "matrices":
                if active is not None:
                    raise ValueError("An object is still being evaluated")
                response = {oid: matrix_rows(obj.matrix_world) for oid, obj in roots.items()}
            else:
                raise ValueError(f"Unknown operation: {operation}")
            print("GAMES_RESULT " + json.dumps(response), flush=True)
        except Exception as exc:
            print(
                "GAMES_RESULT " + json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True
            )


if __name__ == "__main__":
    mode, job_file = sys.argv[sys.argv.index("--") + 1 :]
    if mode == "observe":
        serve(json.loads(Path(job_file).read_text()))
    elif mode == "assemble":
        assemble_scene(job_file)
    else:
        raise ValueError(f"Unknown Blender task: {mode}")

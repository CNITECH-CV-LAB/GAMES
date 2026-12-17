"""Apply validated material and lighting edits, render calibrated views and verify Blender exports."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

# Blender locates the checkout relative to this worker when it ignores the host PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scene_initialization.build_room_geometry import set_camera_intrinsics
from scene_refinement.blender.edit_appearance_surfaces import (
    UnsupportedAppearanceEdit,
    apply_emissive_surfaces,
    apply_material,
    has_native_emission,
    measure_fit_surfaces,
    render_color_response,
    select_bake_resolution,
    srgb_to_linear,
    verify_surface_maps,
)
from utils.store_artifacts import write_json as save_json


def object_owner(obj):
    while obj:
        if obj.get("room_id"):
            return str(obj["room_id"])
        obj = obj.parent
    return None


# Fingerprint topology, local vertices, non-light hierarchy, transforms, visibility and animation.
# Materials, UVs and lighting are editable.
def geometry_signature():
    result = {}
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" or obj.name.startswith("__appearance_camera"):
            continue
        item = {
            "type": obj.type,
            "parent": obj.parent.name if obj.parent else None,
            "matrix": [list(row) for row in obj.matrix_world],
            "hide_render": obj.hide_render,
            "hide_viewport": obj.hide_viewport,
            "action": obj.animation_data.action.name
            if obj.animation_data and obj.animation_data.action
            else None,
            "identity": {
                k: obj.get(k)
                for k in ("room_id", "category", "rests_on", "attached_to", "articulation_type")
            },
        }
        if obj.type == "MESH":
            coordinates = np.array([list(v.co) for v in obj.data.vertices], dtype=np.float64)
            topology = [[int(i) for i in p.vertices] for p in obj.data.polygons]
            item["mesh"] = hashlib.sha256(
                coordinates.tobytes() + json.dumps(topology).encode()
            ).hexdigest()
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            try:
                mesh.calc_loop_triangles()
                positions = np.array(
                    [list(evaluated.matrix_world @ vertex.co) for vertex in mesh.vertices],
                    dtype=np.float64,
                )
                triangles = np.array(
                    [list(face.vertices) for face in mesh.loop_triangles], dtype=np.int32
                )
                item["evaluated_mesh"] = hashlib.sha256(
                    positions.round(7).tobytes() + triangles.tobytes()
                ).hexdigest()
            finally:
                evaluated.to_mesh_clear()
        result[obj.name] = item
    return result


def indexed_mesh_geometry(mesh):
    """Keep vertex indices and face winding while ignoring Blender's face enumeration."""

    def oriented(face):
        indices = tuple(face.vertices)
        start = min(indices)
        return min(indices[i:] + indices[:i] for i, value in enumerate(indices) if value == start)

    mesh.calc_loop_triangles()
    return (
        tuple(tuple(vertex.co) for vertex in mesh.vertices),
        sorted(tuple(sorted(edge.vertices)) for edge in mesh.edges),
        sorted(oriented(face) for face in mesh.polygons),
        sorted(oriented(face) for face in mesh.loop_triangles),
    )


def rebuilt_mesh_geometry(names):
    graph = bpy.context.evaluated_depsgraph_get()
    result = {}
    for name in names:
        obj = bpy.data.objects[name]
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            result[name] = indexed_mesh_geometry(obj.data), indexed_mesh_geometry(mesh)
        finally:
            evaluated.to_mesh_clear()
    return result


def verify_rebuilt_geometry(request, expected, actual):
    """Check independent recipe rebuilds when Blender reorders equivalent mesh faces."""
    if expected.keys() != actual.keys():
        raise ValueError("The rebuilt room has a different object inventory")
    changed = [name for name in actual if actual[name] != expected[name]]
    for name in changed:
        different = {key for key in actual[name] if actual[name][key] != expected[name].get(key)}
        if (
            actual[name].keys() != expected[name].keys()
            or actual[name]["type"] != "MESH"
            or different - {"mesh", "evaluated_mesh"}
        ):
            raise ValueError(f"The rebuilt room changed protected object properties: {name}")
    rebuilt = rebuilt_mesh_geometry(changed)
    bpy.ops.wm.open_mainfile(filepath=request["geometry_reference_blend"])
    if geometry_signature() != expected:
        raise ValueError("The adopted geometry reference differs from the original room")
    reference = rebuilt_mesh_geometry(changed)
    for name in changed:
        if reference[name] != rebuilt[name]:
            raise ValueError(f"The rebuilt room changed mesh geometry: {name}")
    bpy.ops.wm.open_mainfile(filepath=request["blend"])
    select_cycles_device(request.get("render_device", "CPU"))


# Protect actual texture pixels, all UV layers and per-face base-color sources even when materials
# are shared.
def foreground_texture_signature(surfaces):
    result, image_hashes = {}, {}
    surfaces = [
        leaf
        for surface in surfaces
        for leaf in surface.get("members", [surface])
        if surface.get("texture_editable") is False
    ]
    for name in sorted({s["mesh"] for s in surfaces}):
        obj = bpy.data.objects[name]
        uv_hash = hashlib.sha256()
        for layer in obj.data.uv_layers:
            values = np.empty(len(layer.data) * 2, dtype=np.float32)
            layer.data.foreach_get("uv", values)
            uv_hash.update(layer.name.encode() + values.tobytes() + bytes([layer.active_render]))
        material_hashes = []
        for material in obj.data.materials:
            images, base = [], []
            if material and material.use_nodes:
                for node in material.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image:
                        image = node.image
                        if image.name not in image_hashes:
                            values = np.empty(len(image.pixels), dtype=np.float32)
                            image.pixels.foreach_get(values)
                            image_hashes[image.name] = hashlib.sha256(values.tobytes()).hexdigest()
                        images.append((image.name, image_hashes[image.name]))
                    if node.type == "BSDF_PRINCIPLED":
                        socket = node.inputs["Base Color"]
                        base.append(
                            {
                                "value": list(socket.default_value),
                                "source": [
                                    (link.from_node.name, link.from_socket.name)
                                    for link in socket.links
                                ],
                            }
                        )
            material_hashes.append(
                hashlib.sha256(
                    json.dumps([sorted(images), base], sort_keys=True).encode()
                ).hexdigest()
            )
        # A new material slot may isolate physical parameters while preserving each face's original
        # texture and color.
        face_materials = [
            material_hashes[p.material_index] if p.material_index < len(material_hashes) else None
            for p in obj.data.polygons
        ]
        result[name] = {
            "uv": uv_hash.hexdigest(),
            "face_textures": hashlib.sha256(json.dumps(face_materials).encode()).hexdigest(),
        }
    return result


def material_summary(material):
    if material is None:
        return {"name": None, "images": []}

    result = {
        "name": material.name,
        "images": [],
        "color_space": "linear",
        "has_native_emission": has_native_emission(material),
        "appearance_source": material.get("appearance_source"),
        "linked_inputs": [],
    }
    if material.get("appearance_photo_calibration"):
        result["appearance_photo_calibration"] = json.loads(
            material["appearance_photo_calibration"]
        )
    if material.get("appearance_bake_density"):
        result["appearance_bake_density"] = json.loads(material["appearance_bake_density"])
    if material.get("masked_surface_restoration"):
        result["masked_surface_restoration"] = material["masked_surface_restoration"]
    if material.use_nodes:
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                result["images"].append(node.image.name)
            if node.type == "BSDF_PRINCIPLED":
                result["linked_inputs"] = [
                    socket.name for socket in node.inputs if socket.is_linked
                ]
                for key in (
                    "Base Color",
                    "Roughness",
                    "Metallic",
                    "Transmission Weight",
                    "Specular IOR Level",
                    "Emission Strength",
                ):
                    if key in node.inputs:
                        value = node.inputs[key].default_value
                        result[key] = list(value) if hasattr(value, "__len__") else value
    return result


# Estimate photo-to-atlas density only for explicit UV connections and recognizable baked base
# color. Custom shaders have unknown density.
def describe_photo_bake_density(obj, material, polygons):
    if not material or material.get("appearance_source") != "photo" or not material.use_nodes:
        return None
    shader = next(
        (node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None
    )
    if shader is None or not shader.inputs["Base Color"].links:
        return None
    baked = shader.inputs["Base Color"].links[0].from_node
    if baked.type != "TEX_IMAGE" or not baked.image or not baked.inputs["Vector"].links:
        return None
    target_map = baked.inputs["Vector"].links[0].from_node
    sources = [
        node
        for node in material.node_tree.nodes
        if node.type == "TEX_IMAGE"
        and node.image
        and Path(node.image.filepath).name == "color.png"
        and node.inputs["Vector"].links
        and any(link.to_node.type == "MIX_RGB" for link in node.outputs["Alpha"].links)
    ]
    if target_map.type != "UVMAP" or not sources:
        return None
    source = sources[-1]
    source_map = source.inputs["Vector"].links[0].from_node
    if (
        source_map.type != "UVMAP"
        or not obj.data.uv_layers.get(source_map.uv_map)
        or not obj.data.uv_layers.get(target_map.uv_map)
    ):
        return None
    _, result = select_bake_resolution(
        obj,
        source_map.uv_map,
        tuple(source.image.size),
        target_map.uv_map,
        polygons,
        max(baked.image.size),
    )
    result["suggested_resolution"] = result["resolution"]
    result["resolution"] = min(baked.image.size)
    result["density_preserved"] = result["resolution"] + 1e-6 >= result["required_resolution"]
    return result


# Update the initial polygon inventory in place so added slots do not renumber surfaces or require
# reclustering dense meshes.
def summarize_surfaces(surfaces):
    output = []
    for surface in surfaces:
        if surface.get("members"):
            summaries = summarize_surfaces(surface["members"])
            unique = {}
            for row in summaries:
                key = json.dumps(
                    {k: v for k, v in row["material"].items() if k != "name"}, sort_keys=True
                )
                unique.setdefault(key, row["material"])
            material = (
                next(iter(unique.values()))
                if len(unique) == 1
                else {
                    "name": "multiple_parts",
                    "parts": list(unique.values()),
                    "images": sorted(
                        {name for row in summaries for name in row["material"].get("images", [])}
                    ),
                }
            )
            output.append(
                {
                    key: value
                    for key, value in {**surface, "material": material}.items()
                    if key != "members"
                }
            )
            continue
        obj = bpy.data.objects[surface["mesh"]]
        slots = sorted({obj.data.polygons[index].material_index for index in surface["polygons"]})
        materials = [
            material_summary(obj.data.materials[slot] if slot < len(obj.data.materials) else None)
            for slot in slots
        ]
        summary = (
            materials[0]
            if len(materials) == 1
            else {
                "name": "multiple_parts",
                "parts": materials,
                "images": sorted(
                    {image for material in materials for image in material.get("images", [])}
                ),
            }
        )
        if surface.get("texture_editable") and len(slots) == 1:
            slot = slots[0]
            material = obj.data.materials[slot] if slot < len(obj.data.materials) else None
            density = describe_photo_bake_density(obj, material, surface["polygons"])
            if density:
                summary["appearance_bake_density"] = density
        output.append(
            {
                key: value
                for key, value in {**surface, "material": summary}.items()
                if key != "polygons"
            }
        )
    return output


# Group repeated parts by stable owner and existing material, retaining every face. Keep verified
# background planes separate for projection.
def group_foreground_materials(surfaces, texture_owners):
    groups, output = {}, []
    for surface in surfaces:
        if surface["owner"] in texture_owners or surface["owner"] is None:
            output.append(surface)
            continue
        signature = json.dumps(
            {
                k: v
                for k, v in surface["material"].items()
                if k not in ("name", "has_native_emission")
            },
            sort_keys=True,
        )
        groups.setdefault((surface["owner"], signature), []).append(surface)
    for (owner, signature), members in sorted(groups.items()):
        bounds = np.asarray([surface["bounds"] for surface in members])
        identifier = hashlib.sha256(signature.encode()).hexdigest()[:12]
        output.append(
            {
                "id": f"{owner}::material_{identifier}",
                "owner": owner,
                "mesh": members[0]["mesh"],
                "slot": members[0]["slot"],
                "plane": None,
                "bounds": [bounds[:, 0].min(0).tolist(), bounds[:, 1].max(0).tolist()],
                "material": members[0]["material"],
                "members": members,
                "part_count": len(members),
            }
        )
    return output


# Group faces by object, material slot and coplanarity. Plane coordinates are Z-up metres, with
# normal = u cross v and v oriented upward where possible.
def inspect_surfaces(texture_owners=None):
    surfaces = []
    for obj in sorted(bpy.data.objects, key=lambda item: item.name):
        if obj.type != "MESH" or obj.hide_render or not obj.data.polygons:
            continue
        owner = object_owner(obj)
        if owner is None and obj.name.lower().startswith(("wall", "floor", "ceiling")):
            owner = obj.name.split(".")[0]
        vertices = np.array([list(obj.matrix_world @ v.co) for v in obj.data.vertices])
        base = {
            "mesh": obj.name,
            "owner": owner,
            "bounds": [vertices.min(0).tolist(), vertices.max(0).tolist()],
        }
        groups = {}
        for poly in obj.data.polygons:
            groups.setdefault(poly.material_index, []).append(poly.index)
        planes = []
        for slot, indices in sorted(groups.items()):
            mat = obj.data.materials[slot] if slot < len(obj.data.materials) else None
            surfaces.append(
                {
                    **base,
                    "id": f"{obj.name}::slot{slot}",
                    "polygons": indices,
                    "slot": slot,
                    "plane": None,
                    "material": material_summary(mat),
                }
            )
            if texture_owners is not None and owner not in texture_owners:
                continue
            planar = {}
            for index in indices:
                poly = obj.data.polygons[index]
                points = vertices[list(poly.vertices)]
                normal = obj.matrix_world.to_3x3().inverted().transposed() @ poly.normal
                normal.normalize()
                key = (*np.round(normal, 3), round(float(np.asarray(normal) @ points.mean(0)), 3))
                planar.setdefault(key, []).append(index)
            for key, faces in planar.items():
                points = vertices[
                    sorted({i for face in faces for i in obj.data.polygons[face].vertices})
                ]
                # Round normals only for grouping. On long walls rounded normals would bias the
                # measured thickness.
                first_normal = obj.data.polygons[faces[0]].normal
                normal = np.asarray(
                    obj.matrix_world.to_3x3().inverted().transposed() @ first_normal, dtype=float
                )
                normal /= np.linalg.norm(normal)
                v_axis = np.array([0.0, 0.0, 1.0])
                if abs(normal @ v_axis) > 0.95:
                    v_axis = np.array([0.0, 1.0, 0.0])
                v_axis -= (v_axis @ normal) * normal
                v_axis /= np.linalg.norm(v_axis)
                u_axis = np.cross(v_axis, normal)
                u, v = points @ u_axis, points @ v_axis
                sizes = [float(np.ptp(u)), float(np.ptp(v))]
                if min(sizes) < 0.03 or np.prod(sizes) < 0.002 or np.ptp(points @ normal) > 0.002:
                    continue
                center = (
                    u_axis * (u.min() + u.max()) / 2
                    + v_axis * (v.min() + v.max()) / 2
                    + normal * np.mean(points @ normal)
                )
                plane = {
                    "center": center.tolist(),
                    "u_axis": u_axis.tolist(),
                    "v_axis": v_axis.tolist(),
                    "size_m": sizes,
                }
                planes.append(
                    (
                        float(np.prod(sizes)),
                        {
                            **base,
                            "polygons": faces,
                            "slot": slot,
                            "plane": plane,
                            "material": material_summary(mat),
                        },
                    )
                )
        for index, (_, surface) in enumerate(sorted(planes, key=lambda pair: -pair[0])[:6]):
            surfaces.append({**surface, "id": f"{obj.name}::plane{index}"})
    return surfaces


def distribute_fixture_energy(obj, record):
    from math import pi

    fraction = record.get("uplight_fraction", obj.get("appearance_uplight_fraction", 0.0))
    name = "AppearanceBounce_" + hashlib.sha256(obj.name.encode()).hexdigest()[:20]
    reverse = bpy.data.objects.get(name)
    if reverse and (reverse.parent != obj or reverse.get("appearance_uplight_parent") != obj.name):
        raise ValueError(f"Indirect light name conflict: {name}")
    total = record.get("energy", obj.data.energy + (reverse.data.energy if reverse else 0))
    if fraction and reverse is None:
        data = obj.data.copy()
        reverse = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(reverse)
        reverse.parent = obj
        reverse.location = (0, 0, 0.05)
        reverse.rotation_euler = (pi, 0, 0)
        reverse["appearance_uplight_parent"] = obj.name
    if reverse:
        reverse.data.shape = obj.data.shape
        reverse.data.size = obj.data.size
        reverse.data.size_y = obj.data.size_y
        reverse.data.color = obj.data.color
        reverse.data.energy = total * fraction
    obj.data.energy = total * (1 - fraction)
    obj["appearance_uplight_fraction"] = fraction


# Apply bounded light edits. New lights use the appearance prefix and existing lights are addressed
# by their original names.
def apply_lighting(settings):
    scene = bpy.context.scene
    if "view_transform" in settings:
        scene.view_settings.view_transform = settings["view_transform"]
    if "look" in settings:
        scene.view_settings.look = settings["look"]
    scene.view_settings.exposure = settings.get("exposure", scene.view_settings.exposure)
    if "world_strength" in settings or "world_color" in settings:
        world = scene.world or bpy.data.worlds.new("AppearanceWorld")
        scene.world = world
        world.use_nodes = True
        background = world.node_tree.nodes.get("Background")
        if background is None:
            raise UnsupportedAppearanceEdit(
                "The world shader requires a Background node to preserve its existing lighting"
            )
        if "world_strength" in settings:
            for link in list(background.inputs["Strength"].links):
                world.node_tree.links.remove(link)
            background.inputs["Strength"].default_value = settings["world_strength"]
        if "world_color" in settings:
            for link in list(background.inputs["Color"].links):
                world.node_tree.links.remove(link)
            background.inputs["Color"].default_value = (*srgb_to_linear(settings["world_color"]), 1)
    for record in settings.get("lights", []):
        name = record.get("existing_name") or "AppearanceLight_" + record["id"]
        obj = bpy.data.objects.get(name)
        if record.get("existing_name") and obj is None:
            raise ValueError(f"Original light does not exist: {name}")
        if obj is None:
            data = bpy.data.lights.new(name, record["type"])
            obj = bpy.data.objects.new(name, data)
            scene.collection.objects.link(obj)
        if "measured_fixture_id" in record:
            owner = record["measured_fixture_id"]
            if (
                name != "AppearanceLight_Fixture_" + owner
                or obj.get("measured_fixture_id", owner) != owner
            ):
                raise ValueError(
                    "The initial light name differs from the measured fixture identity"
                )
            obj["measured_fixture_id"] = owner
        if obj.type != "LIGHT" or obj.data.type != record["type"]:
            raise ValueError(f"Light type changed for ID: {name}")
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        if "position" in record:
            obj.location = record["position"]
        if "rotation" in record:
            obj.rotation_euler = record["rotation"]
        if obj.get("appearance_uplight_parent"):
            raise UnsupportedAppearanceEdit(
                "Indirect emission edits must use the measured primary fixture"
            )
        if "color" in record:
            obj.data.color = srgb_to_linear(record["color"])
        if obj.data.type == "AREA":
            if "size" in record or "size_y" in record:
                obj.data.shape = "RECTANGLE"
                obj.data.size = record.get("size", obj.data.size)
                obj.data.size_y = record.get("size_y", obj.data.size_y)
        elif obj.data.type in ("POINT", "SPOT") and "size" in record:
            obj.data.shadow_soft_size = record["size"]
        if "uplight_fraction" in record or "appearance_uplight_fraction" in obj:
            if (
                obj.data.type != "AREA"
                or not obj.get("measured_fixture_id")
                or not 0 <= record.get("uplight_fraction", 0) <= 1
            ):
                raise UnsupportedAppearanceEdit(
                    "Bidirectional power allocation requires a localized area light and a valid fraction"
                )
            distribute_fixture_energy(obj, record)
        elif "energy" in record:
            obj.data.energy = record["energy"]
        if obj.data.type == "SUN" and "angle" in record:
            obj.data.angle = record["angle"]
        if obj.data.type == "SPOT":
            if "spot_size" in record:
                obj.data.spot_size = record["spot_size"]
            if "spot_blend" in record:
                obj.data.spot_blend = record["spot_blend"]


# Use one render quality for trials, delivery and readback while retaining the adopted lighting and
# color management.
def select_cycles_device(device):
    """Select the requested Cycles backend for this background Blender process."""
    if device == "CPU":
        bpy.context.scene.cycles.device = "CPU"
        return
    if device != "OPTIX":
        raise ValueError(f"Unsupported appearance render device: {device}")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    if not any(item.type == "OPTIX" for item in prefs.devices):
        raise RuntimeError("OptiX was requested but Blender found no compatible device")
    for item in prefs.devices:
        item.use = item.type == "OPTIX"
    bpy.context.scene.cycles.device = "GPU"


def configure_render(engine="CYCLES", samples=64):
    if engine != "CYCLES":
        raise ValueError("Appearance rendering requires Cycles")
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    if engine == "CYCLES":
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.seed = 0
        scene.cycles.use_animated_seed = False


# Keep a dedicated calibrated preview camera in the blend. Preserve existing cameras and omit the
# preview camera from the GLB.
def appearance_camera(view):
    import math

    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Matrix, Vector

    sc = bpy.context.scene
    w, h = view["image_size"]
    K = np.asarray(view["K"])
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    data = bpy.data.cameras.new(f"appearance_cam_{view['frame_id']}")
    cam = bpy.data.objects.new(data.name, data)
    sc.collection.objects.link(cam)
    data.type = "PERSP"
    set_camera_intrinsics(data, w, h, fx, fy, cx, cy)
    aspect = fx / fy
    sc.render.pixel_aspect_x = max(1, 1 / aspect)
    sc.render.pixel_aspect_y = max(1, aspect)
    c2w = Matrix(view["camera_to_world_cv_source_z_up"])
    cam.matrix_world = c2w @ Matrix.Diagonal((1, -1, -1, 1))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.camera = cam
    bpy.context.view_layer.update()
    errors = []
    for point in [(-0.4, -0.3, 1), (0.5, 0.2, 2), (0.1, -0.5, 3), (0, 0, 1)]:
        p = c2w @ Vector(point)
        actual = world_to_camera_view(sc, cam, p)
        expected = (fx * point[0] / point[2] + cx, fy * point[1] / point[2] + cy)
        errors.append(math.hypot(actual.x * w - expected[0], (1 - actual.y) * h - expected[1]))
    if max(errors) > 0.01:
        raise ValueError(f"Camera projection error: {max(errors)} pixels")
    return cam, max(errors)


def prepare_preview_camera(view, max_size):

    previous = bpy.data.objects.get("__appearance_camera_preview")
    if previous is not None:
        data = previous.data
        bpy.data.objects.remove(previous, do_unlink=True)
        if data.users == 0:
            bpy.data.cameras.remove(data)
    camera, error = appearance_camera(view)
    camera.name = "__appearance_camera_preview"
    camera["appearance_frame_id"] = view["frame_id"]
    bpy.context.scene.render.resolution_percentage = min(
        100, max(1, round(100 * max_size / max(view["image_size"])))
    )
    return error


# Record active render settings, color management and frame identity for independent readback.
def render_settings():
    scene = bpy.context.scene
    result = {
        "engine": scene.render.engine,
        "resolution": [
            scene.render.resolution_x,
            scene.render.resolution_y,
            scene.render.resolution_percentage,
        ],
        "pixel_aspect": [scene.render.pixel_aspect_x, scene.render.pixel_aspect_y],
        "camera": scene.camera.name if scene.camera else None,
        "frame_id": scene.camera.get("appearance_frame_id") if scene.camera else None,
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "exposure": scene.view_settings.exposure,
        "gamma": scene.view_settings.gamma,
        "film_transparent": scene.render.film_transparent,
        "file_format": scene.render.image_settings.file_format,
        "color_mode": scene.render.image_settings.color_mode,
    }
    if scene.render.engine == "CYCLES":
        result.update(
            device=scene.cycles.device,
            samples=scene.cycles.samples,
            denoising=scene.cycles.use_denoising,
            denoiser=scene.cycles.denoiser,
            seed=scene.cycles.seed,
            film_exposure=scene.cycles.film_exposure,
            animated_seed=scene.cycles.use_animated_seed,
            adaptive_sampling=scene.cycles.use_adaptive_sampling,
            adaptive_threshold=scene.cycles.adaptive_threshold,
            adaptive_min_samples=scene.cycles.adaptive_min_samples,
        )
    return result


# Render each original camera with the current world, lights and exposure. Exposure trials reuse the
# linear render and restore the selected preview state.
def render_views(views, out, *, engine="CYCLES", samples=64, max_size=1280, exposure_values=None):

    scene = bpy.context.scene
    configure_render(engine, samples)
    previous_camera = scene.camera
    previous_exposure = scene.view_settings.exposure
    if exposure_values is not None and (
        not exposure_values
        or any(
            not isinstance(value, (int, float)) or not np.isfinite(value) or not -4 <= value <= 4
            for value in exposure_values
        )
    ):
        raise ValueError("Global exposure search requires nonempty finite values between -4 and 4")
    previous_frame = (
        scene.render.resolution_x,
        scene.render.resolution_y,
        scene.render.resolution_percentage,
        scene.render.pixel_aspect_x,
        scene.render.pixel_aspect_y,
        scene.render.filepath,
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = []
    try:
        for view in views:
            camera, error = appearance_camera(view)
            camera.name = "__appearance_camera"
            camera["appearance_frame_id"] = view["frame_id"]
            scene.render.resolution_percentage = min(
                100, max(1, round(100 * max_size / max(view["image_size"])))
            )
            path = out / f"frame_{view['frame_id']}.png"
            scene.render.filepath = str(path)
            try:
                bpy.ops.render.render(write_still=True)
                row = {
                    "frame_id": view["frame_id"],
                    "render": str(path),
                    "projection_error_px": error,
                    "render_settings": render_settings(),
                }
                if exposure_values is not None:
                    row["exposure_candidates"] = []
                    for index, exposure in enumerate(
                        sorted(set([*exposure_values, previous_exposure]))
                    ):
                        scene.view_settings.exposure = exposure
                        exposed = out / f"exposure_{index:03d}" / path.name
                        exposed.parent.mkdir(exist_ok=True)
                        # Use save_render on the same scene-linear radiance to apply Blender color
                        # management.
                        bpy.data.images["Render Result"].save_render(str(exposed), scene=scene)
                        row["exposure_candidates"].append(
                            {
                                "exposure": exposure,
                                "render": str(exposed),
                                "render_settings": render_settings(),
                            }
                        )
                    scene.view_settings.exposure = previous_exposure
                result.append(row)
            finally:
                data = camera.data
                bpy.data.objects.remove(camera, do_unlink=True)
                bpy.data.cameras.remove(data)
                scene.camera = previous_camera
    finally:
        scene.view_settings.exposure = previous_exposure
        scene.camera = previous_camera
        (
            scene.render.resolution_x,
            scene.render.resolution_y,
            scene.render.resolution_percentage,
            scene.render.pixel_aspect_x,
            scene.render.pixel_aspect_y,
            scene.render.filepath,
        ) = previous_frame
    return result


# Inspect actual shader inputs at calibrated cameras with temporary emission overrides. Restore
# links, visibility, camera, color and render settings after inspection.
def render_material_channels(views, out, *, max_size=1280):
    scene = bpy.context.scene
    if not views or len(views) > 2 or len({view["frame_id"] for view in views}) != len(views):
        raise ValueError("Material-channel inspection requires one or two distinct fit cameras")
    properties = [(scene.render, name) for name in ("engine", "film_transparent")]
    properties += [(scene.render.image_settings, name) for name in ("file_format", "color_mode")]
    properties += [
        (scene.cycles, name)
        for name in (
            "device",
            "samples",
            "use_denoising",
            "denoiser",
            "seed",
            "use_animated_seed",
            "film_exposure",
        )
    ]
    properties += [
        (scene.view_settings, name) for name in ("view_transform", "look", "exposure", "gamma")
    ]
    previous = [(target, name, getattr(target, name)) for target, name in properties]
    rows, unsupported = [], {}
    try:
        for channel in ("Base Color", "Roughness", "Metallic"):
            changed = []
            try:
                for material in bpy.data.materials:
                    if not material.use_nodes:
                        unsupported[material.name] = (
                            "Material has no nodes. Input could not be evaluated."
                        )
                        continue
                    nodes, links = material.node_tree.nodes, material.node_tree.links
                    shader = next((node for node in nodes if node.type == "BSDF_PRINCIPLED"), None)
                    outputs = [node for node in nodes if node.type == "OUTPUT_MATERIAL"]
                    if not outputs:
                        unsupported[material.name] = (
                            "Material output is missing. Input could not be evaluated."
                        )
                        continue
                    saved = [
                        (socket, [link.from_socket for link in socket.links])
                        for node in outputs
                        for socket in (node.inputs["Surface"], node.inputs["Volume"])
                    ]
                    temporary, active = [], nodes.active
                    changed.append((material, saved, temporary, active))
                    emission = nodes.new("ShaderNodeEmission")
                    temporary.append(emission)
                    emission.inputs["Strength"].default_value = 1
                    if shader is None:
                        unsupported[material.name] = (
                            "Unsupported shader. Magenta marks the unknown input."
                        )
                        emission.inputs["Color"].default_value = (1, 0, 1, 1)
                    else:
                        socket = shader.inputs[channel]
                        if socket.is_linked:
                            links.new(socket.links[0].from_socket, emission.inputs["Color"])
                        elif channel == "Base Color":
                            emission.inputs["Color"].default_value = socket.default_value
                        else:
                            emission.inputs["Color"].default_value = (
                                *([socket.default_value] * 3),
                                1,
                            )
                    output_socket = emission.outputs["Emission"]
                    if shader and (
                        shader.inputs["Alpha"].is_linked
                        or shader.inputs["Alpha"].default_value != 1
                    ):
                        transparent = nodes.new("ShaderNodeBsdfTransparent")
                        mix = nodes.new("ShaderNodeMixShader")
                        temporary.extend((transparent, mix))
                        alpha = shader.inputs["Alpha"]
                        if alpha.is_linked:
                            links.new(alpha.links[0].from_socket, mix.inputs[0])
                        else:
                            mix.inputs[0].default_value = alpha.default_value
                        links.new(transparent.outputs[0], mix.inputs[1])
                        links.new(output_socket, mix.inputs[2])
                        output_socket = mix.outputs[0]
                    for output in outputs:
                        links.new(output_socket, output.inputs["Surface"])
                        for link in list(output.inputs["Volume"].links):
                            links.remove(link)
                scene.view_settings.view_transform = (
                    "Standard" if channel == "Base Color" else "Raw"
                )
                scene.view_settings.look = "None"
                (
                    scene.view_settings.exposure,
                    scene.view_settings.gamma,
                    scene.cycles.film_exposure,
                ) = 0, 1, 1
                rendered = render_views(
                    views,
                    Path(out) / channel.replace(" ", "_").lower(),
                    samples=4,
                    max_size=max_size,
                )
                rows.extend(
                    {
                        **row,
                        "channel": channel,
                        "display": "Standard/sRGB,0EV"
                        if channel == "Base Color"
                        else "Raw scalar0..1",
                    }
                    for row in rendered
                )
            finally:
                for material, saved, temporary, active in reversed(changed):
                    nodes, links = material.node_tree.nodes, material.node_tree.links
                    for socket, sources in saved:
                        for link in list(socket.links):
                            links.remove(link)
                        for source in sources:
                            links.new(source, socket)
                    for node in reversed(temporary):
                        nodes.remove(node)
                    nodes.active = active
    finally:
        for target, name, value in previous:
            setattr(target, name, value)
    return {
        "views": rows,
        "unsupported_materials": [
            {"material": name, "reason": reason} for name, reason in sorted(unsupported.items())
        ],
        "engine": "CYCLES",
        "device": "CPU",
        "samples": 4,
        "policy": "Actual shader inputs displayed with a fixed channel response; diagnostic only, not a photographic candidate. Final color management is preserved.",
    }


def lighting_summary():
    scene = bpy.context.scene
    result = {
        "view_transform": scene.view_settings.view_transform,
        "exposure": scene.view_settings.exposure,
        "look": scene.view_settings.look,
        "gamma": scene.view_settings.gamma,
        "lights": [],
        "world": None,
    }
    if scene.world and scene.world.use_nodes:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            active_output = next(
                (
                    n
                    for n in scene.world.node_tree.nodes
                    if n.type == "OUTPUT_WORLD" and n.is_active_output
                ),
                None,
            )
            constant = bool(
                active_output
                and active_output.inputs["Surface"].is_linked
                and active_output.inputs["Surface"].links[0].from_node == bg
                and not any(bg.inputs[key].is_linked for key in ("Color", "Strength"))
            )
            result["world"] = {
                "constant_background": constant,
                "strength": bg.inputs["Strength"].default_value,
                "color_linear": list(bg.inputs["Color"].default_value),
            }
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" and not obj.get("appearance_uplight_parent"):
            light = {
                "name": obj.name,
                "type": obj.data.type,
                "energy": obj.data.energy,
                "color_linear": list(obj.data.color),
                "matrix_world": [list(r) for r in obj.matrix_world],
            }
            if obj.get("measured_fixture_id"):
                light["measured_fixture_id"] = obj["measured_fixture_id"]
                if "appearance_uplight_fraction" in obj:
                    light["uplight_fraction"] = obj["appearance_uplight_fraction"]
                    light["downward_energy"] = obj.data.energy
                    light["energy"] += sum(
                        c.data.energy
                        for c in obj.children
                        if c.get("appearance_uplight_parent") == obj.name
                    )
            for key in (
                "size",
                "size_y",
                "shape",
                "shadow_soft_size",
                "angle",
                "spot_size",
                "spot_blend",
            ):
                if hasattr(obj.data, key):
                    light[key] = getattr(obj.data, key)
            result["lights"].append(light)
    result["emissive_owners"] = sorted(
        {
            m["rgbd_emitter_owner"]
            for m in bpy.data.materials
            if m.users and m.get("rgbd_emitter_owner")
        }
    )
    return result


# Reimport GLB and compare surface vertices bidirectionally in world space within 0.02 mm. Count
# loose vertices separately since glTF exports indexed faces.
def verify_glb(path, tolerance_m=2e-5):
    from mathutils.kdtree import KDTree

    def meshes():
        result, loose_vertices = {}, {}
        graph = bpy.context.evaluated_depsgraph_get()
        for obj in bpy.data.objects:
            if obj.type != "MESH" or obj.hide_render or obj.hide_get():
                continue
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            try:
                used = {index for polygon in mesh.polygons for index in polygon.vertices}
                result[obj.name] = [
                    evaluated.matrix_world @ mesh.vertices[index].co for index in sorted(used)
                ]
                if len(used) < len(mesh.vertices):
                    loose_vertices[obj.name] = len(mesh.vertices) - len(used)
            finally:
                evaluated.to_mesh_clear()
        return result, loose_vertices

    expected, source_loose_vertices = meshes()
    before_materials = {
        m.name: material_summary(m)
        for obj in bpy.data.objects
        if obj.type == "MESH"
        for m in obj.data.materials
        if m
    }
    original_lights = {obj.name for obj in bpy.data.objects if obj.type == "LIGHT"}
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.data.objects:
        if obj.type != "LIGHT":
            obj.select_set(True)
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=str(path))
    # Retain the blend lighting during readback to distinguish material errors from GLB area-light
    # limitations.
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT" and obj.name not in original_lights:
            bpy.data.objects.remove(obj, do_unlink=True)
    actual, imported_loose_vertices = meshes()
    if set(actual) != set(expected):
        raise ValueError(
            f"GLB mesh identity changed: missing={set(expected) - set(actual)}, extra={set(actual) - set(expected)}"
        )
    errors = {}
    for name, original in expected.items():

        def error(source, target):
            if not source or not target:
                if source or target:
                    raise ValueError(
                        f"GLB {name} world-space surface geometry appeared or disappeared"
                    )
                return 0.0
            tree = KDTree(len(target))
            for index, point in enumerate(target):
                tree.insert(point, index)
            tree.balance()
            return max((tree.find(point)[2] for point in source), default=0)

        distance = max(error(original, actual[name]), error(actual[name], original))
        errors[name] = distance
        if distance > tolerance_m:
            raise ValueError(f"GLB {name} world-space geometry readback error: {distance}m")
    # Require images used by native, projected or baked materials. Record unsupported custom source
    # graphs separately.
    imported_images = {
        node.image.name
        for obj in bpy.data.objects
        if obj.type == "MESH"
        for mat in obj.data.materials
        if mat and mat.use_nodes
        for node in mat.node_tree.nodes
        if node.type == "TEX_IMAGE" and node.image
    }
    if (
        any(m["images"] for name, m in before_materials.items() if name.startswith("Appearance_"))
        and not imported_images
    ):
        raise ValueError("The exported GLB is missing an appearance texture")
    return {
        "passed": True,
        "mesh_error_m": errors,
        "images": sorted(imported_images),
        "ignored_loose_vertices": {
            "source": source_loose_vertices,
            "imported": imported_loose_vertices,
        },
        "tolerance_m": tolerance_m,
        "note": "Geometry and textures passed readback. The blend retains the world and area lights.",
    }


# Apply only validated requests to the named blend. Check protected geometry before edits and verify
# saved lighting, color and render configuration.
def execute_request(request):
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.open_mainfile(filepath=request["blend"])
    loaded_settings = render_settings()
    select_cycles_device(request.get("render_device", "CPU"))
    before = geometry_signature()
    expected = request.get("geometry")
    if expected is not None and expected != before:
        if request.get("verify_glb") and request.get("geometry_reference_blend"):
            verify_rebuilt_geometry(request, expected, before)
        else:
            raise ValueError("Appearance input geometry, identity or articulation changed")
    if request.get("verify_glb"):
        rendered = (
            render_views(
                request.get("views", []),
                request.get("render_dir", "."),
                engine=request.get("engine", "CYCLES"),
                samples=request.get("samples", 64),
                max_size=request.get("max_size", 1280),
            )
            if request.get("views")
            else []
        )
        return dict(
            geometry=before,
            views=rendered,
            loaded_render_settings=loaded_settings,
            glb_readback=verify_glb(request["verify_glb"]),
        )
    declared_surfaces = request.get("surfaces", [])
    if request.get("surfaces_file"):
        declared_surfaces = json.loads(Path(request["surfaces_file"]).read_text())["surfaces"]
    surfaces = {s["id"]: s for s in declared_surfaces}
    locked_lighting = None
    if request.get("lock_scene_lighting"):
        if (
            request.get("lighting")
            or request.get("exposure_values")
            or request.get("color_response_inputs")
            or any(
                {"emission_strength", "emission_color"}.intersection(op)
                for op in request.get("materials", [])
            )
        ):
            raise UnsupportedAppearanceEdit(
                "Local material proposals must preserve lighting and emission"
            )
        locked_lighting = lighting_summary()
    emissive = request.get("lighting", {}).get("emissive_surfaces", [])
    textures_before = (
        foreground_texture_signature(declared_surfaces)
        if request.get("materials") or emissive
        else None
    )
    if request.get("verify_multiview_maps"):
        verify_surface_maps(request["verify_multiview_maps"], surfaces)
    masked_restorations = []
    for operation in request.get("materials", []):
        restored = apply_material(operation, surfaces)
        if restored is not None:
            masked_restorations.append(restored)
    emission_faces = {}
    if emissive:
        emission_faces = apply_emissive_surfaces(emissive, surfaces)
    if request.get("lighting"):
        apply_lighting(request["lighting"])
    bpy.context.view_layer.update()
    if before != geometry_signature():
        raise ValueError("The appearance edit changed protected geometry")
    if textures_before is not None and textures_before != foreground_texture_signature(
        declared_surfaces
    ):
        raise ValueError("The texture, UVs or base color changed on a protected asset")
    if request.get("multiview_probe"):
        measure_fit_surfaces(request["multiview_probe"], surfaces)
    inspected = inspect_surfaces(request.get("texture_owners")) if request.get("inspect") else []
    if request.get("inspect_multiview"):
        for surface in inspected:
            if not surface.get("plane"):
                continue
            obj = bpy.data.objects[surface["mesh"]]
            slot = surface["slot"]
            mat = obj.data.materials[slot] if slot < len(obj.data.materials) else None
            if mat and mat.use_nodes:
                output = next(
                    (
                        n
                        for n in mat.node_tree.nodes
                        if n.type == "OUTPUT_MATERIAL" and n.is_active_output
                    ),
                    None,
                )
                surface["material"]["direct_principled"] = bool(
                    output
                    and output.inputs["Surface"].is_linked
                    and output.inputs["Surface"].links[0].from_node.type == "BSDF_PRINCIPLED"
                )
    if request.get("group_foreground"):
        inspected = group_foreground_materials(inspected, set(request.get("texture_owners", [])))
    if request.get("save_blend") or request.get("views"):
        configure_render(request.get("engine", "CYCLES"), request.get("samples", 64))
    if request.get("save_blend"):
        preview = request.get("preview_view") or next(iter(request.get("views", [])), None)
        if preview is not None:
            prepare_preview_camera(preview, request.get("max_size", 1280))
    report = {
        "loaded_render_settings": loaded_settings,
        "render_settings": render_settings(),
        "geometry": before,
        "surfaces": (
            inspected
            if request.get("inspect")
            else summarize_surfaces(declared_surfaces)
            if request.get("summarize")
            else []
        ),
        "lighting": lighting_summary(),
    }
    if locked_lighting is not None:
        if report["lighting"] != locked_lighting:
            raise UnsupportedAppearanceEdit(
                "The local material trial changed the lighting configuration"
            )
        report["scene_lighting_unchanged"] = True
    if request.get("material_channel_views"):
        report["material_channels"] = render_material_channels(
            request["material_channel_views"],
            request["material_channel_render_dir"],
            max_size=request.get("max_size", 1280),
        )
        if before != geometry_signature():
            raise ValueError("Read-only material inspection changed protected geometry")
    report["masked_texture_restorations"] = masked_restorations
    if emissive:
        report["initialized_emission_faces"] = emission_faces
    if request.get("inspect_texture_protection"):
        report["texture_protection"] = foreground_texture_signature(declared_surfaces)
    if request.get("save_blend"):
        for image in bpy.data.images:
            if image.source == "FILE" and not image.packed_file:
                image.pack()
        bpy.ops.wm.save_as_mainfile(filepath=request["save_blend"], compress=True)
    if request.get("export_glb"):
        # Export supported lights and materials through native glTF. Keep complete area-light
        # settings in the blend.
        bpy.ops.object.select_all(action="DESELECT")
        for obj in bpy.data.objects:
            if obj.type in {"MESH", "EMPTY", "LIGHT"} and not obj.hide_get():
                obj.select_set(True)
        bpy.ops.export_scene.gltf(
            filepath=request["export_glb"],
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_animations=True,
            export_lights=True,
            export_cameras=False,
        )
        report["glb_limitations"] = [
            "The blend retains the world, exposure, area lights and procedural nodes. Lighting is stored separately from base color."
        ]
    if request.get("color_response_inputs"):
        if request.get("engine", "CYCLES") != "CYCLES":
            raise ValueError("Color response selection requires Cycles")
        report["views"], report["color_response_selection"] = render_color_response(
            request["views"],
            request["render_dir"],
            request["color_response_inputs"],
            render_views,
            samples=request.get("samples", 64),
            max_size=request.get("max_size", 1280),
            exposure_values=request.get("exposure_values"),
            tone_priority=request.get("tone_priority", False),
            search_looks=request.get("search_looks", True),
        )
        report.update(lighting=lighting_summary(), render_settings=render_settings())
    else:
        report["views"] = (
            render_views(
                request.get("views", []),
                request["render_dir"],
                engine=request.get("engine", "CYCLES"),
                samples=request.get("samples", 64),
                max_size=request.get("max_size", 1280),
                exposure_values=request.get("exposure_values"),
            )
            if request.get("views")
            else []
        )
    return report


def replay_room_appearance(directory):
    """Replay adopted edits on the assembled room immediately before native export."""
    directory = Path(directory)
    recipe = json.loads((directory / "recipe.json").read_text())
    select_cycles_device(recipe.get("render_device", "CPU"))
    surfaces = {s["id"]: s for s in recipe["surfaces"]}
    with tempfile.TemporaryDirectory(prefix="games-material-base-") as temporary:
        initial = Path(temporary) / "initial.blend"
        if any(
            op["kind"] == "restore_masked_photo"
            for edit in recipe["edits"]
            for op in edit["materials"]
        ):
            bpy.ops.wm.save_as_mainfile(filepath=str(initial), copy=True, compress=True)
        for edit in recipe["edits"]:
            for operation in edit["materials"]:
                op = dict(operation)
                if "map" in op:
                    op["map"] = str(directory / op["map"])
                if "files" in op:
                    op["files"] = {
                        name: str(directory / path) for name, path in op["files"].items()
                    }
                if op["kind"] == "restore_masked_photo":
                    op["initial_blend"] = str(initial)
                apply_material(op, surfaces)
            for lighting in edit["lighting"]:
                if lighting.get("emissive_surfaces"):
                    apply_emissive_surfaces(lighting["emissive_surfaces"], surfaces)
                apply_lighting(lighting)
    configure_render(samples=recipe["samples"])
    prepare_preview_camera(recipe["preview_view"], recipe["max_size"])
    for image in bpy.data.images:
        if image.source == "FILE" and not image.packed_file:
            image.pack()
    bpy.context.view_layer.update()


def main():
    """Write the worker result before returning the Blender process status."""
    request_path, report_path = sys.argv[sys.argv.index("--") + 1 :][:2]
    try:
        report = execute_request(json.loads(Path(request_path).read_text()))
        save_json(report_path, {"passed": True, **report})
    except BaseException as exc:
        save_json(
            report_path,
            {
                "passed": False,
                "unsupported_edit": isinstance(exc, UnsupportedAppearanceEdit),
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise


if __name__ == "__main__":
    main()

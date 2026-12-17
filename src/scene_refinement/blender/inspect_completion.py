"""Evaluate a completion batch in Blender and verify its frozen baseline and finite supports."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scene_refinement.blender import inspect_object_geometry as mesh_signatures
from scene_refinement.blender.inspect_object_geometry import material_content_signature
from scene_refinement.blender.render_mesh_projection import calibrated_camera
from scene_refinement.blender.render_scene_views import setup_render
from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_json as write


def owner(obj):
    while obj:
        if obj.get("room_id"):
            return obj["room_id"]
        obj = obj.parent
    return None


def mesh_geometry(obj, *, indexed_materials=False):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        vertices = np.array(
            [tuple(evaluated.matrix_world @ v.co) for v in mesh.vertices], dtype=np.float64
        )
        triangles = np.array([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
        if indexed_materials and len(triangles):
            # Blender may enumerate identical loop triangles differently on a procedural rebuild.
            # Keep vertex identity, winding, multiplicity and each triangle's material binding.
            start = triangles.argmin(axis=1)[:, None]
            faces = np.take_along_axis(triangles, (start + np.arange(3)) % 3, axis=1)
            materials = np.fromiter((t.material_index for t in mesh.loop_triangles), dtype=np.int32)
            faces = np.column_stack((faces, materials))
            triangles = faces[np.lexsort(faces.T[::-1])]
        return vertices, triangles
    finally:
        evaluated.to_mesh_clear()


def baseline_snapshot(*, indexed_materials=False):
    """Snapshot evaluated world meshes, per-face materials and complete animation curves."""
    mesh_signatures._MATERIAL_SIGNATURES.clear()
    mesh_signatures._IMAGE_SIGNATURES.clear()
    meshes = {}
    actions = {}
    for obj in bpy.context.scene.objects:
        if obj.animation_data and obj.animation_data.action:
            actions[obj.name] = mesh_signatures.action_curves(obj)
        if obj.type == "MESH":
            vertices, triangles = mesh_geometry(obj, indexed_materials=indexed_materials)
            meshes[obj.name] = (
                vertices,
                triangles,
                [mesh_signatures.material_signature(m) for m in obj.data.materials],
                [p.material_index for p in obj.data.polygons],
            )
    return meshes, actions


def surface_error(actual, expected):
    maximum = 0.0
    for source, destination in ((actual, expected), (expected, actual)):
        tree = KDTree(len(destination))
        for index, point in enumerate(destination):
            tree.insert(point, index)
        tree.balance()
        maximum = max(maximum, max(tree.find(point)[2] for point in source))
    if maximum > 1e-5:
        raise ValueError(f"World geometry readback error: {maximum} m")
    return maximum


def scalar(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    try:
        return [scalar(x) for x in value]
    except TypeError:
        return str(value)


def node_signature(tree):
    if tree is None:
        return None
    nodes = list(tree.nodes)
    return {
        "nodes": [
            {
                "type": n.bl_idname,
                "inputs": [
                    scalar(s.default_value) for s in n.inputs if hasattr(s, "default_value")
                ],
                "image": getattr(getattr(n, "image", None), "filepath", None),
            }
            for n in nodes
        ],
        "links": sorted(
            (
                nodes.index(link.from_node),
                link.from_socket.identifier,
                nodes.index(link.to_node),
                link.to_socket.identifier,
            )
            for link in tree.links
        ),
    }


def scene_metadata():
    result = {}
    for o in bpy.context.scene.objects:
        row = {
            "type": o.type,
            "parent": o.parent.name if o.parent else None,
            "matrix": np.asarray(o.matrix_world).round(6).tolist(),
            "hide_render": o.hide_render,
            "hide_viewport": o.hide_viewport,
            "properties": {k: scalar(o[k]) for k in o.keys() if k != "_RNA_UI"},
        }
        if o.type == "LIGHT":
            row["light"] = {
                "type": o.data.type,
                "color": list(o.data.color),
                "energy": o.data.energy,
                "nodes": node_signature(o.data.node_tree),
            }
        if o.type == "CAMERA":
            row["camera"] = {
                k: scalar(getattr(o.data, k))
                for k in (
                    "type",
                    "lens",
                    "shift_x",
                    "shift_y",
                    "sensor_width",
                    "sensor_height",
                    "sensor_fit",
                    "clip_start",
                    "clip_end",
                )
            }
        result[o.name] = row
    world = bpy.context.scene.world
    result["__world__"] = (
        None
        if world is None
        else {"color": list(world.color), "nodes": node_signature(world.node_tree)}
    )
    return result


def restore_baseline_world(blend, world_name):
    if world_name is None:
        bpy.context.scene.world = None
        return
    with bpy.data.libraries.load(str(blend), link=False) as (available, requested):
        if world_name not in available.worlds:
            raise ValueError("Baseline world unavailable")
        requested.worlds = [world_name]
    bpy.context.scene.world = requested.worlds[0]


def compare_existing(before, after, old_actions, actions, old_meta, new_meta):
    for name, (v, t, materials, slots) in before.items():
        if name not in after:
            raise ValueError(f"Existing mesh disappeared: {name}")
        av, at, am, other_slots = after[name]
        if (
            slots != other_slots
            or v.shape != av.shape
            or not np.array_equal(t, at)
            or not np.allclose(v, av, atol=1e-5, rtol=0)
        ):
            raise ValueError(f"Existing world geometry changed: {name}")
        if [material_content_signature(m) for m in materials] != [
            material_content_signature(m) for m in am
        ]:
            raise ValueError(f"Existing material changed: {name}")
    for name, previous in old_meta.items():
        current = new_meta.get(name)
        if isinstance(previous, dict) and "matrix" in previous and isinstance(current, dict):
            if not np.allclose(previous["matrix"], current["matrix"], atol=1e-5, rtol=0):
                raise ValueError(f"Existing world transform changed: {name}")
            current = dict(current, matrix=previous["matrix"])
        if current != previous:
            raise ValueError(f"Existing node or environment changed: {name}")
    for name, previous in old_actions.items():
        if name not in actions or previous != actions[name]:
            raise ValueError(f"Existing animation changed: {name}")
    if any(name in old_meta and name not in old_actions for name in actions):
        raise ValueError("Previously static object acquired animation")


def meshes():
    result = {}
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        v, t = mesh_geometry(obj)
        if not len(v) or not len(t) or not np.isfinite(v).all():
            raise ValueError(f"Empty or nonfinite mesh: {obj.name}")
        identity = owner(obj) or obj.name
        result[obj.name] = {
            "owner": identity,
            "v": v,
            "t": t,
            "bvh": BVHTree.FromPolygons([Vector(p) for p in v], t.tolist(), all_triangles=True),
            "lo": v.min(axis=0),
            "hi": v.max(axis=0),
        }
    return result


def components(mesh):
    parent = np.arange(len(mesh["v"]))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for triangle in mesh["t"]:
        first = find(int(triangle[0]))
        for index in triangle[1:]:
            parent[find(int(index))] = first
    groups = {}
    for triangle in mesh["t"]:
        groups.setdefault(find(int(triangle[0])), []).append(triangle)
    result = []
    for faces in groups.values():
        faces = np.asarray(faces)
        used, inverse = np.unique(faces, return_inverse=True)
        vertices = mesh["v"][used]
        triangles = inverse.reshape(-1, 3)
        result.append(
            dict(
                mesh,
                v=vertices,
                t=triangles,
                lo=vertices.min(axis=0),
                hi=vertices.max(axis=0),
                bvh=BVHTree.FromPolygons(
                    [Vector(p) for p in vertices], triangles.tolist(), all_triangles=True
                ),
            )
        )
    return result


def nearby(a, b, epsilon):
    return bool(np.all(a["lo"] <= b["hi"] + epsilon) and np.all(b["lo"] <= a["hi"] + epsilon))


def points(mesh):
    return np.concatenate((mesh["v"], mesh["v"][mesh["t"]].mean(axis=1)))


def contact(a, b, tolerance):
    if not nearby(a, b, tolerance):
        return False
    for source, target in ((a, b), (b, a)):
        for point in points(source):
            nearest = target["bvh"].find_nearest(Vector(point), tolerance)
            if nearest[0] is not None and nearest[3] <= tolerance:
                return True
    return False


def closed(mesh):
    edges = np.sort(mesh["t"][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    return bool(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2))


def inside(point, mesh, tolerance):
    p = Vector(point)
    hit = mesh["bvh"].find_nearest(p)
    if hit[0] is None or hit[3] <= tolerance:
        return False
    direction = Vector((1.0, 0.3713907, 0.193127)).normalized()
    count = 0
    for _ in range(10000):
        location, _, _, _ = mesh["bvh"].ray_cast(p, direction)
        if location is None:
            return count % 2 == 1
        count += 1
        p = location + direction * 1e-6
    raise ValueError("Mesh intersection ray did not converge")


def check_geometry(candidates, original_names):
    all_meshes = meshes()
    handles = {o.get("room_id"): o for o in bpy.context.scene.objects if o.get("room_id")}
    if len(handles) != sum(bool(o.get("room_id")) for o in bpy.context.scene.objects):
        raise ValueError("Duplicate room identity")
    added_ids = {c["id"] for c in candidates}
    for name, m in all_meshes.items():
        if name not in original_names and m["owner"] not in added_ids:
            raise ValueError(f"Mesh outside declared completion assets: {name}")
    tolerance, issues, checks = 0.003, [], []
    # A repeated crop of a whole pile cannot establish the identities of its layers.
    boxes_by_instance = {}
    for candidate in candidates:
        evidence = tuple(
            sorted((e["frame_id"], tuple(e["box"])) for e in candidate.get("evidence", []))
        )
        if evidence:
            key = (candidate["category"].strip().casefold(), evidence)
            boxes_by_instance.setdefault(key, []).append(candidate["id"])
    for ids in boxes_by_instance.values():
        if len(ids) > 1:
            issues.append(
                {
                    "kind": "indistinguishable_instance_evidence",
                    "ids": ids,
                    "detail": "All supplied observations use identical bounds for these same-category instances. Locate each from real visible boundaries in at least one frame. If identity or count is unresolved, record the group as uncertain without generating guessed layers.",
                }
            )
    for candidate in candidates:
        identity, support = candidate["id"], candidate["support_id"]
        handle = handles.get(identity)
        if handle is None:
            raise ValueError(f"Missing asset root: {identity}")
        if (
            handle.get("category") != candidate["category"]
            or handle.get(candidate["relation"]) != support
        ):
            raise ValueError(f"Asset identity or support differs from declaration: {identity}")
        if handle.get("support_part") != candidate.get("support_part"):
            raise ValueError(f"Support part differs from declaration: {identity}")
        owned = {n: m for n, m in all_meshes.items() if m["owner"] == identity}
        if not owned:
            raise ValueError(f"Asset has no mesh: {identity}")
        support_handle = handles.get(support) or bpy.data.objects.get(support)
        if support_handle is None:
            raise ValueError(f"Unknown support: {support}")
        articulated = [
            o
            for o in [support_handle, *support_handle.children_recursive]
            if o.get("articulation_type") and owner(o) == support
        ]
        part = candidate.get("support_part")
        if articulated and not part:
            issues.append({"id": identity, "kind": "ambiguous_articulated_support"})
        if part:
            node = bpy.data.objects.get(part)
            if node is None or (
                node != support_handle
                and (node not in support_handle.children_recursive or owner(node) != support)
            ):
                raise ValueError(f"Support part belongs to another object: {identity}")
            members = {o.name for o in [node, *node.children_recursive]}
        else:
            members = {o.name for o in [support_handle, *support_handle.children_recursive]}
        if handle.parent != (node if part else support_handle):
            raise ValueError(f"Parent binding differs from declared support: {identity}")
        supports = {
            n: m
            for n, m in all_meshes.items()
            if n in members and m["owner"] != identity and (m["owner"] == support or n == support)
        }
        owned = {
            f"{name}#component_{index}": part
            for name, mesh in owned.items()
            for index, part in enumerate(components(mesh))
        }
        reached = {
            n for n, m in owned.items() if any(contact(m, s, tolerance) for s in supports.values())
        }
        progress = True
        while progress:
            progress = False
            for n, m in owned.items():
                if n not in reached and any(contact(m, owned[r], tolerance) for r in reached):
                    reached.add(n)
                    progress = True
        if len(reached) != len(owned):
            issues.append(
                {"id": identity, "kind": "unsupported_parts", "parts": sorted(set(owned) - reached)}
            )
        checks.append({"id": identity, "support": support, "contact_parts": sorted(reached)})
    tested = set()
    for name, a in all_meshes.items():
        if a["owner"] not in added_ids:
            continue
        for other, b in all_meshes.items():
            if name == other or a["owner"] == b["owner"] or not nearby(a, b, 0):
                continue
            pair = tuple(sorted((name, other)))
            if pair in tested:
                continue
            tested.add(pair)
            penetration = False
            for source, target in ((a, b), (b, a)):
                if closed(target):
                    sample = points(source)
                    sample = sample[:: max(1, len(sample) // 2048)]
                    if any(inside(p, target, tolerance) for p in sample):
                        penetration = True
                        break
            participants = sorted({a["owner"], b["owner"]} & added_ids)
            if penetration:
                issues.append(
                    {"kind": "sampled_penetration", "parts": list(pair), "ids": participants}
                )
            elif (not closed(a) or not closed(b)) and a["bvh"].overlap(b["bvh"]):
                supported_pair = any(
                    {c["id"], c["support_id"]} == {a["owner"], b["owner"]} for c in candidates
                )
                crossing = False
                for source, target in ((a, b), (b, a)):
                    if not closed(target):
                        signs = []
                        for point in points(source):
                            nearest, normal, _, distance = target["bvh"].find_nearest(Vector(point))
                            if nearest is not None:
                                signs.append(float((Vector(point) - nearest).dot(normal)))
                        crossing |= bool(
                            signs and min(signs) < -tolerance and max(signs) > tolerance
                        )
                if crossing or not supported_pair:
                    issues.append(
                        {
                            "kind": "open_mesh_intersection_needs_review",
                            "parts": list(pair),
                            "ids": participants,
                        }
                    )
    return {
        "pass": not issues,
        "issues": issues,
        "contacts": checks,
        "contact_tolerance_m": tolerance,
        "limitations": "Vertex/face-centre contact and sampled closed-mesh penetration; not exhaustive collision or stability proof.",
        "protected_scene_unchanged": True,
    }


def inventory():
    rows = []
    ids = set()
    for obj in bpy.context.scene.objects:
        identity = obj.get("room_id")
        if (
            not identity
            and obj.type == "MESH"
            and obj.name.startswith(("Floor", "Wall", "Ceiling"))
        ):
            identity = obj.name
        if not identity:
            continue
        if identity in ids:
            raise ValueError("Duplicate room identity in inventory")
        ids.add(identity)
        owned = [
            o
            for o in bpy.context.scene.objects
            if o.type == "MESH" and ((owner(o) or o.name) == identity)
        ]
        if not owned:
            continue
        vertices = np.concatenate([mesh_geometry(o)[0] for o in owned])
        articulated = [
            o.name
            for o in (obj, *obj.children_recursive)
            if o.get("articulation_type") and owner(o) == identity
        ]
        rows.append(
            {
                "id": identity,
                "category": obj.get("category", obj.type),
                "handle": obj.name,
                **(
                    {
                        "articulated_parts": articulated,
                        "support_parts": sorted({obj.name, *articulated, *(o.name for o in owned)}),
                    }
                    if articulated
                    else {}
                ),
                "bbox_min": vertices.min(axis=0).tolist(),
                "bbox_max": vertices.max(axis=0).tolist(),
                "rests_on": obj.get("rests_on"),
                "attached_to": obj.get("attached_to"),
                "support_part": obj.get("support_part"),
            }
        )
    return {"objects": rows}


def render_views(job, version, frames):
    setup_render(
        engine="CYCLES", light=True, ambient=0.35, sun_energy=1.0, view_transform="AgX", samples=16
    )
    lamp = bpy.data.lights.new("CompletionInspectionFill", "AREA")
    lamp.energy = 150
    lamp.shape = "DISK"
    lamp.size = 3
    fill = bpy.data.objects.new("CompletionInspectionFill", lamp)
    bpy.context.scene.collection.objects.link(fill)
    views = {v["frame_id"]: v for v in read(job / "views.json")}
    root = job / "views" / version
    root.mkdir(parents=True, exist_ok=True)
    result = []
    for frame in frames:
        view = views[frame]
        out = root / f"frame_{frame:05d}"
        out.mkdir(exist_ok=True)
        render = out / "render.png"
        if not render.is_file():
            cam = calibrated_camera(view)
            scene = bpy.context.scene
            scene.camera = cam
            fill.matrix_world = cam.matrix_world.copy()
            scene.render.engine = "CYCLES"
            scene.cycles.device = "CPU"
            scene.cycles.samples = 16
            scene.cycles.use_denoising = True
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            scene.render.resolution_percentage = 100
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = "RGB"
            scene.render.film_transparent = False
            temporary = out / "render.pending.png"
            scene.render.filepath = str(temporary)
            bpy.ops.render.render(write_still=True)
            temporary.replace(render)
        result.append({"frame_id": frame, "render": str(render), "original": view["image"]})
    return {
        "version": version,
        "frames": frames,
        "views": result,
        "lighting": "temporary inspection lighting; never saved to the published scene",
    }


def triangle_surface_error(expected_parts, actual_parts):
    expected = np.concatenate([vertices[faces] for vertices, faces in expected_parts])
    actual = np.concatenate([vertices[faces] for vertices, faces in actual_parts])
    if (
        not len(expected)
        or not len(actual)
        or not np.isfinite(expected).all()
        or not np.isfinite(actual).all()
    ):
        raise ValueError("Empty or nonfinite triangle surface")
    permutations = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    maximum = 0.0
    for source, destination in ((expected, actual), (actual, expected)):
        centers = source.mean(axis=1)
        tree = KDTree(len(destination))
        for index, center in enumerate(destination.mean(axis=1)):
            tree.insert(center, index)
        tree.balance()
        nearest = np.fromiter(
            (tree.find(center)[1] for center in centers), dtype=np.int64, count=len(source)
        )
        errors = np.full(len(source), np.inf)
        for order in permutations:
            distances = np.linalg.norm(source - destination[nearest][:, order, :], axis=2).max(
                axis=1
            )
            np.minimum(errors, distances, out=errors)
        for index in np.flatnonzero(errors > 1e-5):
            candidates = [item[1] for item in tree.find_range(centers[index], 2e-5)]
            if candidates:
                faces = destination[candidates]
                errors[index] = min(
                    float(
                        np.linalg.norm(source[index] - faces[:, order, :], axis=2).max(axis=1).min()
                    )
                    for order in permutations
                )
            if errors[index] > 1e-5:
                raise ValueError(f"Unmatched triangle; corner error {errors[index]} m")
        maximum = max(maximum, float(errors.max()))
    return maximum


def readback(build):
    bpy.ops.wm.open_mainfile(filepath=str(build / "Room.blend"))
    bpy.context.scene.frame_set(0)
    saved_lights = [o.name for o in bpy.context.scene.objects if o.type == "LIGHT"]
    if "CompletionInspectionFill" in saved_lights:
        raise ValueError("Inspection light persisted into candidate")
    layout = read(build / "room_layout.json")["objects"]
    identities = {row.get("handle", row["id"]) for row in layout}

    def collect():
        groups = {}
        for o in bpy.context.scene.objects:
            if o.type != "MESH":
                continue
            parent = o
            while parent and parent.name not in identities:
                parent = parent.parent
            if parent is None:
                raise ValueError(f"Exported mesh lacks an identity: {o.name}")
            v, t = mesh_geometry(o)
            groups.setdefault(parent.name, []).append((v, t))
        return groups

    anonymous = {o.name for o in bpy.context.scene.objects if o.type == "MESH" and not owner(o)}
    identities.update(anonymous)
    expected = collect()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(build / "baked.glb"))
    bpy.context.scene.frame_set(0)
    actual = collect()
    if actual.keys() != expected.keys():
        raise ValueError("Final GLB inventory changed")
    errors, triangle_errors = {}, {}
    for name, parts in expected.items():
        try:
            triangle_errors[name] = triangle_surface_error(parts, actual[name])
        except ValueError as exc:
            raise ValueError(f"Final GLB triangles differ: {name}: {exc}") from exc
        errors[name] = surface_error(
            np.concatenate([v for v, _ in parts]), np.concatenate([v for v, _ in actual[name]])
        )
    write(
        build / "readback.json",
        {
            "pass": True,
            "world_geometry_error_m": errors,
            "world_triangle_error_m": triangle_errors,
            "saved_light_nodes": saved_lights,
        },
    )


def main():
    request_path = Path(sys.argv[sys.argv.index("--") + 1])
    request = read(request_path)
    job = Path(request["job"])
    spec = read(job / "job.json")
    action = request["action"]
    if action in {"inspect", "package"}:
        # Enforce the independently editable asset contract before an expensive rebuild.
        unconfirmed = [
            c["id"]
            for c in request["candidates"]
            if type(c.get("instance_count")) is not int or c["instance_count"] != 1
        ]
        if unconfirmed:
            raise ValueError(
                "Recheck physical instance boundaries before building. Separate distinguishable "
                "loose items (including rows and stacks) into one ID, evidence box and root per "
                "real item. A single package or connected mechanism may contain several parts. "
                "Set instance_count=1 on each checked add row; mark unresolvable contents uncertain. "
                "Unconfirmed: " + ", ".join(unconfirmed)
            )
    preview = Path(spec["preview"])
    if action == "shell_height":
        import ast

        recipe = ast.parse((Path(spec["room"]) / "Room.py").read_text())
        (shell,) = [
            ast.literal_eval(node.value)
            for node in recipe.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "SHELL" for t in node.targets)
        ]
        bpy.ops.wm.open_mainfile(filepath=str(preview / "room.blend"))
        areas = {}
        for name, key in (("Floor0", "floor_z"), ("Ceiling0", "ceiling_z")):
            obj = bpy.data.objects[name]
            vertices, faces = mesh_geometry(obj)
            triangles = vertices[faces]
            on_plane = np.max(np.abs(triangles[:, :, 2] - shell[key]), axis=1) < 1e-4
            areas[name] = float(
                np.linalg.norm(
                    np.cross(
                        triangles[on_plane, 1] - triangles[on_plane, 0],
                        triangles[on_plane, 2] - triangles[on_plane, 0],
                    ),
                    axis=1,
                ).sum()
                / 2
            )
        if not (
            areas["Floor0"] > 0
            and areas["Ceiling0"] >= 0.5 * areas["Floor0"]
            and shell["ceiling_z"] > shell["floor_z"]
        ):
            raise ValueError("Room shell reference planes lack mesh support")
        write(job / "shell_height.json", {"ceiling_z": shell["ceiling_z"], "area_m2": areas})
        return
    if action == "package":
        from scene_refinement.blender.inspect_object_geometry import _bake_in_blender
        from scene_refinement.room.rebuild_room import (
            read_exported_bindings,
            verify_binding_records,
        )

        build = job / "build"
        room_bindings = read_exported_bindings(build / "Room.glb")
        bpy.ops.wm.open_mainfile(filepath=str(build / "Room.blend"))
        bpy.context.scene.frame_set(0)
        assets = build / "assets"
        assets.mkdir(exist_ok=True)
        # Detach only the single asset in memory. Reopen the verified room before baking.
        for entry in request["candidates"]:
            identity = entry["id"]
            handle = next(o for o in bpy.context.scene.objects if o.get("room_id") == identity)
            members = [o for o in (handle, *handle.children_recursive) if owner(o) == identity]
            parent, world, inverse = (
                handle.parent,
                handle.matrix_world.copy(),
                handle.matrix_parent_inverse.copy(),
            )
            handle.parent = None
            from mathutils import Matrix

            handle.matrix_world = Matrix.Identity(4)
            bpy.context.view_layer.update()
            bpy.ops.object.select_all(action="DESELECT")
            for o in members:
                o.select_set(True)
            expected = [mesh_geometry(o) for o in members if o.type == "MESH"]
            path = assets / (identity + ".glb")
            bpy.ops.export_scene.gltf(
                filepath=str(path),
                use_selection=True,
                # Match the evaluated mesh used by the independent readback, including bevels.
                export_apply=True,
                export_extras=True,
                export_animations=True,
                export_cameras=False,
                export_lights=False,
            )
            # Exporting a single independent asset may detach only its root. Material slots,
            # internal parent links and animation curves must still match the room export.
            names = {obj.name for obj in members}
            bindings = {
                n: (None if n == handle.name else parent_name, props)
                for n, (parent_name, props) in room_bindings["object_bindings"].items()
                if n in names
            }
            verify_binding_records(
                {
                    "object_bindings": bindings,
                    "asset_materials": {
                        n: slots
                        for n, slots in room_bindings["asset_materials"].items()
                        if n in names
                    },
                    "animation_tracks": {
                        k: v for k, v in room_bindings["animation_tracks"].items() if k[1] in names
                    },
                },
                read_exported_bindings(path),
            )
            handle.parent = parent
            handle.matrix_parent_inverse = inverse
            handle.matrix_world = world
            objects = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(path))
            imported = set(bpy.data.objects) - objects
            actual = [mesh_geometry(o) for o in imported if o.type == "MESH"]
            triangle_surface_error(expected, actual)
            for obj in imported:
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.context.view_layer.update()
        bpy.ops.wm.open_mainfile(filepath=str(build / "Room.blend"))
        _bake_in_blender(str(build / "baked.glb"), 1024)
        return
    if action == "readback":
        readback(job / "build")
        return
    if action in ("baseline", "view"):
        version = "before" if action == "baseline" else request["version"]
        blend = preview / "room.blend" if version == "before" else job / "build/Room.blend"
        bpy.ops.wm.open_mainfile(filepath=str(blend))
        bpy.context.scene.frame_set(0)
        if action == "baseline":
            write(job / "scene_inventory.json", inventory())
        result = render_views(job, version, request["frames"])
        write(
            job / "views" / version / "report.json"
            if action == "baseline"
            else request_path.with_name(request_path.name.replace(".request.json", ".result.json")),
            result,
        )
        return
    if action != "inspect":
        raise ValueError("Unknown completion inspection operation")
    bpy.ops.wm.open_mainfile(filepath=str(preview / "room.blend"))
    bpy.context.scene.frame_set(0)
    before, old_actions = baseline_snapshot()
    old_meta = scene_metadata()
    world_name = bpy.context.scene.world.name if bpy.context.scene.world else None
    bpy.ops.wm.read_factory_settings(use_empty=False)
    restore_baseline_world(preview / "room.blend", world_name)
    bpy.context.preferences.view.language = "en_US"
    bpy.context.preferences.view.use_translate_new_dataname = False
    bpy.context.preferences.filepaths.save_version = 0
    output = job / "build"
    sys.argv = ["Room.py", "--", spec["capture"], spec["room"], str(output / "Room.glb")]
    scope = runpy.run_path(str(job / "candidate/Room.py"), run_name="room_py_exec")
    scene = scope.get("ROOM")
    if scene is None:
        raise ValueError("Candidate recipe did not return ROOM")
    bpy.context.scene.frame_set(0)
    scene.bind_supports()
    scene.index()
    after, actions = baseline_snapshot()
    compare_existing(before, after, old_actions, actions, old_meta, scene_metadata())
    validation = check_geometry(request["candidates"], set(before))
    ids = {c["id"] for c in request["candidates"]}
    for obj in bpy.context.scene.objects:
        if obj.name not in old_meta and (
            obj.type not in ("MESH", "EMPTY") or owner(obj) not in ids
        ):
            raise ValueError(f"Unexpected new scene node: {obj.name}")
    scene.export_layout(str(output / "room_layout.json"))
    scene.export_glb()
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "Room.blend"))
    destination = job / "views" / request["name"]
    write(destination / "validation.json", validation)
    report = render_views(job, request["name"], request["frames"])
    write(destination / "report.json", report)


if __name__ == "__main__":
    main()

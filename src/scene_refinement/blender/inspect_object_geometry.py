"""Extract evaluated asset geometry in world metres from a saved or rebuilt room."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

import bpy
import numpy as np

_MATERIAL_SIGNATURES = {}
_IMAGE_SIGNATURES = {}


def material_signature(material):
    if material is None:
        return None
    if material.name in _MATERIAL_SIGNATURES:
        return _MATERIAL_SIGNATURES[material.name]

    def value(item):
        if isinstance(item, (bool, int, float, str)) or item is None:
            return item
        try:
            return list(item)
        except TypeError:
            return str(item)

    result = {
        "name": material.name,
        "diffuse": list(material.diffuse_color),
        "metallic": material.metallic,
        "roughness": material.roughness,
    }
    if material.node_tree:
        result["nodes"] = []
        for node in material.node_tree.nodes:
            record = {
                "name": node.name,
                "type": node.bl_idname,
                "inputs": [
                    (socket.name, value(socket.default_value))
                    for socket in node.inputs
                    if hasattr(socket, "default_value")
                ],
            }
            if node.type == "TEX_IMAGE" and node.image:
                image = node.image
                if image.name not in _IMAGE_SIGNATURES:
                    pixels = np.empty(len(image.pixels), dtype=np.float32)
                    image.pixels.foreach_get(pixels)
                    _IMAGE_SIGNATURES[image.name] = hashlib.sha256(pixels.tobytes()).hexdigest()
                record["image"] = _IMAGE_SIGNATURES[image.name]
            for prop in ("operation", "blend_type", "distribution", "interpolation", "extension"):
                if hasattr(node, prop):
                    record[prop] = getattr(node, prop)
            result["nodes"].append(record)
        result["links"] = sorted(
            (
                link.from_node.name,
                link.from_socket.identifier,
                link.to_node.name,
                link.to_socket.identifier,
            )
            for link in material.node_tree.links
        )
    _MATERIAL_SIGNATURES[material.name] = result
    return result


def material_content_signature(signature):
    if signature is None:
        return None
    names = {node["name"]: index for index, node in enumerate(signature.get("nodes", []))}
    result = dict(signature)
    if "nodes" in signature:
        result["nodes"] = [
            {key: value for key, value in node.items() if key != "name"}
            for node in signature["nodes"]
        ]
        result["links"] = sorted(
            (names[source], output, names[target], input_socket)
            for source, output, target, input_socket in signature["links"]
        )
    return result


def action_curves(obj):
    """Fingerprint keyframes as well as handles so intermediate articulated poses stay protected."""
    animation = obj.animation_data
    if not animation or not animation.action:
        return []
    action = animation.action
    curves = list(getattr(action, "fcurves", []))
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                curves.extend(bag.fcurves)
    return [
        (
            c.data_path,
            c.array_index,
            [
                (list(k.co), list(k.handle_left), list(k.handle_right), k.interpolation)
                for k in c.keyframe_points
            ],
        )
        for c in curves
    ]


def snapshot_protected_scene(target):
    """Bind protected meshes, materials and non-target animation to the evaluated scene."""
    fingerprint = {}
    actions = {}
    for obj in bpy.context.scene.objects:
        owner = obj
        while owner and not owner.get("room_id"):
            owner = owner.parent
        is_target = owner and owner.get("room_id") == target
        if not is_target and obj.animation_data:
            actions[obj.name] = action_curves(obj)
        if obj.type != "MESH":
            continue
        materials = [material_content_signature(material_signature(m)) for m in obj.data.materials]
        signature = hashlib.sha256(json.dumps(materials, sort_keys=True).encode())
        if is_target:
            # Individual procedural parts can change. Their material definitions cannot.
            for m in materials:
                if m:
                    fingerprint["material:" + m["name"]] = hashlib.sha256(
                        json.dumps(m, sort_keys=True).encode()
                    ).hexdigest()
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
        signature.update(triangles[np.lexsort(triangles.T[::-1])].tobytes())
        if owner is None:
            vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
            mesh.vertices.foreach_get("co", vertices.ravel())
            world = np.asarray(obj.matrix_world)
            signature.update(np.round(vertices @ world[:3, :3].T + world[:3, 3], 6).tobytes())
        fingerprint[obj.name] = signature.hexdigest()
    return {"mesh_materials_and_topology": fingerprint, "protected_actions": actions}


def read_room(request):
    """Use the original room entry point, omitting file exports during object inspection."""
    if "glb" in request:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=request["glb"])
        return
    if "blend" in request:
        bpy.ops.wm.open_mainfile(filepath=request["blend"])
        return
    room = Path(request["room"])
    sys.argv = ["Room.py", "--", request["observations"], request["assets"]]
    scope = runpy.run_path(str(room / "Room.py"), run_name="object_inspection")
    cls = scope["RoomScene"]
    # Preserve custom edits in main() as well as build(). Only suppress terminal serialization.
    for name in ("export_glb", "export_blend", "export_layout", "copy_self"):
        setattr(cls, name, lambda self, *args, **kwargs: None)
    scene = scope["main"]()
    scene.bind_supports()
    return scene


def oriented_mesh_key(obj):
    """Ignore face enumeration only. Keep vertex numbering, winding, multiplicity and material indices."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    points = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", points.ravel())
    indices = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get("vertices", indices.ravel())
    slots = np.empty(len(indices), np.int32)
    mesh.loop_triangles.foreach_get("material_index", slots)
    triangles = np.column_stack((indices, slots))
    digest = hashlib.sha256(points.tobytes())
    digest.update(triangles[np.lexsort(triangles.T[::-1])].tobytes())
    return digest.hexdigest()


def export_geometry(request):
    """Partition by closest room owner so a supported object's meshes never enter its parent."""
    assembled = read_room(request)
    scene = bpy.context.scene
    scene.frame_set(0)
    bpy.context.view_layer.update()
    meshes = {}
    parts = {}
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        owner = obj
        while owner and not owner.get("room_id") and owner.name not in request["ids"]:
            owner = owner.parent
        oid = str(owner.get("room_id") or owner.name) if owner else None
        if oid not in request["ids"]:
            continue
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            vertices = np.empty((len(mesh.vertices), 3), np.float32)
            faces = np.empty((len(mesh.loop_triangles), 3), np.int32)
            mesh.vertices.foreach_get("co", vertices.ravel())
            mesh.loop_triangles.foreach_get("vertices", faces.ravel())
            matrix = np.array(evaluated.matrix_world)
            world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
            meshes.setdefault(oid, []).append((world, faces))
            parts.setdefault(oid, []).append(obj.name)
        finally:
            evaluated.to_mesh_clear()
    output = Path(request["directory"])
    if assembled is not None:
        rid = request["ids"][0]
        shell = type(assembled).build.__globals__["SHELL"]
        grounded = (
            shell.get("ground_furniture", True)
            and assembled.objects[rid]["category"] in assembled.GROUND_CATS
        )
        (output / "grounding.json").write_text(
            json.dumps(assembled.objects["Floor0"]["top_z"] if grounded else None)
        )
    if request.get("inventory"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from scene_initialization.export_editable_room import _owned_meshes, _record_meshes

        inventory = {}
        target = request["ids"][0]
        target_root = next(obj for obj in scene.objects if obj.get("room_id") == target)
        (output / "protected_scene.json").write_text(json.dumps(snapshot_protected_scene(target)))
        joints = []
        for obj in scene.objects:
            owner = obj
            while owner and not owner.get("room_id"):
                owner = owner.parent
            if owner == target_root and obj.get("articulation_type"):
                joints.append(
                    [
                        obj.name,
                        obj.get("articulation_type"),
                        list(obj.get("articulation_axis", [])),
                        bool(obj.animation_data),
                    ]
                )
        mats = sorted(
            set(
                slot.material.name if slot.material else ""
                for obj in _owned_meshes(target_root)
                for slot in obj.material_slots
            )
        )
        (output / "joints.json").write_text(
            json.dumps({"joints": sorted(joints), "materials": mats})
        )
        for frame in (0, scene.frame_end):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            for obj in scene.objects:
                oid = obj.get("room_id")
                if obj.type != "EMPTY" or not oid:
                    continue
                owned = _owned_meshes(obj)
                row = inventory.setdefault(
                    oid,
                    {
                        "frames": {},
                        "material_slots": sorted(
                            slot.material.name if slot.material else ""
                            for mesh in owned
                            for slot in mesh.material_slots
                        ),
                    },
                )
                records = _record_meshes(owned)
                if oid == request.get("rebuilt_target"):
                    for record, mesh in zip(records, owned, strict=True):
                        record["key"] = oriented_mesh_key(mesh)
                row["frames"][str(frame)] = records
        (output / "inventory.json").write_text(json.dumps(inventory))
        scene.frame_set(0)
    for oid in request["ids"]:
        if oid not in meshes:
            raise ValueError(f"No evaluated geometry for room ID {oid}")
        vertices, faces, offset = [], [], 0
        for xyz, triangles in meshes[oid]:
            vertices.append(xyz)
            faces.append(triangles + offset)
            offset += len(xyz)
        np.savez(
            output / f"{oid}.npz",
            vertices=np.concatenate(vertices),
            faces=np.concatenate(faces),
            parts=parts[oid],
        )

    if "source_model" in request:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from scene_initialization.export_editable_room import (
            _find_transform,
            _owned_meshes,
            _record_meshes,
        )

        root = next(o for o in scene.objects if o.get("room_id") == request["ids"][0])
        placed = _record_meshes(_owned_meshes(root))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=request["source_model"])
        bpy.context.scene.frame_set(0)
        source = _record_meshes([o for o in bpy.context.scene.objects if o.type == "MESH"])
        matrix, _ = _find_transform(source, placed)
        glb_to_blender = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        (output / "placement.json").write_text(json.dumps((matrix @ glb_to_blender).tolist()))


SHELL_PREFIXES = ("Floor", "Ceiling", "Wall")


def _is_shell(name: str) -> bool:
    return any(name.startswith(p) for p in SHELL_PREFIXES)


def _bake_in_blender(out_glb: str, res: int) -> None:
    import bpy

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    # GPU if the build allows it, else CPU — albedo bake is cheap (few samples).
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.get_devices()
        if any(d.type != "CPU" for d in prefs.devices):
            scene.cycles.device = "GPU"
    except Exception:
        scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    bake = scene.render.bake
    bake.use_pass_direct = False
    bake.use_pass_indirect = False
    bake.use_pass_color = True  # DIFFUSE colour pass = pure albedo (no lighting)
    bake.margin = 6

    shell = [
        o for o in bpy.data.objects if o.type == "MESH" and o.data.materials and _is_shell(o.name)
    ]
    print(f"  baking {len(shell)} shell mesh(es): {[o.name for o in shell]}")

    for o in shell:
        me = o.data
        # Existing UV layers can be raw WORLD-coordinate dumps (procedural tiling writes metres
        # into UVs) — far outside 0-1, so baking through them writes NOTHING (empty/patchy glb
        # walls). Always bake into a FRESH smart-projected layer: `uv_layers.active` is the bake
        # WRITE target, while the material keeps sampling its own coords (Object/original UVs).
        bake_uv = me.uv_layers.new(name="BakeUV")
        me.uv_layers.active = bake_uv
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")

        # Materials are often SHARED across walls (one Wall_Paint_Cream on all of them). We bake
        # and rewire per OBJECT, which mutates the material — after the first wall is rewired the
        # shared node graph is gone and every later wall bakes black. Make each slot single-user.
        for i, mat in enumerate(me.materials):
            if mat is not None and mat.users > 1:
                me.materials[i] = mat.copy()

        # Per material slot: THREE bake targets (albedo / roughness / normal) so the glb keeps the
        # material's CHARACTER — a flat roughness+no-normal rewire reads plasticky vs the render.
        targets = []
        for mat in me.materials:
            if mat is None or not mat.use_nodes:
                targets.append(None)
                continue
            imgs = {}
            for kind in ("base", "rough", "norm"):
                img = bpy.data.images.new(f"bake_{o.name}_{mat.name}_{kind}", res, res, alpha=False)
                if kind != "base":
                    img.colorspace_settings.name = "Non-Color"
                imgs[kind] = img
            targets.append((mat, imgs))

        bpy.context.view_layer.objects.active = o
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)

        def _bake_into(kind, bake_type, **kw):
            # point every material's ACTIVE image node at this kind's image, then bake once
            for t in targets:
                if t is None:
                    continue
                mat, imgs = t
                nt = mat.node_tree
                node = nt.nodes.get("_bake_target")
                if node is None:
                    node = nt.nodes.new("ShaderNodeTexImage")
                    node.name = "_bake_target"
                node.image = imgs[kind]
                nt.nodes.active = node
            bpy.ops.object.bake(type=bake_type, margin=6, **kw)

        # NB: the bake OPERATOR ignores scene.render.bake.* (those only feed the UI button) — pass
        # pass_filter explicitly, or DIRECT+INDIRECT lighting gets baked into the albedo and the
        # glb walls come out black with shadow silhouettes burned in.
        _bake_into("base", "DIFFUSE", pass_filter={"COLOR"})
        _bake_into("rough", "ROUGHNESS")
        _bake_into("norm", "NORMAL")  # tangent-space by default

        # display/export must go through the SAME layer the bake wrote to
        me.uv_layers["BakeUV"].active_render = True

        # rewire each baked material to UV-mapped baseColor + roughness + normal — all three are
        # glTF-exportable (the exporter packs roughness into the metallicRoughness texture).
        for t in targets:
            if t is None:
                continue
            mat, imgs = t
            for img in imgs.values():
                img.pack()
            nt = mat.node_tree
            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            tb = nt.nodes.new("ShaderNodeTexImage")
            tb.image = imgs["base"]
            tr = nt.nodes.new("ShaderNodeTexImage")
            tr.image = imgs["rough"]
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = imgs["norm"]
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(tb.outputs["Color"], bsdf.inputs["Base Color"])
            nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
            nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
            if "Metallic" in bsdf.inputs:
                bsdf.inputs["Metallic"].default_value = 0.0

    # export ALL visible geometry (baked shell + untouched furniture/openings)
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.data.objects:
        if o.type in {"MESH", "EMPTY"} and not o.hide_get():
            o.select_set(True)
    os.makedirs(os.path.dirname(out_glb), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=out_glb,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_extras=True,
        export_animations=True,
        export_cameras=False,
        export_lights=False,
    )
    print(f"  BAKED + EXPORTED -> {out_glb} ({os.path.getsize(out_glb) // 1024} KB)")


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    if "bake" in request:
        bpy.ops.wm.open_mainfile(filepath=request["blend"])
        _bake_in_blender(request["bake"], 1024)
    else:
        export_geometry(request)

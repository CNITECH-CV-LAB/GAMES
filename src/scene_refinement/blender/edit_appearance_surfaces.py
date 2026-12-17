"""Apply and inspect emissive surfaces, texture maps and color response inside Blender."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree


def _principled(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    out = nt.nodes.get("Material Output")
    return nt, bsdf, out


def _new(name):

    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    return m


def make_carpet(name="carpet", color=(0.35, 0.32, 0.30), roughness=0.95, fuzz=0.6, scale=180.0):
    """Matte, fuzzy pile with fine colour break-up and a soft bump — fine bump detail."""
    m = _new(name)
    nt, bsdf, out = _principled(m)
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Sheen Weight" in bsdf.inputs:  # fabric sheen (Blender 4.x)
        bsdf.inputs["Sheen Weight"].default_value = fuzz
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 8.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    # subtle per-fibre colour variation
    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].color = (color[0] * 0.85, color[1] * 0.85, color[2] * 0.85, 1)
    cr.color_ramp.elements[1].color = (
        min(color[0] * 1.15, 1),
        min(color[1] * 1.15, 1),
        min(color[2] * 1.15, 1),
        1,
    )
    nt.links.new(noise.outputs["Fac"], cr.inputs["Fac"])
    nt.links.new(cr.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def make_fabric(name="fabric", color=(0.4, 0.4, 0.45), roughness=0.85):
    """Woven fabric — like carpet but tighter weave + more sheen."""
    return make_carpet(name, color=color, roughness=roughness, fuzz=0.9, scale=350.0)


def make_plaster(name="plaster", color=(0.86, 0.85, 0.82), roughness=0.8, bumpiness=0.12):
    """Painted plaster wall — flat colour with a faint orange-peel bump (never dead-flat)."""
    m = _new(name)
    nt, bsdf, out = _principled(m)
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 12.0
    noise.inputs["Detail"].default_value = 6.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bumpiness
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _grid_material(name, tile_color, grout_color, scale, mortar, roughness, bevel=0.02):
    """Shared brick/tile builder — Brick Texture drives tile-vs-grout colour + a groove bump."""
    import math

    m = _new(name)
    nt, bsdf, out = _principled(m)
    bsdf.inputs["Roughness"].default_value = roughness
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = scale
    brick.inputs["Mortar Size"].default_value = mortar
    brick.inputs["Color1"].default_value = (*tile_color, 1)
    brick.inputs["Color2"].default_value = (
        *[c * 0.92 for c in tile_color],
        1,
    )  # slight tile variation
    brick.inputs["Mortar"].default_value = (*grout_color, 1)
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bevel
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _ = math
    return m


def make_tile(
    name="tile", color=(0.9, 0.9, 0.88), grout=(0.7, 0.7, 0.68), scale=8.0, roughness=0.25
):
    """Ceramic wall/floor tile grid — glossy tiles + matte grout lines."""
    return _grid_material(name, color, grout, scale, mortar=0.02, roughness=roughness)


def make_brick(
    name="brick", color=(0.55, 0.28, 0.20), grout=(0.8, 0.78, 0.74), scale=6.0, roughness=0.8
):
    """Exposed brick wall."""
    return _grid_material(name, color, grout, scale, mortar=0.03, roughness=roughness)


def make_wood_planks(
    name="wood_planks", color=(0.45, 0.30, 0.16), scale=(4.0, 0.5), roughness=0.35
):
    """Wood plank floor — long rectangular planks with grain break-up (herringbone-adjacent)."""
    m = _new(name)
    nt, bsdf, out = _principled(m)
    bsdf.inputs["Roughness"].default_value = roughness
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 3.0
    brick.inputs["Mortar Size"].default_value = 0.003
    brick.inputs["Color1"].default_value = (*color, 1)
    brick.inputs["Color2"].default_value = (*[c * 1.15 for c in color], 1)
    brick.inputs["Row Height"].default_value = 0.12
    brick.inputs["Brick Width"].default_value = 0.6
    # wood grain: stretched noise along the plank
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 2.0
    wave.inputs["Distortion"].default_value = 12.0
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.inputs["Fac"].default_value = 0.3
    nt.links.new(brick.outputs["Color"], mix.inputs["Color1"])
    nt.links.new(wave.outputs["Color"], mix.inputs["Color2"])
    nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    _ = scale
    return m


def make_linoleum(name="linoleum", color=(0.18, 0.21, 0.25), roughness=0.78, pattern_strength=1.0):
    m = _new(name)
    nt, bsdf, out = _principled(m)
    bsdf.inputs["Roughness"].default_value = roughness
    coordinates = nt.nodes.new("ShaderNodeTexCoord")
    cloud = nt.nodes.new("ShaderNodeTexNoise")
    cloud.inputs["Scale"].default_value = 28
    cloud.inputs["Detail"].default_value = 3
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 320
    fine.inputs["Detail"].default_value = 2
    for node in (cloud, fine):
        nt.links.new(coordinates.outputs["Object"], node.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.inputs[0].default_value = 0.28
    nt.links.new(cloud.outputs["Fac"], mix.inputs[1])
    nt.links.new(fine.outputs["Fac"], mix.inputs[2])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    amount = 0.045 * pattern_strength
    ramp.color_ramp.elements[0].color = (*[max(0, c * (1 - amount)) for c in color], 1)
    ramp.color_ramp.elements[1].color = (*[min(1, c * (1 + amount)) for c in color], 1)
    nt.links.new(mix.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0
    bump.inputs["Distance"].default_value = 0.0006
    nt.links.new(fine.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


_DISPATCH = {
    "carpet": make_carpet,
    "fabric": make_fabric,
    "plaster": make_plaster,
    "tile": make_tile,
    "brick": make_brick,
    "wood_planks": make_wood_planks,
    "linoleum": make_linoleum,
}


def make(category: str, name: str | None = None, **params):
    """Build a procedural material by category name; unknown → matte plaster in the given colour."""
    fn = _DISPATCH.get(category.lower())
    if fn is None:
        return make_plaster(
            name or category, **{k: v for k, v in params.items() if k in ("color", "roughness")}
        )
    if name:
        params["name"] = name
    return fn(**params)


class UnsupportedAppearanceEdit(ValueError):
    pass


def principled(material):
    material.use_nodes = True
    nodes = material.node_tree.nodes
    node = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if node is None:
        node = nodes.new("ShaderNodeBsdfPrincipled")
        output = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None) or nodes.new(
            "ShaderNodeOutputMaterial"
        )
        material.node_tree.links.new(node.outputs["BSDF"], output.inputs["Surface"])
    return node


def set_value(material, node, name, value):
    socket = node.inputs.get(name)
    if socket is None:
        raise UnsupportedAppearanceEdit(
            f"This Blender version does not support material input {name}"
        )
    for link in list(socket.links):
        material.node_tree.links.remove(link)
    socket.default_value = value


# Apply the verified scene-linear pivot and gain only to valid photo color, before the alpha mix.
# Identity settings preserve the original socket.
def calibrate_photo_color(material, texture, operation):
    if "photo_contrast" not in operation and "photo_gain" not in operation:
        if "photo_calibration" in operation:
            raise ValueError("Photo calibration statistics require explicit controls")
        if material.get("appearance_photo_calibration"):
            del material["appearance_photo_calibration"]
        return texture.outputs["Color"]
    calibration = operation.get("photo_calibration")
    if not isinstance(calibration, dict):
        raise ValueError("Photo calibration lacks verified source pixel statistics")
    contrast = operation.get("photo_contrast", 1)
    gain = np.asarray(operation.get("photo_gain", [1, 1, 1]), dtype=float)
    pivot = np.asarray(calibration.get("pivot_linear_rgb"), dtype=float)
    effective = np.asarray(calibration.get("effective_gain_rgb"), dtype=float)
    recorded_gain = np.asarray(calibration.get("gain_rgb"), dtype=float)
    if (
        isinstance(contrast, bool)
        or not isinstance(contrast, (int, float))
        or not np.isfinite(contrast)
        or not 0.5 <= contrast <= 2
        or gain.shape != (3,)
        or recorded_gain.shape != (3,)
        or pivot.shape != (3,)
        or effective.shape != (3,)
        or not np.isfinite(gain).all()
        or not np.isfinite(pivot).all()
        or not np.isfinite(effective).all()
        or np.any(gain < 0.5)
        or np.any(gain > 2)
        or np.any(pivot <= 0)
        or np.any(pivot > 1)
    ):
        raise ValueError("Invalid photo calibration parameters or scene-linear pivot")
    if (
        calibration.get("contrast") != contrast
        or not np.allclose(recorded_gain, gain, rtol=0, atol=1e-12)
        or not np.allclose(effective, gain * pivot ** (1 - contrast), rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("Photo calibration statistics differ from the declared parameters")
    color_path = Path(operation["files"]["color"])
    if hashlib.sha256(color_path.read_bytes()).hexdigest() != calibration.get("color_sha256"):
        raise ValueError("The source image fingerprint changed after photo calibration")
    material["appearance_photo_calibration"] = json.dumps(calibration, ensure_ascii=False)
    if contrast == 1 and np.array_equal(gain, [1, 1, 1]):
        return texture.outputs["Color"]
    nodes, links = material.node_tree.nodes, material.node_tree.links
    gamma = nodes.new("ShaderNodeGamma")
    gamma.inputs["Gamma"].default_value = contrast
    links.new(texture.outputs["Color"], gamma.inputs["Color"])
    multiply = nodes.new("ShaderNodeMixRGB")
    multiply.blend_type, multiply.use_clamp = "MULTIPLY", True
    multiply.inputs[0].default_value = 1
    multiply.inputs[2].default_value = (*effective, 1)
    links.new(gamma.outputs["Color"], multiply.inputs[1])
    return multiply.outputs["Color"]


# Use metric world coordinates for consistent texture scale. Planes use their measured tangent basis
# and other surfaces use world XYZ.
def configure_procedural_texture(material, surface, operation):
    nodes, links = material.node_tree.nodes, material.node_tree.links
    geometry = nodes.new("ShaderNodeNewGeometry")
    coordinates = geometry.outputs["Position"]
    plane = surface.get("plane")
    if plane:
        offset = nodes.new("ShaderNodeVectorMath")
        offset.operation = "SUBTRACT"
        links.new(coordinates, offset.inputs[0])
        offset.inputs[1].default_value = plane["center"]
        combined = nodes.new("ShaderNodeCombineXYZ")
        for index, axis in enumerate(("u_axis", "v_axis")):
            dot = nodes.new("ShaderNodeVectorMath")
            dot.operation = "DOT_PRODUCT"
            links.new(offset.outputs["Vector"], dot.inputs[0])
            dot.inputs[1].default_value = plane[axis]
            links.new(dot.outputs["Value"], combined.inputs[index])
        coordinates = combined.outputs["Vector"]
    size = operation.get("tile_size_m", [1, 1])
    scale = nodes.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    links.new(coordinates, scale.inputs[0])
    scale.inputs[1].default_value = (1 / size[0], 1 / size[1], 2 / sum(size))
    for node in list(nodes):
        if (
            node.bl_idname.startswith("ShaderNodeTex")
            and node.type != "TEX_COORD"
            and "Vector" in node.inputs
        ):
            links.new(scale.outputs["Vector"], node.inputs["Vector"])
        if "normal_strength" in operation and node.type in ("BUMP", "NORMAL_MAP"):
            node.inputs["Strength"].default_value = operation["normal_strength"]
    if "pattern_strength" in operation and operation["category"] != "linoleum":
        shader = principled(material)
        previous = next(iter(shader.inputs["Base Color"].links), None)
        if previous:
            mix = nodes.new("ShaderNodeMixRGB")
            mix.inputs[0].default_value = operation["pattern_strength"]
            mix.inputs[1].default_value = (
                *srgb_to_linear(operation.get("color", [0.5, 0.5, 0.5])),
                1,
            )
            links.new(previous.from_socket, mix.inputs[2])
            links.new(mix.outputs[0], shader.inputs["Base Color"])


# Reuse only generated appearance UVs unreferenced by shaders or active editing/render layers.
# Preserve original UVs and ambiguous connections.
def acquire_surface_source_uv(obj):
    protected = {layer.name for layer in obj.data.uv_layers if layer.active_render}
    if obj.data.uv_layers.active:
        protected.add(obj.data.uv_layers.active.name)
    seen = set()

    def visit(node):
        key = node.as_pointer()
        if key in seen:
            return
        seen.add(key)
        if node.type in ("UVMAP", "NORMAL_MAP") and node.uv_map:
            protected.add(node.uv_map)
        if node.type == "ATTRIBUTE":
            protected.add(node.attribute_name)
        if node.type == "GROUP" and node.node_tree:
            for child in node.node_tree.nodes:
                visit(child)
        for socket in node.inputs:
            for link in socket.links:
                visit(link.from_node)

    for material in obj.data.materials:
        if material and material.use_nodes:
            for node in material.node_tree.nodes:
                if node.type == "OUTPUT_MATERIAL":
                    visit(node)
    available = next(
        (
            layer
            for layer in obj.data.uv_layers
            if layer.name.startswith("AppearanceUV") and layer.name not in protected
        ),
        None,
    )
    if available is not None:
        return available
    created = obj.data.uv_layers.new(name="AppearanceUV")
    if created is None:
        raise UnsupportedAppearanceEdit(
            "The UV layer limit was reached with no safe source layer to reuse"
        )
    return created


# Reuse generated atlas coordinates on fixed geometry. Bake each revision to a separate image and
# preserve original or custom UV maps.
def existing_surface_bake_uv(material):
    if (
        not material
        or material.get("appearance_source") not in ("photo", "pbr", "procedural")
        or not material.use_nodes
    ):
        return None
    shader = next(
        (node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None
    )
    if shader is None or not shader.inputs["Base Color"].links:
        return None
    texture = shader.inputs["Base Color"].links[0].from_node
    if texture.type != "TEX_IMAGE" or not texture.inputs["Vector"].links:
        return None
    mapping = texture.inputs["Vector"].links[0].from_node
    return (
        mapping.uv_map
        if mapping.type == "UVMAP" and mapping.uv_map.startswith("AppearanceBakeUV")
        else None
    )


# Use a separate slot for edited faces so shared materials and geometry do not alter other assets.
def apply_material(operation, surfaces):
    surface = surfaces[operation["surface_id"]]
    from scene_refinement.appearance.prepare_appearance_inputs import check_texture_edit

    check_texture_edit(surface, operation, ())
    if surface.get("members"):
        for member in surface["members"]:
            leaf = {**member, "texture_editable": surface.get("texture_editable", False)}
            apply_material({**operation, "surface_id": leaf["id"]}, {leaf["id"]: leaf})
        return
    if surface.get("texture_editable") is False:
        if operation["kind"] != "parameters" or "color" in operation:
            raise UnsupportedAppearanceEdit(
                "The foreground material protects its texture, UVs and base color"
            )
    obj = bpy.data.objects[surface["mesh"]]
    if obj.data.users > 1 or (operation["kind"] == "multiview" and obj.data.library):
        obj.data = obj.data.copy()
    previous_active_uv = obj.data.uv_layers.active.name if obj.data.uv_layers.active else None
    previous_render_uv = next(
        (layer.name for layer in obj.data.uv_layers if layer.active_render), None
    )
    source_uv_name, source_size = None, None
    slots = {obj.data.polygons[index].material_index for index in surface["polygons"]}
    if len(slots) != 1:
        raise UnsupportedAppearanceEdit(
            "This surface spans different materials. Select a specific component plane."
        )
    current_slot = next(iter(slots))
    old = obj.data.materials[current_slot] if current_slot < len(obj.data.materials) else None
    if surface.get("texture_policy") and old and old.use_nodes:
        linked = {
            socket.name
            for n in old.node_tree.nodes
            if n.type == "BSDF_PRINCIPLED"
            for socket in n.inputs
            if socket.is_linked
        }
        check_texture_edit(surface, operation, linked)
    if any(key in operation for key in ("photo_contrast", "photo_gain", "photo_calibration")):
        if operation["kind"] != "photo" or surface.get("texture_editable") is False:
            raise ValueError("Photo calibration requires an editable photo target")
    if "base_color_scale" in operation and (
        operation["kind"] != "parameters"
        or "color" in operation
        or not surface.get("texture_editable")
        or surface.get("content_sensitive")
        or old
        and old.get("appearance_source") == "photo"
        or not 0.25 <= operation["base_color_scale"] <= 4.0
    ):
        raise UnsupportedAppearanceEdit("This surface or parameter prohibits base-color scaling")
    target_uv_name = existing_surface_bake_uv(old)
    if operation["kind"] == "restore_masked_photo":
        return restore_masked_surface_texture(obj, surface, operation)
    if old and old.get("appearance_source") == "photo" and operation["kind"] != "photo":
        if operation["kind"] in ("pbr", "procedural") or "color" in operation:
            raise UnsupportedAppearanceEdit(
                "Observed photo content permits physical controls or reprojection of the original photograph"
            )
    material = old.copy() if old else bpy.data.materials.new("Appearance")
    material.name = "Appearance_" + operation["surface_id"]
    if old and operation["kind"] in ("parameters", "photo") and old.use_nodes:
        if not any(node.type == "BSDF_PRINCIPLED" for node in old.node_tree.nodes):
            raise UnsupportedAppearanceEdit(
                "The current emissive or custom shader lacks a preservable Principled connection"
            )
    if operation["kind"] == "multiview":
        apply_surface_map(material, surface, operation)
    if operation["kind"] == "procedural":
        color = operation.get("color", [0.5, 0.5, 0.5])
        name = material.name
        bpy.data.materials.remove(material)
        options = (
            {"pattern_strength": operation.get("pattern_strength", 1)}
            if operation["category"] == "linoleum"
            else {}
        )
        material = make(
            operation["category"], name=name, color=tuple(srgb_to_linear(color)), **options
        )
        configure_procedural_texture(material, surface, operation)
    shader = principled(material)
    params = {
        "roughness": "Roughness",
        "metallic": "Metallic",
        "transmission": "Transmission Weight",
        "ior": "IOR",
        "specular_ior_level": "Specular IOR Level",
        "emission_strength": "Emission Strength",
    }
    for key, socket in params.items():
        if key in operation:
            if surface.get("texture_editable") is False and shader.inputs[socket].is_linked:
                raise UnsupportedAppearanceEdit(
                    "The existing foreground channel map requires scaling at its source"
                )
            set_value(material, shader, socket, operation[key])
    if "color" in operation and operation["kind"] != "procedural":
        set_value(material, shader, "Base Color", (*srgb_to_linear(operation["color"]), 1))
    if "base_color_scale" in operation:
        # Scale the existing scene-linear color output to retain its UVs, source texture and
        # calibrated response.
        socket = shader.inputs["Base Color"]
        scale = operation["base_color_scale"]
        if socket.is_linked:
            mix = material.node_tree.nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "MULTIPLY"
            mix.inputs[0].default_value = 1.0
            mix.inputs[2].default_value = (scale, scale, scale, 1.0)
            material.node_tree.links.new(socket.links[0].from_socket, mix.inputs[1])
            material.node_tree.links.new(mix.outputs[0], socket)
        else:
            r, g, b, alpha = socket.default_value
            socket.default_value = (r * scale, g * scale, b * scale, alpha)
    if "emission_color" in operation:
        set_value(
            material, shader, "Emission Color", (*srgb_to_linear(operation["emission_color"]), 1)
        )
    kind = operation["kind"]
    if kind != "parameters" or not material.get("appearance_source"):
        material["appearance_source"] = kind
    if kind in ("photo", "pbr"):
        nodes, links = material.node_tree.nodes, material.node_tree.links
        mapping = nodes.new("ShaderNodeUVMap")
        uv = acquire_surface_source_uv(obj)
        mapping.uv_map = uv.name
        source_uv_name = uv.name
        plane = surface["plane"]
        if kind == "photo" and plane is None:
            raise ValueError("Photo textures must be bound to a verified plane")
        # Nonplanar PBR uses the existing UV layout, which carries the appearance orientation.
        if plane:
            center, u, v = [np.array(plane[k]) for k in ("center", "u_axis", "v_axis")]
            scale = plane["size_m"] if kind == "photo" else operation.get("tile_size_m", [1, 1])
            for index in surface["polygons"]:
                for loop in obj.data.polygons[index].loop_indices:
                    point = (
                        np.asarray(
                            obj.matrix_world
                            @ obj.data.vertices[obj.data.loops[loop].vertex_index].co
                        )
                        - center
                    )
                    uv.data[loop].uv = (
                        float(point @ u / scale[0] + 0.5),
                        float(point @ v / scale[1] + 0.5),
                    )
        else:
            previous = next((layer for layer in obj.data.uv_layers if layer != uv), None)
            if previous is None:
                raise UnsupportedAppearanceEdit("Nonplanar PBR requires an existing UV map")
            for a, b in zip(uv.data, previous.data):
                a.uv = b.uv
        images = operation["files"]
        for key, socket in [
            ("color", "Base Color"),
            ("roughness", "Roughness"),
            ("normal", "Normal"),
        ]:
            if key not in images:
                continue
            texture = nodes.new("ShaderNodeTexImage")
            texture.image = bpy.data.images.load(images[key], check_existing=False)
            if key != "color":
                texture.image.colorspace_settings.name = "Non-Color"
            texture.image.pack()
            dimensions = tuple(texture.image.size)
            source_size = (
                dimensions
                if source_size is None
                else tuple(max(a, b) for a, b in zip(source_size, dimensions))
            )
            links.new(mapping.outputs["UV"], texture.inputs["Vector"])
            if kind == "photo":
                mix = nodes.new("ShaderNodeMixRGB")
                mix.blend_type = "MIX"
                old_link = next(iter(shader.inputs["Base Color"].links), None)
                if old_link:
                    links.new(old_link.from_socket, mix.inputs[1])
                else:
                    mix.inputs[1].default_value = shader.inputs["Base Color"].default_value
                fallback = surface.get("original_base_color_linear")
                if (
                    old
                    and old.get("appearance_source") == "photo"
                    and fallback is not None
                    and images.get("redaction")
                ):
                    # Reset only officially masked pixels. Other unobserved areas retain previously
                    # verified photo content.
                    reset = nodes.new("ShaderNodeTexImage")
                    reset.image = bpy.data.images.load(images["redaction"], check_existing=False)
                    reset.image.colorspace_settings.name = "Non-Color"
                    reset.image.pack()
                    links.new(mapping.outputs["UV"], reset.inputs["Vector"])
                    base = nodes.new("ShaderNodeMixRGB")
                    links.new(reset.outputs["Color"], base.inputs[0])
                    if old_link:
                        links.new(old_link.from_socket, base.inputs[1])
                    else:
                        base.inputs[1].default_value = shader.inputs["Base Color"].default_value
                    base.inputs[2].default_value = fallback
                    links.new(base.outputs[0], mix.inputs[1])
                links.new(texture.outputs["Alpha"], mix.inputs[0])
                links.new(calibrate_photo_color(material, texture, operation), mix.inputs[2])
                links.new(mix.outputs["Color"], shader.inputs["Base Color"])
            elif key == "normal":
                normal = nodes.new("ShaderNodeNormalMap")
                normal.uv_map = uv.name
                normal.inputs["Strength"].default_value = operation.get("normal_strength", 0.05)
                links.new(texture.outputs["Color"], normal.inputs["Color"])
                links.new(normal.outputs["Normal"], shader.inputs[socket])
            elif key == "roughness" and "roughness" in operation:
                mix = nodes.new("ShaderNodeMixRGB")
                mix.inputs[0].default_value = operation.get("roughness_map_weight", 0.2)
                mix.inputs[1].default_value = (operation["roughness"],) * 3 + (1,)
                links.new(texture.outputs["Color"], mix.inputs[2])
                links.new(mix.outputs[0], shader.inputs[socket])
            else:
                links.new(texture.outputs["Color"], shader.inputs[socket])
    for key, socket_name in [
        ("roughness_scale", "Roughness"),
        ("metallic_scale", "Metallic"),
        ("transmission_scale", "Transmission Weight"),
        ("specular_ior_level_scale", "Specular IOR Level"),
    ]:
        if key not in operation:
            continue
        socket = shader.inputs[socket_name]
        if key == "specular_ior_level_scale" and not socket.is_linked:
            socket.default_value = min(1.0, max(0.0, socket.default_value * operation[key]))
            continue
        node = material.node_tree.nodes.new("ShaderNodeMath")
        node.operation, node.use_clamp = "MULTIPLY", True
        previous = next(iter(socket.links), None)
        if previous:
            material.node_tree.links.new(previous.from_socket, node.inputs[0])
        else:
            node.inputs[0].default_value = socket.default_value
        node.inputs[1].default_value = operation[key]
        material.node_tree.links.new(node.outputs[0], socket)
    obj.data.materials.append(material)
    for index in surface["polygons"]:
        obj.data.polygons[index].material_index = len(obj.data.materials) - 1
    # Restore the original UV layer by name. Layer zero need not be the active sampling basis.
    if previous_active_uv:
        obj.data.uv_layers.active = obj.data.uv_layers[previous_active_uv]
    if previous_render_uv:
        obj.data.uv_layers[previous_render_uv].active_render = True
    if kind in ("procedural", "photo", "pbr"):
        resolution = 512 if source_size is None else min(4096, max(128, max(source_size)))
        bake_surface_material(
            obj,
            material,
            resolution,
            source_uv_name=source_uv_name,
            source_size=source_size,
            polygons=surface["polygons"],
            target_uv_name=target_uv_name,
        )


# Size the bake from per-triangle source-to-atlas UV Jacobians so narrow islands retain writing
# detail.
def select_bake_resolution(
    obj, source_uv_name, source_size, target_uv_name, polygons, minimum, limit=4096
):
    source_uv = obj.data.uv_layers[source_uv_name]
    target_uv = obj.data.uv_layers[target_uv_name]
    selected = set(polygons)
    obj.data.calc_loop_triangles()
    required = 0.0
    for triangle in obj.data.loop_triangles:
        if triangle.polygon_index not in selected:
            continue
        source = np.asarray([source_uv.data[index].uv[:] for index in triangle.loops])
        target = np.asarray([target_uv.data[index].uv[:] for index in triangle.loops])
        source_edges = (source[1:] - source[0]).T
        target_edges = (target[1:] - target[0]).T
        if abs(np.linalg.det(target_edges)) <= 1e-12:
            continue
        jacobian = np.diag(source_size) @ source_edges @ np.linalg.inv(target_edges)
        required = max(required, float(np.linalg.svd(jacobian, compute_uv=False).max()))
    if not np.isfinite(required) or required <= 0:
        raise ValueError("No valid source UV triangle for texture density estimation")
    # Allow bilinear filtering headroom and round in 128-pixel steps to avoid an unnecessary jump in
    # memory.
    resolution = min(limit, max(int(minimum), int(np.ceil(required * 1.05 / 128)) * 128))
    return resolution, {
        "source_size": list(source_size),
        "source_uv": source_uv_name,
        "bake_uv": target_uv_name,
        "required_resolution": required,
        "resolution": resolution,
        "density_preserved": resolution + 1e-6 >= required,
        "resolution_limit": limit,
    }


# Bake the Principled Base Color input directly, independent of metallic, transmission or IOR energy
# weighting.
def bake_base_color(material, uv_name):
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = principled(material)
    outputs = [node for node in nodes if node.type == "OUTPUT_MATERIAL"]
    if not outputs:
        raise ValueError("Base-color baking requires a material output")
    previous = [
        (node.inputs["Surface"], [link.from_socket for link in node.inputs["Surface"].links])
        for node in outputs
    ]
    target_node = nodes.active
    emission = nodes.new("ShaderNodeEmission")
    nodes.active = target_node
    try:
        source = next(iter(shader.inputs["Base Color"].links), None)
        if source:
            links.new(source.from_socket, emission.inputs["Color"])
        else:
            emission.inputs["Color"].default_value = shader.inputs["Base Color"].default_value
        emission.inputs["Strength"].default_value = 1
        for socket, _ in previous:
            links.new(emission.outputs["Emission"], socket)
        bpy.ops.object.bake(type="EMIT", margin=4, uv_layer=uv_name)
    finally:
        for socket, sources in previous:
            for link in list(socket.links):
                links.remove(link)
            for source in sources:
                links.new(source, socket)
        nodes.remove(emission)
        nodes.active = target_node


# Bake the color entering Base Color for glTF, including procedural or masked-photo mixes. Exclude
# scene lighting and reflected energy.
def bake_surface_material(
    obj,
    material,
    resolution=512,
    *,
    source_uv_name=None,
    source_size=None,
    polygons=None,
    target_uv_name=None,
):
    scene = bpy.context.scene
    previous_quality = (scene.render.engine, scene.cycles.device, scene.cycles.samples)
    try:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 4
        previous_active = obj.data.uv_layers.active_index
        previous_render = next(
            (layer.name for layer in obj.data.uv_layers if layer.active_render), None
        )
        reuse_uv = target_uv_name is not None and obj.data.uv_layers.get(target_uv_name) is not None
        uv = (
            obj.data.uv_layers[target_uv_name]
            if reuse_uv
            else obj.data.uv_layers.new(name="AppearanceBakeUV")
        )
        if uv is None:
            raise UnsupportedAppearanceEdit("No safe atlas UV layer is available")
        # Edit Mode rebuilds mesh RNA. Reacquire UV layers by name on return.
        uv_name = uv.name
        obj.data.uv_layers.active = uv
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        if not reuse_uv:
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
            bpy.ops.object.mode_set(mode="OBJECT")
        images = {}
        try:
            if source_uv_name is not None:
                resolution, density = select_bake_resolution(
                    obj, source_uv_name, source_size, uv_name, polygons, resolution
                )
                density["reused_bake_uv"] = reuse_uv
                material["appearance_bake_density"] = json.dumps(density, ensure_ascii=False)
            for kind, bake_type in [
                ("color", "EMIT"),
                ("roughness", "ROUGHNESS"),
                ("normal", "NORMAL"),
            ]:
                image = bpy.data.images.new(
                    f"{material.name}_{kind}", resolution, resolution, alpha=False
                )
                if kind != "color":
                    image.colorspace_settings.name = "Non-Color"
                images[kind] = image
                temporary = []
                try:
                    for other in {m for m in obj.data.materials if m}:
                        was_using_nodes = other.use_nodes
                        other.use_nodes = True
                        active = other.node_tree.nodes.active
                        target = other.node_tree.nodes.new("ShaderNodeTexImage")
                        target.image = image
                        other.node_tree.nodes.active = target
                        temporary.append((other, target, active, was_using_nodes))
                    print(f"Baking appearance material: {obj.name}/{kind}", flush=True)
                    if kind == "color":
                        bake_base_color(material, uv_name)
                    else:
                        bpy.ops.object.bake(type=bake_type, margin=4, uv_layer=uv_name)
                    print(f"Baked appearance material: {obj.name}/{kind}", flush=True)
                    image.pack()
                finally:
                    for other, node, active, was_using_nodes in temporary:
                        other.node_tree.nodes.remove(node)
                        other.node_tree.nodes.active = active
                        other.use_nodes = was_using_nodes
            node = principled(material)
            mapping = material.node_tree.nodes.new("ShaderNodeUVMap")
            mapping.uv_map = uv_name
            for kind, socket in [
                ("color", "Base Color"),
                ("roughness", "Roughness"),
                ("normal", "Normal"),
            ]:
                texture = material.node_tree.nodes.new("ShaderNodeTexImage")
                texture.image = images[kind]
                material.node_tree.links.new(mapping.outputs["UV"], texture.inputs["Vector"])
                if kind == "normal":
                    normal = material.node_tree.nodes.new("ShaderNodeNormalMap")
                    normal.uv_map = uv_name
                    material.node_tree.links.new(texture.outputs["Color"], normal.inputs["Color"])
                    material.node_tree.links.new(normal.outputs["Normal"], node.inputs[socket])
                else:
                    material.node_tree.links.new(texture.outputs["Color"], node.inputs[socket])
        finally:
            obj.data.uv_layers.active_index = previous_active
            if previous_render:
                obj.data.uv_layers[previous_render].active_render = True
    finally:
        scene.render.engine, scene.cycles.device, scene.cycles.samples = previous_quality


def srgb_to_linear(values):
    return [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in values]


# Split a measured area light into opposite emission directions using the declared upward power
# fraction. Preserve total power.
def has_native_emission(material):
    if not material or not material.use_nodes:
        return False
    output = next(
        (n for n in material.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output),
        None,
    )
    if not output:
        return False
    pending = [link.from_node for link in output.inputs["Surface"].links]
    seen = set()
    while pending:
        node = pending.pop()
        if node.as_pointer() in seen:
            continue
        seen.add(node.as_pointer())
        if node.type in ("EMISSION", "BSDF_PRINCIPLED"):
            color, strength = (
                ("Color", "Strength")
                if node.type == "EMISSION"
                else ("Emission Color", "Emission Strength")
            )
            if color in node.inputs and strength in node.inputs:
                c, e = node.inputs[color], node.inputs[strength]
                if (e.is_linked or e.default_value > 0) and (
                    c.is_linked or max(c.default_value[:3]) > 0
                ):
                    return True
        pending.extend(
            link.from_node for sock in node.inputs if sock.type == "SHADER" for link in sock.links
        )
    return False


def camera_or_glossy(nodes, links):
    """Return the visibility mask shared by view-dependent material effects."""
    rays = nodes.new("ShaderNodeLightPath")
    visible = nodes.new("ShaderNodeMath")
    visible.operation = "MAXIMUM"
    links.new(rays.outputs["Is Camera Ray"], visible.inputs[0])
    links.new(rays.outputs["Is Glossy Ray"], visible.inputs[1])
    return visible.outputs[0]


def copy_emissive_material(original, specification):
    material = original.copy()
    material.name = "Emissive_" + specification["owner"] + "_" + original.name
    nodes, links = material.node_tree.nodes, material.node_tree.links
    output = next(n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    source = output.inputs["Surface"].links[0].from_socket
    emission = nodes.new("ShaderNodeEmission")
    emission.label = "RGB-D verified emission"
    emission.inputs["Strength"].default_value = specification["strength"]
    emission.inputs["Color"].default_value = (*specification["color_linear"], 1)
    if specification["paired_light"]:
        visible = camera_or_glossy(nodes, links)
        mix = nodes.new("ShaderNodeMixShader")
        links.new(visible, mix.inputs[0])
        links.new(source, mix.inputs[1])
        links.new(emission.outputs[0], mix.inputs[2])
    else:
        mix = nodes.new("ShaderNodeAddShader")
        links.new(source, mix.inputs[0])
        links.new(emission.outputs[0], mix.inputs[1])
    links.new(mix.outputs[0], output.inputs["Surface"])
    material["rgbd_emitter_owner"] = specification["owner"]
    return material


def apply_emissive_surfaces(specifications, surfaces):
    report = {}
    for spec in specifications:
        owner = spec["owner"]
        points = spec["points"]
        tree = KDTree(len(points))
        for index, point in enumerate(points):
            tree.insert(point, index)
        tree.balance()
        direction = np.asarray(spec["direction"])
        changed = 0
        for surface_id in spec["surfaces"]:
            group = surfaces[surface_id]
            if group["owner"] != owner:
                raise ValueError("The emitting surface does not belong to the selected object")
            for leaf in group.get("members", [group]):
                obj = bpy.data.objects[leaf["mesh"]]
                if obj.data.users > 1 or obj.data.library:
                    obj.data = obj.data.copy()
                mesh = obj.data
                matrix = obj.matrix_world
                normals = matrix.to_3x3().inverted().transposed()
                new_slots = {}
                preserved = set()
                polygons = np.asarray(leaf["polygons"], dtype=int)
                centers = np.empty(len(mesh.polygons) * 3, dtype="f4")
                normals_local = np.empty_like(centers)
                mesh.polygons.foreach_get("center", centers)
                mesh.polygons.foreach_get("normal", normals_local)
                world = np.asarray(matrix)
                centers = centers.reshape(-1, 3)[polygons] @ world[:3, :3].T + world[:3, 3]
                normal = normals_local.reshape(-1, 3)[polygons] @ np.asarray(normals).T
                facing = normal @ direction / np.maximum(np.linalg.norm(normal, axis=1), 1e-8)
                downward = spec.get("kind") == "downward"
                active = facing >= (0.38 if downward else 0.1)
                if downward:
                    # Restrict emission to the lower edge of a suspended fixture. Extend confirmed
                    # bright hits along that edge to account for small scan-to-model offsets.
                    bounds = np.asarray(group["bounds"])
                    height = bounds[1, 2] - bounds[0, 2]
                    active &= centers[:, 2] <= bounds[0, 2] + np.clip(height * 0.15, 0.018, 0.055)
                indices = np.flatnonzero(active)
                if not len(indices):
                    continue
                hits = np.array(
                    [tree.find(centers[i])[2] <= spec["radius"] for i in indices], dtype=bool
                )
                if not hits.any():
                    continue
                if downward and len(indices) >= 12:
                    xy = centers[indices, :2]
                    axes = np.linalg.eigh(np.cov(xy.T))[1]
                    span = np.ptp(np.percentile(xy @ axes, [2, 98], axis=0), axis=0)
                    if span[1] >= 0.25 and span[1] >= 4 * max(span[0], 0.01):
                        hits[:] = True
                for index in polygons[indices[hits]]:
                    face = mesh.polygons[int(index)]
                    slot = face.material_index
                    if slot >= len(mesh.materials):
                        continue
                    original = mesh.materials[slot]
                    if slot in preserved:
                        continue
                    if not original or not original.use_nodes or original.get("rgbd_emitter_owner"):
                        preserved.add(slot)
                        continue
                    if slot not in new_slots and has_native_emission(original):
                        preserved.add(slot)
                        continue
                    if slot not in new_slots:
                        mesh.materials.append(copy_emissive_material(original, spec))
                        new_slots[slot] = len(mesh.materials) - 1
                    face.material_index = new_slots[slot]
                    changed += 1
        report[owner] = changed
    return report


def measure_fit_surfaces(probe, surfaces):
    directory = Path(probe["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    table = {}
    planes = []
    for index, identifier in enumerate(probe["ids"]):
        surface = surfaces[identifier]
        plane = surface["plane"]
        planes.append(
            (
                np.array(plane["center"]),
                np.array([plane["u_axis"], plane["v_axis"]]),
                np.array(plane["size_m"]),
            )
        )
        obj = bpy.data.objects[surface["mesh"]]
        if obj.modifiers or obj.hide_render or not obj.visible_camera:
            continue
        for face in surface["polygons"]:
            table[obj.name, face] = index
    scene = bpy.context.scene
    graph = bpy.context.evaluated_depsgraph_get()
    for view in probe["views"]:
        w, h = view["image_size"]
        scale = min(1, 256 / max(w, h))
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = np.meshgrid(
            (np.arange(width) + 0.5) * w / width - 0.5, (np.arange(height) + 0.5) * h / height - 0.5
        )
        pose = np.array(view["camera_to_world_cv_source_z_up"])
        directions = (
            np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(view["K"]).T @ pose[:3, :3].T
        )
        origin = Vector(pose[:3, 3])
        tags = np.full((height, width), -1, np.int32)
        depth = np.zeros((height, width), np.float32)
        uv = np.zeros((height, width, 2), np.float32)
        positions = np.zeros((height, width, 3), np.float32)
        for row, rays in enumerate(directions):
            for col, ray in enumerate(rays):
                hit, point, normal, face, obj, matrix = scene.ray_cast(graph, origin, Vector(ray))
                index = table.get((obj.name, face)) if hit else None
                if index is None or normal.dot(Vector(ray).normalized()) > -0.12:
                    continue
                if matrix != obj.matrix_world:
                    continue
                positions[row, col] = point
                tags[row, col] = index
        for index in np.unique(tags[tags >= 0]):
            center, axes, size = planes[index]
            mask = tags == index
            points = positions[mask]
            uv[mask] = ((points - center) @ axes.T) / size + 0.5
            depth[mask] = (points - pose[:3, 3]) @ pose[:3, 2]
        np.savez_compressed(
            directory / f"hits_{view['frame_id']}.npz", tags=tags, uv=uv, depth=depth
        )
    levels = np.r_[0.0, np.geomspace(0.0001, 8.0, 31)].astype("f4")
    rgb = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), axis=-1).reshape(-1, 3)
    image = bpy.data.images.new("MultiviewResponse", width=32 * 32, height=32, float_buffer=True)
    try:
        image.colorspace_settings.name = "Linear Rec.709"
        image.pixels.foreach_set(
            np.column_stack((rgb, np.ones(len(rgb), "f4"))).astype("f4").ravel()
        )
        image.update()
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_depth = "8"
        image.save_render(str(directory / "response.png"), scene=scene)
        np.save(directory / "linear.npy", rgb)
    finally:
        bpy.data.images.remove(image)


def apply_surface_map(material, surface, operation):
    nodes, links = material.node_tree.nodes, material.node_tree.links
    output = next(n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    shader = output.inputs["Surface"].links[0].from_node
    if shader.type != "BSDF_PRINCIPLED":
        raise ValueError(
            "Multiview calibration requires a Principled shader directly connected to the output"
        )
    path = Path(operation["map"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != operation["map_sha256"]:
        raise ValueError("The calibration texture fingerprint changed")
    data = np.load(path, allow_pickle=False)
    height, width, channels = data.shape
    if channels != 4 or not np.isfinite(data).all():
        raise ValueError("The calibration texture must contain finite RGBA values")
    image = bpy.data.images.new(
        "Multiview_" + surface["id"], width, height, alpha=True, float_buffer=True
    )
    image.colorspace_settings.name = "Non-Color"
    image.alpha_mode = "CHANNEL_PACKED"
    image.file_format = "OPEN_EXR"
    image.pixels.foreach_set(np.ascontiguousarray(data, dtype="f4").ravel())
    image.update()
    image.pack()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    texture["multiview_map_sha256"] = operation["map_sha256"]
    texture.extension = "CLIP"
    plane = surface["plane"]
    pos = nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    uv = nodes.new("ShaderNodeCombineXYZ")
    for i, key in enumerate(("u_axis", "v_axis")):
        dot = nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        links.new(pos, dot.inputs[0])
        dot.inputs[1].default_value = plane[key]
        scale = nodes.new("ShaderNodeMath")
        scale.operation = "MULTIPLY_ADD"
        links.new(dot.outputs["Value"], scale.inputs[0])
        scale.inputs[1].default_value = 1 / plane["size_m"][i]
        scale.inputs[2].default_value = (
            0.5 - np.dot(plane["center"], plane[key]) / plane["size_m"][i]
        )
        links.new(scale.outputs[0], uv.inputs[i])
    links.new(uv.outputs[0], texture.inputs["Vector"])
    weight = nodes.new("ShaderNodeMath")
    weight.operation = "MULTIPLY"
    links.new(texture.outputs["Alpha"], weight.inputs[0])
    weight.inputs[1].default_value = operation["weight"]
    if operation["mode"] == "gain":
        base = shader.inputs["Base Color"]
        mix = nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        links.new(weight.outputs[0], mix.inputs[0])
        if base.is_linked:
            links.new(base.links[0].from_socket, mix.inputs[1])
        else:
            mix.inputs[1].default_value = base.default_value
        links.new(texture.outputs["Color"], mix.inputs[2])
        links.new(mix.outputs[0], base)
    else:
        visible = camera_or_glossy(nodes, links)
        factor = nodes.new("ShaderNodeMath")
        factor.operation = "MULTIPLY"
        links.new(visible, factor.inputs[0])
        links.new(weight.outputs[0], factor.inputs[1])
        emit = nodes.new("ShaderNodeEmission")
        links.new(texture.outputs["Color"], emit.inputs["Color"])
        mix = nodes.new("ShaderNodeMixShader")
        links.new(factor.outputs[0], mix.inputs[0])
        links.new(output.inputs["Surface"].links[0].from_socket, mix.inputs[1])
        links.new(emit.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], output.inputs["Surface"])


def verify_surface_maps(operations, surfaces):
    for op in operations:
        surface = surfaces[op["surface_id"]]
        mesh = bpy.data.objects[surface["mesh"]].data
        slots = {mesh.polygons[i].material_index for i in surface["polygons"]}
        if len(slots) != 1:
            raise ValueError("The calibrated plane's material slot changed after saving")
        material = mesh.materials[slots.pop()]
        nodes = [
            n
            for n in material.node_tree.nodes
            if n.type == "TEX_IMAGE" and n.get("multiview_map_sha256") == op["map_sha256"]
        ]
        if len(nodes) != 1 or not nodes[0].image.packed_file:
            raise ValueError(f"Calibration texture was not saved with the scene: {surface['id']}")
        image = nodes[0].image
        values = np.empty(len(image.pixels), "f4")
        image.pixels.foreach_get(values)
        expected = np.load(op["map"], allow_pickle=False)
        if not np.allclose(values.reshape(expected.shape), expected, atol=0.001, rtol=0.001):
            raise ValueError(f"Calibration texture pixels changed after readback: {surface['id']}")


def project_redaction_to_uv(triangles, plane, mask, width, height):
    selected = np.zeros((height, width), dtype=bool)
    mask_height, mask_width = mask.shape
    center, u_axis, v_axis = [np.asarray(plane[key]) for key in ("center", "u_axis", "v_axis")]
    for coordinates, world in triangles:
        a, b, c = coordinates
        transform = np.column_stack((b - a, c - a))
        if abs(np.linalg.det(transform)) < 1e-12:
            continue
        low = np.maximum(0, np.floor(coordinates.min(0) * [width, height] - 0.5).astype(int))
        high = np.minimum(
            [width, height], np.ceil(coordinates.max(0) * [width, height] + 0.5).astype(int)
        )
        columns, rows = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
        texels = np.stack(((columns + 0.5) / width, (rows + 0.5) / height), axis=-1)
        barycentric = (texels - a) @ np.linalg.inv(transform).T
        inside = (barycentric >= -1e-7).all(-1) & (barycentric.sum(-1) <= 1 + 1e-7)
        positions = (
            world[0]
            + barycentric[..., 0, None] * (world[1] - world[0])
            + barycentric[..., 1, None] * (world[2] - world[0])
        )
        offsets = positions - center
        u = offsets @ u_axis / plane["size_m"][0] + 0.5
        v = offsets @ v_axis / plane["size_m"][1] + 0.5
        inside &= (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        x = np.clip(np.floor(u * mask_width).astype(int), 0, mask_width - 1)
        y = np.clip(np.floor(v * mask_height).astype(int), 0, mask_height - 1)
        selected[rows[inside], columns[inside]] |= mask[y[inside], x[inside]]
    return selected


def bake_initial_surface_colors(obj, surface, blend, uv_name, width, height, is_float, colorspace):
    import bpy

    original_name = surface["material"]["name"]
    existing_objects = set(bpy.data.objects)
    existing_materials = set(bpy.data.materials)
    existing_images = set(bpy.data.images)
    original = image = None
    targets = []
    previous_active = obj.data.uv_layers.active_index
    previous_render = next(
        (layer.name for layer in obj.data.uv_layers if layer.active_render), None
    )
    scene = bpy.context.scene
    previous_quality = (scene.render.engine, scene.cycles.device, scene.cycles.samples)
    face_slots = {index: obj.data.polygons[index].material_index for index in surface["polygons"]}
    slot_added = False
    try:
        with bpy.data.libraries.load(str(blend), link=False) as (available, loaded):
            if original_name not in available.materials:
                raise ValueError(f"Original material missing in the initial room: {original_name}")
            loaded.materials = [original_name]
        original = loaded.materials[0]
        if not original.use_nodes or original.node_tree is None:
            raise ValueError("The substrate lacks a recoverable base-color node")
        if set(bpy.data.objects) != existing_objects:
            raise ValueError(
                "The substrate uses an external texture-coordinate object that cannot be recreated safely"
            )
        for node in original.node_tree.nodes:
            if node.type == "UVMAP" and node.uv_map and node.uv_map not in obj.data.uv_layers:
                raise ValueError(f"Original UV map missing on the current surface: {node.uv_map}")
            if node.type == "TEX_IMAGE" and node.image and node.image.source == "FILE":
                if (
                    not node.image.packed_file
                    and not Path(bpy.path.abspath(node.image.filepath)).is_file()
                ):
                    raise ValueError(f"Original substrate texture missing: {node.image.name}")
        output = next(
            (
                node
                for node in original.node_tree.nodes
                if node.type == "OUTPUT_MATERIAL" and node.is_active_output
            ),
            None,
        )
        if output is None:
            raise ValueError("The original substrate lacks an active output")
        source = next(iter(output.inputs["Surface"].links), None)
        if source is None or source.from_node.type != "BSDF_PRINCIPLED":
            raise ValueError(
                "The original substrate lacks a Principled output with recoverable Base Color"
            )
        color = source.from_node.inputs["Base Color"]
        emission = original.node_tree.nodes.new("ShaderNodeEmission")
        if color.is_linked:
            original.node_tree.links.new(color.links[0].from_socket, emission.inputs["Color"])
        else:
            emission.inputs["Color"].default_value = color.default_value
        emission.inputs["Strength"].default_value = 1
        original.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])
        image = bpy.data.images.new(
            "MaskedSurfaceOriginalColor", width, height, alpha=True, float_buffer=is_float
        )
        image.colorspace_settings.name = colorspace
        obj.data.materials.append(original)
        slot_added = True
        for index in face_slots:
            obj.data.polygons[index].material_index = len(obj.data.materials) - 1
        obj.data.uv_layers.active_index = obj.data.uv_layers.find(uv_name)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        for material in {value for value in obj.data.materials if value}:
            was_using_nodes = material.use_nodes
            material.use_nodes = True
            active = material.node_tree.nodes.active
            node = material.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            material.node_tree.nodes.active = node
            targets.append((material, node, active, was_using_nodes))
        scene.render.engine, scene.cycles.device, scene.cycles.samples = "CYCLES", "CPU", 4
        bpy.ops.object.bake(type="EMIT", margin=0)
        return np.asarray(image.pixels[:], dtype=np.float32).reshape(height, width, 4).copy()
    finally:
        for material, node, active, was_using_nodes in targets:
            material.node_tree.nodes.remove(node)
            material.node_tree.nodes.active = active
            material.use_nodes = was_using_nodes
        for index, slot in face_slots.items():
            obj.data.polygons[index].material_index = slot
        if slot_added:
            obj.data.materials.pop(index=len(obj.data.materials) - 1)
        obj.data.uv_layers.active_index = previous_active
        if previous_render:
            obj.data.uv_layers[previous_render].active_render = True
        scene.render.engine, scene.cycles.device, scene.cycles.samples = previous_quality
        for material in set(bpy.data.materials) - existing_materials:
            if material.users == 0:
                bpy.data.materials.remove(material)
        for added in set(bpy.data.objects) - existing_objects:
            bpy.data.objects.remove(added, do_unlink=True)
        for added in set(bpy.data.images) - existing_images:
            if added.users == 0:
                bpy.data.images.remove(added)


def restore_masked_surface_texture(obj, surface, operation):
    import bpy

    if not surface.get("texture_editable") or surface.get("plane") is None:
        raise ValueError("Masked substrate restoration requires a verified room-background plane")
    slots = {obj.data.polygons[index].material_index for index in surface["polygons"]}
    if len(slots) != 1:
        raise ValueError("Masked restoration requires a single existing photo material")
    old = obj.data.materials[next(iter(slots))]
    if not old or old.get("appearance_source") != "photo" or not old.use_nodes:
        raise ValueError("Masked restoration applies only to an existing photo material")
    output = next(
        node
        for node in old.node_tree.nodes
        if node.type == "OUTPUT_MATERIAL" and node.is_active_output
    )
    shader = output.inputs["Surface"].links[0].from_node
    if shader.type != "BSDF_PRINCIPLED" or not shader.inputs["Base Color"].is_linked:
        raise ValueError("Photo base color lacks a preservable Principled image connection")
    texture = shader.inputs["Base Color"].links[0].from_node
    if (
        texture.type != "TEX_IMAGE"
        or texture.image is None
        or not texture.inputs["Vector"].is_linked
    ):
        raise ValueError(
            "Photo base color does not use an existing UV image that can be repaired in place"
        )
    mapping = texture.inputs["Vector"].links[0].from_node
    if mapping.type != "UVMAP" or mapping.uv_map not in obj.data.uv_layers:
        raise ValueError("Photo texture lacks an explicit source UV map")
    width, height = texture.image.size
    uv = obj.data.uv_layers[mapping.uv_map]
    obj.data.calc_loop_triangles()
    faces = set(surface["polygons"])
    triangles = [
        (
            np.array([uv.data[index].uv[:] for index in triangle.loops]),
            np.array(
                [obj.matrix_world @ obj.data.vertices[index].co for index in triangle.vertices]
            ),
        )
        for triangle in obj.data.loop_triangles
        if triangle.polygon_index in faces
    ]
    mask = bpy.data.images.load(operation["files"]["redaction"], check_existing=False)
    try:
        mask.colorspace_settings.name = "Non-Color"
        mask_width, mask_height = mask.size
        values = (
            np.asarray(mask.pixels[:], dtype=np.float32).reshape(mask_height, mask_width, 4)[..., 0]
            > 0.5
        )
        selected = project_redaction_to_uv(triangles, surface["plane"], values, width, height)
    finally:
        bpy.data.images.remove(mask)
    if not selected.any():
        return {"surface_id": surface["id"], "restored_texels": 0, "valid_texels_unchanged": True}
    pixels = np.asarray(texture.image.pixels[:], dtype=np.float32).reshape(height, width, 4)
    updated = pixels.copy()
    original = bake_initial_surface_colors(
        obj,
        surface,
        operation["initial_blend"],
        mapping.uv_map,
        width,
        height,
        texture.image.is_float,
        texture.image.colorspace_settings.name,
    )
    selected &= original[..., 3] > 0.99
    updated[selected, :3] = original[selected, :3]
    source = "initial_material_bake"
    valid_unchanged = bool(np.array_equal(pixels[~selected], updated[~selected]))
    if not valid_unchanged:
        raise ValueError("Masked restoration changed previously valid colors")
    material = old.copy()
    material.name = "Appearance_MaskRestored_" + surface["id"]
    copied_texture = material.node_tree.nodes.get(texture.name)
    restored_image = texture.image.copy()
    restored_image.name = texture.image.name + "_mask_restored"
    restored_image.pixels.foreach_set(updated.reshape(-1))
    restored_image.update()
    restored_image.pack()
    actual = np.asarray(restored_image.pixels[:], dtype=np.float32).reshape(height, width, 4)
    if not np.array_equal(actual[~selected], pixels[~selected]):
        raise ValueError("Packing the image changed valid colors outside the mask")
    if not np.array_equal(
        np.asarray(texture.image.pixels[:], dtype=np.float32).reshape(height, width, 4), pixels
    ):
        raise ValueError("Editing the copy changed the original photo texture")
    copied_texture.image = restored_image
    report = {
        "surface_id": surface["id"],
        "restored_texels": int(selected.sum()),
        "modified_texels": int(np.any(actual != pixels, axis=-1).sum()),
        "total_texels": int(selected.size),
        "valid_texels_unchanged": valid_unchanged,
        "source": source,
        "initial_blend": operation["initial_blend"],
        "original_material": surface["material"]["name"],
        "uv": mapping.uv_map,
        "image": restored_image.name,
    }
    material["masked_surface_restoration"] = json.dumps(report, ensure_ascii=False)
    obj.data.materials.append(material)
    for index in surface["polygons"]:
        obj.data.polygons[index].material_index = len(obj.data.materials) - 1
    return report


def read_render_png(path):
    import bpy

    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        if image.channels != 4:
            raise ValueError("Color response selection requires an RGBA PNG")
        image.colorspace_settings.name = "Non-Color"
        image.alpha_mode = "STRAIGHT"
        width, height = image.size
        values = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(values)
        return np.rint(np.clip(values.reshape(height, width, 4)[::-1], 0, 1) * 255).astype(np.uint8)
    finally:
        bpy.data.images.remove(image)


def score_color_candidate(reference, valid, rgba):
    if (
        reference.dtype != np.uint8
        or rgba.dtype != np.uint8
        or rgba.shape != (*valid.shape, 4)
        or reference.shape != (*valid.shape, 3)
    ):
        raise ValueError("The candidate dimensions or type differ from the fit inputs")
    mask = valid & (rgba[..., 3] > 250)
    count = int(mask.sum())
    if not count:
        raise ValueError("Color response selection found no valid fit pixels")
    error = rgba[mask, :3].astype(np.float64) / 255 - reference[mask].astype(np.float64) / 255
    return float(np.square(error).mean(1).sum()), count


def select_color_response(trials, reference_look, reference_exposure, *, tone_priority=False):
    if not trials or any(row["pixels"] <= 0 or not np.isfinite(row["error_sum"]) for row in trials):
        raise ValueError("Color response candidates require complete finite scores")
    scored = [
        {
            **row,
            "fit": {
                "mse": row["error_sum"] / row["pixels"],
                "psnr_db": min(
                    120.0, float(-10 * np.log10(max(row["error_sum"] / row["pixels"], 1e-12)))
                ),
                "pixels": row["pixels"],
                "frames": row["frames"],
            },
        }
        for row in trials
    ]
    pool = scored
    if tone_priority:
        for row in scored:
            row["tone_error"] = row["tone_sum"] / row["frames"]
        minimum = min(row["tone_error"] for row in scored)
        pool = [row for row in scored if row["tone_error"] <= minimum + 0.25]
    best = max(row["fit"]["psnr_db"] for row in pool)
    tied = [row for row in pool if row["fit"]["psnr_db"] >= best - 1e-4]
    chosen = min(
        tied,
        key=lambda row: (
            row["look"] != reference_look,
            abs(row["exposure"] - reference_exposure),
            row["look"],
            row["exposure"],
        ),
    )
    return {
        "look": chosen["look"],
        "exposure": chosen["exposure"],
        "fit": chosen["fit"],
        "reference_look": reference_look,
        "reference_exposure": reference_exposure,
        "trials": scored,
        "tone_priority": tone_priority,
        "policy": "Minimize fit luminance-quantile error and break near ties with PSNR."
        if tone_priority
        else "Select one global look and exposure by aggregate fit MSE. Apply target checks independently and exclude holdout frames.",
    }


def render_color_response(
    views,
    out,
    inputs,
    render,
    *,
    samples=64,
    max_size=1280,
    exposure_values=None,
    tone_priority=False,
    search_looks=True,
):
    import hashlib

    import bpy

    scene = bpy.context.scene
    original_look, original_exposure = scene.view_settings.look, scene.view_settings.exposure
    by_frame = {row["frame_id"]: row for row in inputs["frames"]}
    if (
        not by_frame
        or len(by_frame) != len(inputs["frames"])
        or not set(by_frame) <= {v["frame_id"] for v in views}
    ):
        raise ValueError("Fit frames must be present and unique for color response selection")
    values = exposure_values if exposure_values is not None else [original_exposure]
    if not values or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        or not -4 <= value <= 4
        for value in values
    ):
        raise ValueError("Color response exposure must be finite and between -4 and 4")
    exposures = sorted(set([*values, original_exposure]))
    photographic = [
        "None",
        "AgX - Very Low Contrast",
        "AgX - Low Contrast",
        "AgX - Medium Low Contrast",
        "AgX - Medium High Contrast",
        "AgX - High Contrast",
        "AgX - Very High Contrast",
    ]
    looks, unsupported = [original_look], []
    if tone_priority:
        photographic.append("AgX - Base Contrast")
    for look in photographic if search_looks else []:
        if look in looks:
            continue
        try:
            scene.view_settings.look = look
        except (TypeError, ValueError) as error:
            unsupported.append({"look": look, "reason": str(error)})
        else:
            looks.append(look)
    scene.view_settings.look = original_look
    trials = [
        {"look": look, "exposure": exposure, "error_sum": 0.0, "pixels": 0, "frames": 0}
        for look in looks
        for exposure in exposures
    ]
    rows, paths = {}, {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="sga-color-response-") as temporary:
            temporary = Path(temporary)
            for view in views:
                frame = view["frame_id"]
                if frame not in by_frame:
                    continue
                path = Path(by_frame[frame]["data"])
                if hashlib.sha256(path.read_bytes()).hexdigest() != by_frame[frame]["sha256"]:
                    raise ValueError("The color response fit input fingerprint has changed")
                with np.load(path, allow_pickle=False) as data:
                    reference, valid = data["rgb"], data["valid"]
                scene.view_settings.look, scene.view_settings.exposure = (
                    original_look,
                    original_exposure,
                )
                row = render([view], out / "physical", samples=samples, max_size=max_size)[0]
                rows[frame] = row
                for index, trial in enumerate(trials):
                    scene.view_settings.look, scene.view_settings.exposure = (
                        trial["look"],
                        trial["exposure"],
                    )
                    candidate = temporary / f"candidate_{index:03d}_frame_{frame}.png"
                    bpy.data.images["Render Result"].save_render(str(candidate), scene=scene)
                    rgba = read_render_png(candidate)
                    error, pixels = score_color_candidate(reference, valid, rgba)
                    if tone_priority:
                        mask = valid & (rgba[..., 3] > 250)
                        weights = np.array([0.2126, 0.7152, 0.0722])
                        photo = np.percentile(reference[mask] @ weights, [5, 50, 95])
                        rendered = np.percentile(rgba[mask, :3] @ weights, [5, 50, 95])
                        trial["tone_sum"] = trial.get("tone_sum", 0.0) + float(
                            np.abs(photo - rendered).mean()
                        )
                    trial["error_sum"] += error
                    trial["pixels"] += pixels
                    trial["frames"] += 1
                    paths[index, frame] = candidate
            selection = select_color_response(
                trials, original_look, original_exposure, tone_priority=tone_priority
            )
            index = next(
                i
                for i, trial in enumerate(trials)
                if (trial["look"], trial["exposure"]) == (selection["look"], selection["exposure"])
            )
            scene.view_settings.look, scene.view_settings.exposure = (
                selection["look"],
                selection["exposure"],
            )
            for frame, row in rows.items():
                destination = out / f"frame_{frame}.png"
                shutil.copyfile(paths[index, frame], destination)
                row.update(
                    render=str(destination),
                    render_settings={
                        **row["render_settings"],
                        "look": selection["look"],
                        "exposure": selection["exposure"],
                    },
                )
            remaining = [view for view in views if view["frame_id"] not in by_frame]
            if remaining:
                rows.update(
                    {
                        row["frame_id"]: row
                        for row in render(remaining, out, samples=samples, max_size=max_size)
                    }
                )
        selection["unsupported_looks"] = unsupported
        (out / "color_response_selection.json").write_text(
            json.dumps(selection, ensure_ascii=False, indent=2, allow_nan=False)
        )
        return [rows[view["frame_id"]] for view in views], selection
    except BaseException:
        scene.view_settings.look, scene.view_settings.exposure = original_look, original_exposure
        raise

"""Render independent calibrated Blender target masks and ray-cast observed depth samples."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scene_initialization.build_room_geometry import set_camera_intrinsics


def calibrated_camera(view):
    width, height = view["image_size"]
    intrinsic = np.asarray(view["K"])
    fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
    scene = bpy.context.scene
    data = bpy.data.cameras.new("calibrated")
    camera = bpy.data.objects.new("calibrated", data)
    scene.collection.objects.link(camera)
    set_camera_intrinsics(data, width, height, fx, fy, cx, cy)
    aspect = fx / fy
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = max(1, 1 / aspect), max(1, aspect)
    pose = Matrix(view["camera_to_world_cv_source_z_up"])
    camera.matrix_world = pose @ Matrix.Diagonal((1, -1, -1, 1))
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.camera = camera
    bpy.context.view_layer.update()
    for point in ((0.3, -0.2, 1), (-0.4, 0.5, 2), (0, 0, 1)):
        projected = world_to_camera_view(scene, camera, pose @ Vector(point))
        actual = np.array([projected.x * width, (1 - projected.y) * height])
        expected = np.array([fx * point[0] / point[2] + cx, fy * point[1] / point[2] + cy])
        if np.linalg.norm(actual - expected) > 0.01:
            raise ValueError("Calibrated projection differs by more than 0.01 pixels")
    return camera


def render_placement(spec):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=spec["model"])
    matrix = Matrix(spec["matrix_world_z_up"])
    z_to_glb = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    for obj in objects:
        obj.matrix_world = matrix @ z_to_glb @ obj.matrix_world
    bpy.context.view_layer.update()
    vertices, faces = [], []
    for obj in objects:
        obj.data.calc_loop_triangles()
        offset = len(vertices)
        vertices.extend([obj.matrix_world @ vertex.co for vertex in obj.data.vertices])
        faces.extend(
            [tuple(offset + i for i in triangle.vertices) for triangle in obj.data.loop_triangles]
        )
    tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples = "CPU", 1
    scene.render.film_transparent = True
    scene.render.image_settings.file_format, scene.render.image_settings.color_mode = "PNG", "RGBA"
    scene.view_settings.view_transform = "Standard"
    material = bpy.data.materials.new("placement_only")
    material.use_nodes = True
    material.node_tree.nodes.clear()
    emission = material.node_tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (1, 1, 1, 1)
    output_node = material.node_tree.nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(emission.outputs[0], output_node.inputs[0])
    scene.view_layers[0].material_override = material
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    for view in spec["views"]:
        calibrated_camera(view)
        frame = view["frame_id"]
        scene.render.filepath = str(output / f"{frame}_mask.png")
        bpy.ops.render.render(write_still=True)
        pose = np.asarray(view["camera_to_world_cv_source_z_up"])
        inverse = np.linalg.inv(pose)
        intrinsic = np.asarray(view["K"])
        evidence = np.load(view["pixel_evidence"])
        pixels = evidence["pixels"]
        hits = []
        origin = Vector(pose[:3, 3])
        for x, y in pixels:
            ray = np.linalg.solve(intrinsic, np.array([x + 0.5, y + 0.5, 1.0]))
            direction = Vector(pose[:3, :3] @ ray).normalized()
            hit, _, _, _ = tree.ray_cast(origin, direction)
            hits.append(float((inverse @ np.r_[hit, 1])[2]) if hit is not None else np.nan)
        np.savez_compressed(
            output / f"{frame}_rays.npz",
            pixels=pixels,
            model_depth=np.asarray(hits),
            measured_depth=evidence["measured_depth"],
        )


if __name__ == "__main__":
    render_placement(json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text()))

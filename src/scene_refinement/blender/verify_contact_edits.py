"""Rebuild the contact recipe and independently read back the translated Blender scene."""

import json
import runpy
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scene_refinement.blender.inspect_completion import (
    baseline_snapshot,
    compare_existing,
    render_views,
    restore_baseline_world,
    scene_metadata,
)


def main():
    request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    job = Path(request["job"])
    source = Path(request["blend"])
    offsets = request["offsets"]
    bpy.ops.wm.open_mainfile(filepath=str(source))
    bpy.context.scene.frame_set(0)
    original, actions = baseline_snapshot(indexed_materials=True)
    meta = scene_metadata()
    world = bpy.context.scene.world.name if bpy.context.scene.world else None
    layout_ids = set(request["layout_ids"])
    for obj in bpy.context.scene.objects:
        root = obj
        while root is not None:
            identity = root.get("room_id") or root.name
            if identity in layout_ids:
                break
            root = root.parent
        if root is None or identity not in offsets:
            continue
        delta = np.asarray(offsets[identity])
        matrix = np.asarray(meta[obj.name]["matrix"])
        matrix[:3, 3] += delta
        meta[obj.name]["matrix"] = matrix.tolist()
        if obj.name in original:
            vertices, triangles, materials, slots = original[obj.name]
            original[obj.name] = (vertices + delta, triangles, materials, slots)
    if request["frames"]:
        render_views(job, "before", request["frames"])
    bpy.ops.wm.read_factory_settings(use_empty=False)
    restore_baseline_world(source, world)
    bpy.context.preferences.view.language = "en_US"
    bpy.context.preferences.view.use_translate_new_dataname = False
    bpy.context.preferences.filepaths.save_version = 0
    room = Path(request["room"])
    sys.argv = ["Room.py", "--", request["observations"], str(room), str(job / "Room.glb")]
    runpy.run_path(str(room / "Room.py"), run_name="room_py_exec")
    path = job / "Room.blend"
    bpy.ops.wm.open_mainfile(filepath=str(path))
    bpy.context.scene.frame_set(0)
    after, current_actions = baseline_snapshot(indexed_materials=True)
    new_meta = scene_metadata()
    if set(meta) != set(new_meta) or set(original) != set(after):
        raise ValueError("Contact correction changed the scene inventory")
    compare_existing(original, after, actions, current_actions, meta, new_meta)
    if request["frames"]:
        render_views(job, "after", request["frames"])
    (job / "verified.json").write_text(
        json.dumps(
            {
                "meshes": len(original),
                "animation_actions": len(actions),
                "scene_nodes": len(meta) - 1,
            }
        )
    )


if __name__ == "__main__":
    main()

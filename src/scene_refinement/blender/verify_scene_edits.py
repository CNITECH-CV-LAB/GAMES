"""Verify the rebuilt architectural shell and protected inventory."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
from pathlib import Path


# Read the literal without executing edited room code inside the verifier.
def literal(path: Path, name: str, default=None):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return default


# Inspect the exported blend independently against the supplied baseline.
# Partition walls in world Z-up metres and cast rays in the actual mesh coordinates.
# Check both openings and solid regions, floor, ceiling and fixtures without mutating the blend.
def inspect_blend(room: Path, preview: Path, baseline: dict) -> dict:
    import bpy
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon

    shell = literal(room / "Room.py", "SHELL")
    if not isinstance(shell, dict) or not shell.get("walls"):
        raise ValueError("Room.py lacks a readable SHELL/walls definition")
    findings, rays = [], []

    def issue(obj, code, detail, position=None):
        findings.append(
            {"object": obj, "code": code, "detail": detail, "position_world_m": position}
        )

    def wall_hit(obj, point, normal, reach):
        inv = obj.matrix_world.inverted()
        a, b = inv @ (point - normal * reach), inv @ (point + normal * reach)
        delta = b - a
        return obj.ray_cast(a, delta.normalized(), distance=delta.length)[0]

    fz, cz = float(shell["floor_z"]), float(shell["ceiling_z"])
    if not cz > fz:
        raise ValueError("ceiling_z must be greater than floor_z")
    margin = float(literal(room / "Room.py", "CUT_MARGIN", 1.04))
    for name, w in shell["walls"].items():
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH" or not obj.data.polygons:
            issue(name, "missing_wall", "Missing or empty wall mesh")
            continue
        start = Vector((*w["start"], 0.0))
        end = Vector((*w["end"], 0.0))
        direction = end - start
        length = direction.length
        if length < 1e-6:
            issue(name, "invalid_wall", "Zero-length wall")
            continue
        direction.normalize()
        normal = Vector((-direction.y, direction.x, 0))
        points = [obj.matrix_world @ v.co for v in obj.data.vertices]
        if not points or any(not all(math.isfinite(v) for v in p) for p in points):
            issue(name, "invalid_mesh", "Missing or non-finite wall vertices")
            continue
        actual_u = [
            min((v - start).dot(direction) for v in points),
            max((v - start).dot(direction) for v in points),
        ]
        actual_z = [min(v.z for v in points), max(v.z for v in points)]
        normal_span = max(v.dot(normal) for v in points) - min(v.dot(normal) for v in points)
        if normal_span > max(float(w.get("thickness", 0.1)), 0.1) + 0.025:
            issue(
                name,
                "wall_thickness_expanded",
                f"Unexpected wall thickness along its normal: {normal_span:.4f} m",
            )
        if (
            max(
                abs(actual_u[0]),
                abs(actual_u[1] - length),
                abs(actual_z[0] - fz),
                abs(actual_z[1] - cz),
            )
            > 0.02
        ):
            issue(
                name,
                "wall_bounds_changed",
                f"Expected wall extent [0,{length:.4f}] and height [{fz},{cz}], got {actual_u}, {actual_z}",
            )
        openings = []
        for oid, op in shell.get("openings", {}).items():
            if op.get("wall") != name or op.get("type") not in {"door", "window", "opening"}:
                continue
            width, height = float(op["width"]), float(op["height"])
            centre_z = fz + float(op["sill"]) + height / 2
            m = margin  # Use the same CUT_MARGIN as the opening cutter.
            if width <= 0 or height <= 0:
                issue(oid, "invalid_opening", "Opening width and height must be positive")
                continue
            openings.append(
                (
                    oid,
                    float(op["offset"]) - width * m / 2,
                    float(op["offset"]) + width * m / 2,
                    centre_z - height * m / 2,
                    centre_z + height * m / 2,
                )
            )
        u_edges, z_edges = {0.0, length}, {fz, cz}
        for _, lo, hi, bottom, top in openings:
            u_edges.update(v for v in [lo, hi] if 0 < v < length)
            z_edges.update(v for v in [bottom, top] if fz < v < cz)

        # Interior 3x3 samples cover piers and headers without touching Boolean edges.
        def samples(edges):
            ordered = sorted(edges)
            return [
                a + (b - a) * fraction
                for a, b in zip(ordered, ordered[1:])
                if b - a > 0.002
                for fraction in (0.1, 0.5, 0.9)
            ]

        reach = max(float(w.get("thickness", 0.1)) + 0.1, 0.3)
        for u in samples(u_edges):
            for z in samples(z_edges):
                opening = next(
                    (
                        oid
                        for oid, lo, hi, bottom, top in openings
                        if lo < u < hi and bottom < z < top
                    ),
                    None,
                )
                point = start + direction * u
                point.z = z
                hit = wall_hit(obj, point, normal, reach)
                expected = opening is None
                rays.append(
                    {
                        "object": name,
                        "position_world_m": list(point),
                        "expected_wall": expected,
                        "hit": bool(hit),
                    }
                )
                if bool(hit) != expected:
                    issue(
                        name,
                        "opening_blocked" if opening else "wall_missing_outside_opening",
                        f"Opening {opening} must be clear"
                        if opening
                        else "The wall must be solid outside the opening",
                        list(point),
                    )
    # An edit cannot evade the checks by deleting the original walls.
    for oid, op in shell.get("openings", {}).items():
        if op.get("wall") not in shell["walls"]:
            issue(oid, "unknown_wall", f"Missing attachment wall: {op.get('wall')}")
    for name in baseline.get("wall_ids", []):
        if name not in shell["walls"]:
            issue(name, "original_wall_removed", "Original wall ID was removed")
    # Triangulate the declared floor to avoid testing outside the room.
    floor = shell.get("floor") or {}
    surface_points = []
    verts = [Vector(v) for v in floor.get("verts", [])]
    for face in floor.get("faces", []):
        loop = [verts[i] for i in face]
        for triangle in tessellate_polygon([loop]):
            # Blender versions return either polygon indices or vectors.
            triangle = [loop[i] for i in triangle] if isinstance(triangle[0], int) else triangle
            surface_points.append(sum(triangle, Vector()) / 3)
    if not surface_points:
        issue("Floor0", "missing_floor_definition", "SHELL.floor has no verifiable face")
    for name, ceiling in [("Floor0", False), ("Ceiling0", True)]:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH" or not obj.data.polygons:
            issue(name, "missing_surface", "Missing floor or ceiling mesh")
            continue
        for p in surface_points:
            # Skip near-wall ceiling samples over low window recesses.
            if ceiling and any(
                abs(
                    (p - Vector((*w["start"], 0))).dot(
                        Vector(
                            (-(w["end"][1] - w["start"][1]), w["end"][0] - w["start"][0], 0)
                        ).normalized()
                    )
                )
                < max(float(w.get("thickness", 0.1)) / 2 + 0.025, 0.025)
                for w in shell["walls"].values()
            ):
                continue
            target = Vector((p.x, p.y, cz if ceiling else p.z))
            if not wall_hit(obj, target, Vector((0, 0, 1)), 0.025):
                issue(
                    name,
                    "surface_missing_at_expected_height",
                    "No mesh surface near the declared height",
                    list(target),
                )
    # Check the actual asset and camera inventory in addition to the declared boxes.
    handles = {
        o.get("room_id"): o for o in bpy.data.objects if o.type == "EMPTY" and o.get("room_id")
    }
    for rid in baseline.get("asset_ids", []):
        if rid not in handles:
            issue(rid, "missing_existing_asset", "Missing original asset handle")
    for rid, obj in handles.items():
        if rid in baseline.get("asset_ids", []):
            continue
        meshes = [p for p in obj.children_recursive if p.type == "MESH" and p.data.polygons]
        attachment = obj.get("attached_to")
        if not meshes or attachment not in shell["walls"]:
            issue(
                rid,
                "invalid_background_group",
                "Added assembly requires geometry and a valid wall attachment",
            )
    for oid, op in shell.get("openings", {}).items():
        if op.get("type") not in {"door", "window"}:
            continue
        found = False
        w = shell["walls"].get(op.get("wall"))
        if not w:
            continue
        start = Vector((*w["start"], 0))
        direction = Vector((*w["end"], 0)) - start
        direction.normalize()
        for obj in handles.values():
            if obj.get("category") != op["type"]:
                continue
            attachment = obj.get("attached_to")
            # An original assembly can be bound by opening ID even without an explicit wall attachment.
            if attachment != op["wall"] and not (
                attachment is None
                and obj.get("room_id") in baseline.get("asset_ids", [])
                and obj.get("room_id") == oid
            ):
                continue
            meshes = [m for m in obj.children_recursive if m.type == "MESH" and m.data.polygons]
            vertices = [m.matrix_world @ v.co for m in meshes for v in m.data.vertices]
            if vertices:
                lo = min((p - start).dot(direction) for p in vertices)
                hi = max((p - start).dot(direction) for p in vertices)
                if lo - 0.02 <= op["offset"] <= hi + 0.02:
                    found = True
                    break
        if not found:
            issue(
                oid,
                "missing_opening_assembly",
                "No matching door or window assembly at the opening and attachment wall",
            )
    layout = json.loads((preview / "room_layout.json").read_text())
    if layout.get("cameras") != baseline.get("cameras"):
        issue(
            "cameras", "capture_cameras_changed", "Capture cameras differ from the session baseline"
        )
    expected_cameras = {row["name"]: row for row in baseline.get("cameras", [])}
    actual_cameras = {obj.name: obj for obj in bpy.data.objects if obj.type == "CAMERA"}
    if set(expected_cameras) != set(actual_cameras):
        issue("cameras", "actual_camera_inventory_changed", "Blender camera inventory changed")
    for name, expected in expected_cameras.items():
        obj = actual_cameras.get(name)
        if obj is None:
            continue
        matrix = obj.matrix_world
        for key, actual in [
            ("position", matrix.translation),
            ("forward", -matrix.to_3x3().col[2].normalized()),
            ("up", matrix.to_3x3().col[1].normalized()),
        ]:
            if max(abs(float(actual[i]) - expected[key][i]) for i in range(3)) > 0.0002:
                issue(name, "actual_camera_pose_changed", f"Camera {key} changed")
        if abs(obj.data.lens - expected["lens_mm"]) > 0.002:
            issue(name, "actual_camera_lens_changed", "Camera focal length changed")
    if any(obj.type == "LIGHT" for obj in bpy.data.objects):
        issue(
            "lights", "unexpected_light", "A Blender light was added during background refinement"
        )
    return {
        "pass": not findings,
        "findings": findings,
        "wall_ray_count": len(rays),
        "wall_rays": rays,
    }


# The host reports findings; the worker only reads the supplied blend.
# Exit after flushing the report to avoid hangs in audio subsystem teardown.
def inventory(blend: Path, target: Path) -> None:
    """Read actual transforms, articulated mesh poses and material slots from a saved blend."""
    import sys

    import bpy

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scene_initialization.export_editable_room import _owned_meshes, _record_meshes

    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene = bpy.context.scene
    result = {}
    for frame in (0, scene.frame_end):
        scene.frame_set(frame)
        for obj in bpy.data.objects:
            oid = obj.get("room_id")
            if not oid or obj.type != "EMPTY":
                continue
            meshes = _owned_meshes(obj)
            record = result.setdefault(
                str(oid),
                {
                    "handle": obj.name,
                    "matrix_world": [list(r) for r in obj.matrix_world],
                    "frames": {},
                    "material_slots": [],
                },
            )
            record["frames"][str(frame)] = _record_meshes(meshes)
            if frame == 0:
                record["material_slots"] = sorted(
                    [slot.material.name if slot.material else "" for slot in mesh.material_slots]
                    for mesh in meshes
                )
    target.write_text(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", nargs=2, type=Path)
    parser.add_argument("--room", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    arguments = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(arguments)
    if args.inventory:
        inventory(*args.inventory)
        sys.stdout.flush()
        os._exit(0)
    if not args.room or not args.baseline:
        parser.error("--room and --baseline are required")
    if args.worker:
        import bpy

        try:
            bpy.ops.wm.open_mainfile(filepath=str(args.room.parent / "room_preview/Room.blend"))
            report = inspect_blend(
                args.room, args.room.parent / "room_preview", json.loads(args.baseline.read_text())
            )
        except Exception as exc:
            report = {
                "pass": False,
                "findings": [
                    {
                        "object": "background",
                        "code": "worker_error",
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                ],
            }
        (args.room.parent / "background_validation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )
        print(json.dumps(report, ensure_ascii=False), flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0 if report["pass"] else 2)
    parser.error("--worker or --inventory is required")


if __name__ == "__main__":
    raise SystemExit(main())

"""Rebuild editable sources in an isolated room and verify each Blender export."""

import ast
import json
import subprocess
from pathlib import Path

import numpy as np

from utils.store_artifacts import write_stage_record as write_json


def read_shell(room: Path) -> dict:
    """Read the editable shell literal without executing the room recipe."""
    for node in ast.parse((room / "Room.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SHELL" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("Room.py has no editable SHELL")


def room_export_boundary(tree: ast.Module) -> tuple[ast.FunctionDef, ast.Expr]:
    """Locate the single direct scene export in a standalone editable room recipe."""
    mains = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    ]
    if len(mains) != 1:
        raise ValueError("Expected one room main function")
    main = mains[0]
    exports = [
        node
        for node in main.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "export_glb"
        and isinstance(node.value.func.value, ast.Name)
    ]
    if len(exports) != 1:
        raise ValueError("Expected one direct room export")
    return main, exports[0]


def english_blender_command(arguments):
    command = list(arguments)
    position = command.index("--python")
    setup = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r}); "
        "import bpy; view=bpy.context.preferences.view; view.language='en_US'; "
        "view.use_translate_interface=False; view.use_translate_tooltips=False; "
        "view.use_translate_new_dataname=False"
    )
    command[position:position] = ["--python-expr", setup]
    return command


def compile_room(
    room: Path, preview: Path, *, blender: str | None = None, assets: Path | None = None
) -> Path:
    preview.mkdir(exist_ok=True)
    output = preview / "Room.glb"
    for name in ("build_room.py", "Room.glb", "Room.blend", "room_layout.json"):
        (preview / name).unlink(missing_ok=True)
    settings = json.loads((room.parent / "job.json").read_text())
    cmd = [
        blender or settings["blender"],
        "-b",
        "-noaudio",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(room / "Room.py"),
        "--python-expr",
        "import sys,os;sys.stdout.flush();sys.stderr.flush();os._exit(0)",
        "--",
        str(room.parent / "capture"),
        str(assets if assets is not None else render_assets(room)),
        str(output),
    ]
    with (preview / "build.log").open("w") as log:
        p = subprocess.run(
            english_blender_command(cmd),
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
    if p.returncode or not all(
        (preview / n).is_file()
        for n in ("Room.glb", "Room.blend", "room_layout.json", "build_room.py")
    ):
        raise RuntimeError(f"Room build failed. See {preview / 'build.log'}")
    if (preview / "build_room.py").read_bytes() != (room / "Room.py").read_bytes():
        raise RuntimeError("Room build and editable source differ")
    return output


def read_inventory(blend: Path, output: Path, blender: str) -> dict:
    """Read back an independent Blender inventory, including poses of animated meshes."""
    output.unlink(missing_ok=True)
    script = Path(__file__).parents[1] / "blender/verify_scene_edits.py"
    cmd = [
        blender,
        "-b",
        "-noaudio",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--",
        "--inventory",
        str(blend),
        str(output),
    ]
    with output.with_suffix(".log").open("w") as log:
        subprocess.run(
            english_blender_command(cmd),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=600,
        )
    return json.loads(output.read_text())


def render_assets(room: Path) -> Path:
    """Materialize changed procedural recipes in a private cache before compiling or rendering."""
    from utils.store_artifacts import file_sha256

    job = json.loads((room.parent / "job.json").read_text())
    initial = Path(job["source_room"]) if "source_room" in job else room
    manifest = json.loads((room / "manifest.json").read_text())
    cache = room.parent / "compiled_assets"
    changed = False
    for asset in manifest["assets"]:
        relative = Path(asset["glb"])
        if relative.is_absolute() or not (room / relative).resolve().is_relative_to(room):
            raise ValueError(f"Model escaped its room: {relative}")
        asset["glb"] = str(room / relative)
        source = relative.parent / "object.py"
        if asset["source"] != "procedural" or file_sha256(room / source) == file_sha256(
            initial / source
        ):
            continue
        cache.mkdir(exist_ok=True)
        signature = file_sha256(room / source)
        model = cache / (relative.stem + "-" + signature + ".glb")
        if not model.exists():
            tmp = model.with_suffix(".building.glb")
            tmp.unlink(missing_ok=True)
            cmd = [
                job["blender"],
                "-b",
                "-noaudio",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(room / source),
                "--python-expr",
                "import os,sys;sys.stdout.flush();os._exit(0)",
                "--",
                str((room / source).parent / "textures"),
                str(tmp),
            ]
            with (cache / "build.log").open("w") as log:
                subprocess.run(
                    english_blender_command(cmd),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=300,
                )
            with tmp.open("rb") as stream:
                if stream.read(4) != b"glTF":
                    raise ValueError(f"Invalid compiled asset: {relative.stem}")
            tmp.replace(model)
        changed = True
        asset["glb"] = str(model)
    if changed:
        (cache / "manifest.json").write_text(json.dumps(manifest))
        return cache
    return room


def placement_findings(layout: dict, prior: dict, ids: set) -> list:
    """Measure each protected asset against the original assembly with the repaired floor."""
    objects = {o["id"]: o for o in layout["objects"]}
    original = {o["id"]: o for o in prior["objects"]}
    findings = []
    for oid in sorted(ids):
        if oid not in original:
            raise ValueError(f"Missing reference placement for {oid}")
        if oid not in objects:
            findings.append(
                {
                    "object": oid,
                    "code": "missing_asset",
                    "detail": "Asset missing from rebuilt layout",
                }
            )
            continue
        a, b = objects[oid], original[oid]
        for key in ("rests_on", "attached_to", "source_glb"):
            if a.get(key) != b.get(key):
                findings.append(
                    {
                        "object": oid,
                        "code": "asset_binding_changed",
                        "detail": f"{key}: expected {b.get(key)}, found {a.get(key)}",
                    }
                )
        for key in ("bbox_min", "bbox_max"):
            if not np.allclose(a[key], b[key], atol=0.0002, rtol=0):
                delta = (np.asarray(a[key]) - b[key]).round(5).tolist()
                findings.append(
                    {
                        "object": oid,
                        "code": "asset_placement_changed",
                        "detail": f"{key} offset XYZ (m): {delta}. Preserve original placement, grounding and support binding. Remove edits that reposition existing assets.",
                    }
                )
                break
    return findings


def verify_assets(layout: dict, prior: dict, ids: set) -> None:
    findings = placement_findings(layout, prior, ids)
    if findings:
        raise ValueError("; ".join(f"{f['object']}: {f['detail']}" for f in findings))


def verify_geometry(before: dict, after: dict, ids: set, *, compare_materials: bool) -> None:
    """Compare each sampled pose in world metres and optionally its material slots."""
    from scene_initialization.export_editable_room import _geometry_error

    for oid in ids:
        a, b = before[oid], after[oid]
        for frame, meshes in a["frames"].items():
            if _geometry_error(b["frames"][frame], meshes) > 0.0002:
                raise ValueError(f"{oid}: rendered mesh or articulation changed at frame {frame}")
        if compare_materials and a["material_slots"] != b["material_slots"]:
            raise ValueError(f"{oid}: changed material assignments")


def grounding_reference(initial: Path, edited: Path, work: Path, blender: str):
    """Replay only the edited floor through the unmodified assembler to predict legitimate motion."""

    original, candidate = read_shell(initial), read_shell(edited)
    fields = ("floor", "floor_z", "ground_furniture")
    if all(original.get(k) == candidate.get(k) for k in fields):
        return None
    for key in fields:
        if key in candidate:
            original[key] = candidate[key]
        else:
            original.pop(key, None)
    src = (initial / "Room.py").read_text()
    assignment = next(
        node
        for node in ast.parse(src).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SHELL" for t in node.targets)
    )
    lines = src.splitlines(keepends=True)
    lines[assignment.lineno - 1 : assignment.end_lineno] = [f"SHELL = {original!r}\n"]
    reference = work / "grounding_reference"
    reference.mkdir(exist_ok=True)
    (reference / "Room.py").write_text("".join(lines))
    preview = reference / "preview"
    compile_room(reference, preview, blender=blender, assets=initial)
    return (
        json.loads((preview / "room_layout.json").read_text()),
        read_inventory(preview / "Room.blend", reference / "geometry.json", blender),
    )


def read_exported_bindings(path: Path) -> dict:
    """Read the emitted parent links, articulation and animation samples across the shell bake."""
    import struct

    with path.open("rb") as stream:
        magic, version, length, size, kind = struct.unpack("<4s4I", stream.read(20))
        if magic != b"glTF" or version != 2 or length != path.stat().st_size or kind != 0x4E4F534A:
            raise ValueError(f"Invalid GLB: {path}")
        document = json.loads(stream.read(size))
        binary_size, kind = struct.unpack("<2I", stream.read(8))
        binary_start = stream.tell()
        if kind != 0x004E4942 or binary_start + binary_size != length:
            raise ValueError("Invalid room binary chunk")
        nodes = document["nodes"]
        parents = {child: node["name"] for node in nodes for child in node.get("children", [])}
        bindings = {}
        for i, node in enumerate(nodes):
            props = node.get("extras", {})
            if "room_id" in props or "articulation_type" in props:
                bindings[node["name"]] = (parents.get(i), props)

        def samples(index):
            accessor = document["accessors"][index]
            view = document["bufferViews"][accessor["bufferView"]]
            size = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[accessor["type"]] * 4
            if accessor["componentType"] != 5126 or view.get("byteStride", size) != size:
                raise ValueError("Unexpected layout of exported Blender animation")
            count = accessor["count"]
            offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            if offset + size * count > binary_size:
                raise ValueError("Animation samples exceed the room binary")
            stream.seek(binary_start + offset)
            return np.frombuffer(stream.read(size * count), dtype="<f4").reshape(count, size // 4)

        tracks = {}
        for anim in document.get("animations", []):
            for channel in anim["channels"]:
                target = channel["target"]
                sampler = anim["samplers"][channel["sampler"]]
                key = (
                    anim["name"],
                    nodes[target["node"]]["name"],
                    target["path"],
                    sampler.get("interpolation", "LINEAR"),
                )
                if key in tracks:
                    raise ValueError(f"Duplicate animation channel: {key}")
                tracks[key] = (samples(sampler["input"]), samples(sampler["output"]))
        materials = {}
        for node in nodes:
            if "mesh" not in node or node["name"].startswith(("Wall", "Floor", "Ceiling")):
                continue
            mesh = document["meshes"][node["mesh"]]
            materials[node["name"]] = [
                document["materials"][prim["material"]]["name"] if "material" in prim else None
                for prim in mesh["primitives"]
            ]
        return {
            "object_bindings": bindings,
            "animation_tracks": tracks,
            "asset_materials": materials,
        }


def verify_exported_bindings(original: Path, baked: Path) -> None:
    """Verify identical bindings, material slots, channel identities and evaluated glTF tracks."""
    verify_binding_records(read_exported_bindings(original), read_exported_bindings(baked))


def verify_binding_records(before: dict, after: dict) -> None:
    """Compare named material slots, parent bindings and evaluated glTF animation channels."""
    for key in ("object_bindings", "asset_materials"):
        if before[key] != after[key]:
            raise ValueError(f"Baking changed {key}")
    a, b = before["animation_tracks"], after["animation_tracks"]
    if a.keys() != b.keys():
        raise ValueError("Baking changed animation channels")
    for key, (time, values) in a.items():
        timestamp, result = b[key]
        # Blender re-evaluates float32 transforms after reloading the saved blend.
        if (
            not np.array_equal(time, timestamp)
            or values.shape != result.shape
            or not np.allclose(values, result, rtol=0, atol=1e-6)
        ):
            raise ValueError(f"Baking changed animation samples for {key}")


def export_refined_room(
    room,
    stage,
    candidate,
    blender,
    observations,
    ids,
    rows,
    commits,
    *,
    previous_blend=None,
):
    """Build the editable room, bake its GLB, then verify bindings and world meshes by readback."""
    from scipy.spatial import cKDTree

    from utils.store_artifacts import file_sha256

    from .render_observations import extract_object_geometry

    out = stage / "build"
    out.mkdir()
    cmd = [
        blender,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(room / "Room.py"),
        "--python-expr",
        "import os,sys;sys.stdout.flush();os._exit(0)",
        "--",
        str(observations),
        str(room),
        str(out / "Room.glb"),
    ]
    with (stage / "build.log").open("w") as log:
        subprocess.run(
            english_blender_command(cmd),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=900,
        )
    if (out / "build_room.py").read_bytes() != (room / "Room.py").read_bytes():
        raise ValueError("Compiled room differs from committed sources")
    (out / "Room.blend").rename(candidate / "room.blend")
    bake = stage / "bake.json"
    write_json(
        bake,
        {
            "bake": str(candidate / "room.glb"),
            "blend": str(candidate / "room.blend"),
        },
    )
    script = Path(__file__).parents[1] / "blender/inspect_object_geometry.py"
    cmd = [
        blender,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--python-expr",
        "import os,sys;sys.stdout.flush();os._exit(0)",
        "--",
        str(bake),
    ]
    with (stage / "bake.log").open("w") as log:
        subprocess.run(
            english_blender_command(cmd),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1800,
        )
    verify_exported_bindings(out / "Room.glb", candidate / "room.glb")
    for kind in ("blend", "glb"):
        extract_object_geometry(
            blender,
            stage / kind,
            ids,
            **{kind: str(candidate / ("room." + kind))},
        )
    receipts = {r["id"]: r for r in rows}
    retained = [oid for oid in ids if oid not in receipts] if previous_blend else []
    if retained:
        extract_object_geometry(blender, stage / "previous", retained, blend=str(previous_blend))
    for oid in ids:
        first = np.load(stage / "blend" / f"{oid}.npz")["vertices"]
        receipt = receipts.get(oid, {})
        saved = stage / "previous" / f"{oid}.npz" if oid in retained else None
        if "world_sha256" in receipt:
            saved = commits / receipt["name"] / "world.npz"
            if file_sha256(saved) != receipt["world_sha256"]:
                raise ValueError(f"Verified object geometry changed: {oid}")
        if saved is not None:
            with np.load(saved, allow_pickle=False) as exported:
                verified = exported["vertices"]
            if (
                max(
                    cKDTree(first).query(verified)[0].max(),
                    cKDTree(verified).query(first)[0].max(),
                )
                > 1e-5
            ):
                raise ValueError(f"Merged room differs from the verified object: {oid}")
        second = np.load(stage / "glb" / f"{oid}.npz")["vertices"]
        if (
            max(
                cKDTree(first).query(second)[0].max(),
                cKDTree(second).query(first)[0].max(),
            )
            > 1e-5
        ):
            raise ValueError(f"GLB readback moved or lost geometry: {oid}")
    layout = json.loads((out / "room_layout.json").read_text())
    inv = read_inventory(candidate / "room.blend", stage / "inventory.json", blender)
    for entry in layout["objects"]:
        if entry["id"] in inv:
            item = inv[entry["id"]]
            entry.update(
                matrix_world=item["matrix_world"],
                handle=item["handle"],
                parent_id=entry.get("rests_on") or entry.get("attached_to"),
                relation="supported"
                if entry.get("rests_on")
                else "attached"
                if entry.get("attached_to")
                else None,
            )
    write_json(candidate / "scene_layout.json", layout)

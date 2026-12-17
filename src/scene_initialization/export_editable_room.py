"""Export the final Blender placements and independent asset recipes for hierarchical refinement."""

import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import tokenize
from pathlib import Path

GEOMETRY_TOLERANCE_M = 0.002
ROOM_TEMPLATE = Path(__file__).with_name("Room.py.in")

STATIC_SCRIPT = '''"""Build an editable static asset from its canonical local mesh."""
from pathlib import Path
import sys
import bpy

DIRECTORY = Path(__file__).resolve().parent
SOURCE = DIRECTORY / "__ID__.glb"

def build(out_glb=DIRECTORY / "__ID___built.glb"):
    """Re-export the editable source mesh to a separate GLB, preserving its node metadata."""
    output = Path(out_glb)
    if output.resolve() == SOURCE.resolve():
        raise ValueError("The output must differ from the editable source mesh")
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE))
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=str(output), export_format="GLB", use_selection=True, export_extras=True)
    return output

if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) > 1:
        build(args[1])
    else:
        build()
'''


def _shell_literal(shell: dict) -> str:
    """Keep double-quoted editable keys and replace JSON constants outside string literals."""
    constants = {"true": "True", "false": "False", "null": "None"}
    tokens = tokenize.generate_tokens(io.StringIO(json.dumps(shell, indent=2)).readline)
    return tokenize.untokenize(
        token._replace(string=constants.get(token.string, token.string))
        if token.type == tokenize.NAME
        else token
        for token in tokens
    )


def room_source(shell: dict) -> str:
    """Embed the shared Blender geometry and this scene's measured layout in a portable script."""
    geometry = Path(__file__).with_name("build_room_geometry.py").read_text()
    return (
        ROOM_TEMPLATE.read_text()
        .replace("# __ROOM_GEOMETRY__", geometry)
        .replace("__ROOM_DEFINITION__", _shell_literal(shell))
    )


def write_mesh_recipe(folder: Path, name: str, category: str) -> None:
    """Write the static recipe alongside its sole editable source mesh."""
    (folder / "object.py").write_text(STATIC_SCRIPT.replace("__ID__", name))
    (folder / "object.md").write_text(
        f"# {name}\n\nCategory: {category}. Editable mesh: `{name}.glb`.\n\n"
        "Run `blender -b --python-exit-code 1 -P object.py` in this directory to write "
        f"`{name}_built.glb`. To choose a destination, use "
        "`blender -b --python-exit-code 1 -P object.py -- textures /path/to/output.glb`. "
        "The texture argument is reserved for the common object recipe interface.\n"
    )


def procedural_guide(notes: str) -> str:
    """Keep the asset-specific modeling notes and document the distributed recipe."""
    sections = re.split(r"(?m)(?=^## )", notes.strip())
    blocks = [sections[0].strip()]
    for section in sections[1:]:
        heading = section.splitlines()[0].strip().lower()
        if heading == "## rebuild" or heading.startswith(("## verification", "## preview")):
            continue
        # A generated job can describe private helper scripts which are inlined in object.py.
        paragraphs = []
        for paragraph in section.strip().split("\n\n"):
            sentences = re.split(r"(?<=[.!?]) +", paragraph)
            kept = [
                line
                for line in sentences
                if not re.search(
                    r"\b(?!object\.py\b)[\w-]+\.py\b|/snap/blender/|\bpreviews?/preview_",
                    line,
                )
            ]
            if kept:
                paragraphs.append(" ".join(kept))
        if len(paragraphs) > 1:
            blocks.append("\n\n".join(paragraphs))
    blocks.insert(
        1,
        "## Rebuild\n\nEdit the local `object.py` and its textures. From this "
        "directory run `blender -b --python-exit-code 1 -P object.py -- textures "
        "/path/to/output.glb`. Inspect the result before replacing the indexed model.",
    )
    return "\n\n".join(blocks) + "\n"


def write_room_guide(room: Path, manifest: dict) -> None:
    """Describe the editable shell, indexed object sources and rebuild command for this room."""
    rows = []
    for asset in manifest["assets"]:
        kind = "Procedural" if asset["source"] == "procedural" else "Static"
        rows.append(
            f"| `{asset['object']}` | {asset['category']} | **{kind}** | `{asset['maps_to_prim']}` |"
        )
    inventory = "\n".join(rows)
    guide = f"""# Room definition — {manifest["scene"]}

This directory holds the editable definition of the room and its indexed object models.
Room and object placement use Blender Z-up coordinates in metres.

## Layout

- `Room.py` builds the room from its embedded `SHELL`, which defines the walls, openings
  and object boxes.
- `manifest.json` maps each semantic asset name (`object`) to its scene graph and
  `SHELL.objects` key (`maps_to_prim`) and its room-relative model path (`glb`).
- `Objects/Procedural/<name>/` contains the build recipe `object.py`, the modeling notes
  `object.md`, the indexed GLB and any local textures used by the recipe.
- `Objects/Static/<name>/` contains the source mesh `<name>.glb`, its `object.py` and `object.md`.

## Editing the scene

Edit a working copy. To change the room or an object's placement, edit `SHELL` in `Room.py`:

- `walls`: `start` and `end` are endpoints on the floor plane; `thickness` is in metres.
  Move the endpoints to move the wall. Its height is `ceiling_z - floor_z`.
- `openings`: `wall` names the host wall; `type`, `width` and `height` describe the opening.
  `offset` is the distance along the wall from its start to the opening centre.
  Change `offset` to slide the opening or `sill` to change its bottom height above the floor.
- `objects`: use the graph ID in the inventory to find the entry. Edit `center` (world X, Y, Z),
  `size` (width, depth, height) or `yaw` (degrees about world Z). Preserve its ID and graph relation.

To change a procedural object, edit its `object.py` or local texture inputs. Run the recipe
in Blender with the texture directory and a fresh output GLB, then replace the working
copy's indexed GLB after inspection. For a static object, edit the working copy's indexed mesh.

## Object inventory

| Object | Category | Type | Scene graph / SHELL ID |
|--------|----------|------|-----------------------|
{inventory}

## Rebuild

From the working copy's `scene_initialization/` directory:

```sh
blender -b --python-exit-code 1 -P room/Room.py -- ../scene_parsing/observations/manifest.json room preview/Room.glb
```

The preview directory receives `Room.glb`, `Room.blend`, `room_layout.json` and `build_room.py`,
a snapshot of the executed assembler. Use `RoomScene.get`, `bbox`, `walls` and `openings` to
inspect the scene. Use `render_from(frame_index, out_path)` to render from a training camera.

## Workspace input

Keep published inputs read-only. The room manifest references the scene graph at
`{manifest["graph"]}` and the training observations at `{manifest["observations"]}`,
relative to this directory. Frame IDs pair the original RGB and calibration with camera-Z
depth in millimetres (zero is invalid). The inventory covers all {len(rows)} published object models.
"""
    (room / "Room.md").write_text(guide, encoding="utf-8")


def export_editable_room(
    job: dict, rows: dict, blend: Path, destination: Path, blender: str
) -> None:
    """Publish room metadata beside the existing canonical assets after recovering metric placements."""
    from utils import object_name

    assets = []
    for oid, row in rows.items():
        route = row["decision"]["route"]
        if not oid.isdecimal() or route not in {"procedural", "trellis"}:
            raise ValueError(f"Invalid asset identity or route: {oid}, {route}")
        model = Path(job["models"][oid])
        relative = model.relative_to(destination)
        kind = "Procedural" if route == "procedural" else "Static"
        label = object_name(job["shell"]["objects"][oid]["category"], oid)
        if relative.parts != ("Objects", kind, label, label + ".glb"):
            raise ValueError(f"Unexpected canonical model path for {oid}: {model}")
        for filename in (model.name, "object.py", "object.md"):
            if not (model.parent / filename).is_file():
                raise FileNotFoundError(model.parent / filename)
        recipe = model.parent / "object.py"
        compile(recipe.read_bytes(), str(recipe), "exec")
        assets.append(
            {
                "object": model.stem,
                "glb": relative.as_posix(),
                "category": job["shell"]["objects"][oid]["category"],
                "source": "procedural" if route == "procedural" else "TRELLIS",
                "maps_to_prim": oid,
            }
        )
    if set(rows) != set(job["models"]):
        raise ValueError("Editable sources and placed models differ")
    nodes = {n["id"]: n for n in job["scene_graph"]["nodes"]}
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".room-") as scratch:
        work = Path(scratch)
        room = work / "room"
        room.mkdir()
        destination.mkdir(exist_ok=True)
        request = work / "convert.json"
        output = work / "boxes.json"
        request.write_text(
            json.dumps(
                {
                    "source": {"blend": str(blend.resolve())},
                    "assets": [
                        {
                            "object": a["maps_to_prim"],
                            "source_model": str(Path(job["models"][a["maps_to_prim"]]).resolve()),
                        }
                        for a in assets
                    ],
                }
            )
        )
        cmd = [
            blender,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            str(Path(__file__).resolve()),
            "--",
            str(request),
            str(output),
        ]
        with tempfile.TemporaryFile(mode="w+b") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode or not output.is_file():
                log.seek(max(0, log.tell() - 3000))
                raise RuntimeError(
                    f"Cannot recover editable placements: {log.read().decode(errors='replace')}"
                )
        boxes = json.loads(output.read_text())
        shell = {**job["shell"], "ground_furniture": False, "objects": {}}
        for asset in assets:
            oid = asset["maps_to_prim"]
            node = nodes[oid]
            shell["objects"][oid] = {
                **boxes[oid],
                "category": asset["category"],
                "parent_id": node["parent_id"],
                "relation": node["relation"],
            }
        manifest = {
            "scene": job["scene_id"],
            "graph": "../../scene_parsing/graph.json",
            "observations": "../../scene_parsing/observations/manifest.json",
            "assets": assets,
        }
        (room / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (room / "Room.py").write_text(room_source(shell))
        write_room_guide(room, manifest)
        for name in ("Room.py", "Room.md", "manifest.json"):
            (room / name).replace(destination / name)


def load_refinement_inputs(room: Path) -> dict:
    """Join the editable room to original calibrated observations without copying any scene data.

    Object keys and parents are the stable parsing IDs. Each selected view resolves to its
    original RGB, projected depth in millimetres, intrinsics and OpenCV camera-to-world pose.
    The geometry-only room can travel separately; observation-based refinement requires the
    sibling parsing results and the original RGB paths.
    """
    from utils.store_artifacts import file_sha256

    from .initialize_scene import InitializationInputs

    room = room.resolve()
    stage = room.parent
    state = json.loads((stage / "manifest.json").read_text())
    if (
        not (
            state["status"] == "complete"
            or (
                state["status"] == "partial"
                and state.get("failed_asset_ids")
                and state.get("products")
            )
        )
        or stage / state["products"]["editable_room"] != room / "Room.py"
    ):
        raise ValueError("Expected a completed editable room")
    for name in ("editable_room", "editable_assets", "assets", "blend", "layout", "room_guide"):
        path = state["products"][name]
        if file_sha256(stage / path) != state["products_sha256"][path]:
            raise ValueError(f"Changed refinement input: {path}")
    model_path = state["products"]["model"]
    if file_sha256(stage / model_path) != state["products_sha256"][model_path]:
        raise ValueError(f"Changed refinement input: {model_path}")
    inputs = InitializationInputs.load(stage.parent)
    manifest = json.loads((room / "manifest.json").read_text())
    parsing = stage.parent / "scene_parsing"
    if (
        manifest["scene"] != inputs.graph["scene_id"]
        or (room / manifest["graph"]).resolve() != parsing / "graph.json"
        or (room / manifest["observations"]).resolve() != parsing / "observations/manifest.json"
        or file_sha256(parsing / "manifest.json") != state["source_sha256"]
    ):
        raise ValueError("Room and parsing inputs do not share a source")
    observation_manifest = (room / manifest["observations"]).resolve()
    frames = {
        fid: {
            **frame,
            "frame_id": fid,
            "rgb": Path(frame["image"]),
            "depth": observation_manifest.parent / frame["depth"],
            "camera_to_world_cv": frame["camera_to_world_cv_source_z_up"],
        }
        for fid, frame in inputs.frames.items()
    }
    inventory = json.loads((stage / state["products"]["assets"]).read_text())
    failed = {oid for oid, row in inventory.items() if row["status"] == "failed"}
    if failed != set(state.get("failed_asset_ids", [])):
        raise ValueError("Published failed assets do not match the initialization manifest")
    inputs = inputs.for_asset_inventory(inventory)
    objects = {}
    for entry in manifest["assets"]:
        oid = entry["maps_to_prim"]
        obj = inputs.objects[oid]
        row = inventory[oid]
        model = (room / entry["glb"]).resolve()
        if (
            oid in objects
            or model != (stage / row["model"]).resolve()
            or not model.is_relative_to(room / "Objects")
            or row["decision"]["route"] not in {"procedural", "trellis"}
            or entry["source"]
            != ("procedural" if row["decision"]["route"] == "procedural" else "TRELLIS")
            or entry["category"] != obj["category"]
            or entry["object"] != model.stem
        ):
            raise ValueError(f"Inconsistent room asset: {oid}")
        for path, digest in row["files"].items():
            if file_sha256(model.parent / path) != digest:
                raise ValueError(f"Changed asset {oid}: {path}")
        views = []
        for selected in obj["views"]:
            frame = frames[selected["frame_id"]]
            views.append(
                {
                    "frame_id": frame["frame_index"],
                    "bbox": selected["bbox"],
                    "image": frame["image"],
                    "depth_source": "Pi3X point cloud projected into the training camera",
                    "camera_to_world_cv_source_z_up": frame["camera_to_world_cv_source_z_up"],
                    "rgb": frame["rgb"],
                    "depth": frame["depth"],
                    "K": frame["K"],
                    "image_size": frame["image_size"],
                    "camera_to_world_cv": frame["camera_to_world_cv_source_z_up"],
                }
            )
        objects[oid] = {
            "id": oid,
            "source_instance_id": int(oid),
            "name": entry["object"],
            "category": obj["category"],
            "route": row["decision"]["route"],
            "parent_id": obj["parent_id"],
            "level": obj["level"],
            "relation": obj["relation"],
            "model": model,
            "recipe": model.parent / "object.py",
            "guide": model.parent / "object.md",
            "physics": (model.parent / "sim" / (model.stem + ".physics.json"))
            if row.get("physics", {}).get("status") == "ok"
            else None,
            "point_cloud": obj["point_cloud"],
            "reference": obj["reference"],
            "views": views,
        }
    if set(objects) != set(inputs.objects):
        raise ValueError("Room assets do not match the parsed inventory")
    nodes = {node["id"]: node for node in inputs.graph["nodes"]}
    groups = {key: [] for key in ("background", "parents", "children", "unresolved")}
    for oid in sorted(
        objects,
        key=lambda i: (
            objects[i]["level"] or float("inf"),
            inputs.objects[i].get("source_level", 0),
            i,
        ),
    ):
        node = nodes[oid]
        parent = nodes.get(node["parent_id"], {})
        level = node["level"]
        if level is None:
            group = "unresolved"
        elif (
            type(level) is not int
            or level < 2
            or parent.get("level") != level - 1
            or node["relation"] not in {"supported", "attached"}
        ):
            raise ValueError(f"Invalid refinement relation for {oid}")
        else:
            group = "parents" if level == 2 else "children"
        groups[group].append(oid)
    return {
        "refinement_order": groups,
        "room": room / "Room.py",
        "blend": stage / state["products"]["blend"],
        "layout": stage / state["products"]["layout"],
        "graph": inputs.graph,
        "structure": inputs.room,
        "guide": stage / state["products"]["room_guide"],
        "observations": observation_manifest,
        "frames": frames,
        "objects": objects,
    }


def _mesh_key(obj):
    import numpy as np

    vertices = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", vertices)
    indices = np.empty(len(obj.data.loops), dtype=np.int32)
    obj.data.loops.foreach_get("vertex_index", indices)
    return hashlib.sha256(vertices.tobytes() + indices.tobytes()).hexdigest()


def _owned_meshes(root):
    """Exclude graph children while retaining every internal mesh of this asset."""
    result = []
    pending = list(root.children)
    while pending:
        obj = pending.pop()
        if obj.get("room_id"):
            continue
        if obj.type == "MESH":
            result.append(obj)
        pending.extend(obj.children)
    return result


def _record_meshes(meshes):
    return [
        {
            "key": _mesh_key(obj),
            "matrix": [list(row) for row in obj.matrix_world],
            "corners": [list(point) for point in obj.bound_box],
        }
        for obj in meshes
    ]


def _geometry_error(actual, expected):
    """Match repeated mesh instances one-to-one using transformed local box corners."""
    import numpy as np

    if len(actual) != len(expected):
        raise ValueError("Mesh instance count changed")
    remaining = list(expected)
    maximum = 0.0
    for mesh in actual:
        points = np.array([list(p) + [1.0] for p in mesh["corners"]]).T
        current = np.asarray(mesh["matrix"]) @ points
        candidates = []
        for index, old in enumerate(remaining):
            if old["key"] == mesh["key"]:
                error = float(
                    np.max(
                        np.linalg.norm((current - np.asarray(old["matrix"]) @ points)[:3], axis=0)
                    )
                )
                candidates.append((error, index))
        if not candidates:
            raise ValueError("Source mesh geometry or topology differs from the assembled instance")
        error, index = min(candidates)
        maximum = max(maximum, error)
        remaining.pop(index)
    return maximum


def _decompose(matrix):
    """Extract positive local scales and world-Z yaw in degrees without fitting an AABB."""
    import numpy as np

    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Invalid model transform")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("Expected an affine model transform")
    scales = np.linalg.norm(matrix[:3, :3], axis=0)
    if np.any(scales <= 1e-8):
        raise ValueError("Degenerate scale")
    rotation = matrix[:3, :3] / scales
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    expected = np.array(
        [
            [math.cos(yaw), -math.sin(yaw), 0],
            [math.sin(yaw), math.cos(yaw), 0],
            [0, 0, 1],
        ]
    )
    if not np.allclose(rotation, expected, atol=2e-5):
        raise ValueError("Cannot represent tilt, reflection or shear with center, size and yaw")
    return scales, math.degrees(yaw)


def _find_transform(actual, expected):
    """Recover one unambiguous frame-zero world transform from unchanged local topology."""
    import numpy as np

    candidates = []
    for mesh in actual:
        matches = [old for old in expected if old["key"] == mesh["key"]]
        if matches:
            candidates.append((len(matches), mesh, matches))
    if not candidates:
        raise ValueError("No source mesh matches this instance")
    _, anchor, matches = min(candidates, key=lambda item: item[0])
    solutions = []
    for old in matches:
        transform = np.asarray(old["matrix"]) @ np.linalg.inv(np.asarray(anchor["matrix"]))
        try:
            _decompose(transform)
            transformed = [
                {**mesh, "matrix": (transform @ np.asarray(mesh["matrix"])).tolist()}
                for mesh in actual
            ]
            error = _geometry_error(transformed, expected)
        except ValueError:
            continue
        if error <= GEOMETRY_TOLERANCE_M and not any(
            np.allclose(transform, t, atol=2e-5) for t, _ in solutions
        ):
            solutions.append((transform, error))
    if len(solutions) != 1:
        raise ValueError(f"Expected one model placement, found {len(solutions)}")
    return solutions[0]


def _convert(payload):
    """Inspect the saved Blender scene and its original GLBs to recover editable metric boxes."""
    import bpy
    import numpy as np

    source = payload["source"]
    bpy.ops.wm.open_mainfile(filepath=source["blend"])
    bpy.context.view_layer.update()
    handles = {obj.get("room_id"): obj for obj in bpy.context.scene.objects if obj.get("room_id")}
    names = [asset["object"] for asset in payload["assets"]]
    if set(handles) != set(names):
        raise ValueError("Scene object IDs do not match the asset inventory")
    expected = {name: _record_meshes(_owned_meshes(handles[name])) for name in names}
    boxes = {}
    for asset in payload["assets"]:
        name = asset["object"]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=asset["source_model"])
        bpy.context.scene.frame_set(0)
        bpy.context.view_layer.update()
        meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]
        if not meshes or not expected[name]:
            raise ValueError(f"{name}: No mesh in the source or instance")
        actual = _record_meshes(meshes)
        transform, _ = _find_transform(actual, expected[name])
        scales, yaw = _decompose(transform)
        points = np.concatenate(
            [
                (np.asarray(m["matrix"]) @ np.array([list(p) + [1] for p in m["corners"]]).T)[:3].T
                for m in actual
            ]
        )
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (transform @ np.r_[(lower + upper) / 2, 1])[:3]
        size = (upper - lower) * scales
        if np.any(size <= 1e-6):
            raise ValueError(f"{name}: Degenerate editable box")
        boxes[name] = {"center": center.tolist(), "size": size.tolist(), "yaw": yaw}
    return boxes


if __name__ == "__main__":
    request, output = sys.argv[sys.argv.index("--") + 1 :]
    Path(output).write_text(json.dumps(_convert(json.loads(Path(request).read_text()))))

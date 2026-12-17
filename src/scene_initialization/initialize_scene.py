"""Load the published object inventory, observations and hierarchy for scene initialization."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

from utils.store_artifacts import file_sha256


@dataclass
class InitializationInputs:
    """A verified parsing snapshot with stable string IDs and original camera-frame indices."""

    workspace: Path
    room: dict
    graph: dict
    frames: dict[int, dict]
    objects: dict[str, dict]

    @classmethod
    def load(cls, workspace: Path) -> "InitializationInputs":
        """Verify published evidence and resolve referenced files without modifying the workspace."""
        workspace = workspace.resolve()
        project = json.loads((workspace / "manifest.json").read_text())
        stage = project["stages"]["scene_parsing"]
        manifest = workspace / stage["manifest"]
        out = manifest.parent
        parsing = json.loads(manifest.read_text())
        if stage["status"] != "complete" or parsing["status"] != "complete":
            raise ValueError(f"Scene parsing is incomplete: {workspace}")
        if parsing["scene_id"] != project["scene_id"]:
            raise ValueError(f"Parsing manifest belongs to another scene: {manifest}")

        def verified(path: Path, digest: str) -> None:
            if file_sha256(path) != digest:
                raise ValueError(f"Changed parsing input: {path}")

        def read(name, hashes):
            path = out / name
            verified(path, hashes[name])
            return json.loads(path.read_text())

        products = parsing["products"]
        graph = read("graph.json", products)
        room = read("room.json", products)
        evidence = read("evidence/index.json", products)["objects"]
        sources = parsing["sources"]
        views = read(parsing["evidence_manifest"], sources)
        instances = read(parsing["instance_manifest"], sources)
        observations = read(parsing["depth_manifest"], sources)
        frames = {f["frame_index"]: f for f in observations["frames"]}
        view_rows = {str(o["id"]): o for o in views["objects"]}
        instance_rows = {str(o["id"]): o for o in instances["objects"]}
        ready = {i for i, row in evidence.items() if row["status"] == "ready"}
        nodes = {n["id"]: n for n in graph["nodes"] if n["type"] == "object"}
        if graph["scene_id"] != project["scene_id"] or set(nodes) != ready:
            raise ValueError("Graph object IDs do not match the ready inventory")
        all_nodes = {n["id"]: n for n in graph["nodes"]}
        if len(all_nodes) != len(graph["nodes"]) or any(not i.isdecimal() for i in ready):
            raise ValueError("Duplicate graph nodes or invalid asset IDs")
        for node in all_nodes.values():
            chain = set()
            here = node
            while here["parent_id"] is not None:
                parent = here["parent_id"]
                if parent in chain or parent not in all_nodes:
                    raise ValueError(f"Invalid parent chain for {node['id']}")
                chain.add(parent)
                here = all_nodes[parent]
            if set(node["children"]) != {
                k for k, v in all_nodes.items() if v["parent_id"] == node["id"]
            } or len(set(node["children"])) != len(node["children"]):
                raise ValueError(f"Inconsistent children for {node['id']}")
        objects = {}
        for frame in frames.values():
            if frame["split"] != "train":
                raise ValueError(f"Unexpected split for {frame['image']}")
            verified(
                Path(frame["image"]),
                observations["inputs"]["source_sha256"][frame["image"]],
            )
            verified(
                (out / parsing["depth_manifest"]).parent / frame["depth"],
                frame["sha256"],
            )
        for oid, node in nodes.items():
            inst, selected = instance_rows[oid], view_rows[oid]["views"]
            ref = node["references"]
            path = out / ref["reference"]
            expected = out / "evidence" / evidence[oid]["reference"]
            if path.resolve() != expected.resolve() or node["source_instance_id"] != inst["id"]:
                raise ValueError(f"Reference identity mismatch for object {oid}")
            verified(path, products[ref["reference"]])
            inst_root = (out / parsing["instance_manifest"]).parent
            cloud = out / node["point_cloud"]
            if cloud.resolve() != (inst_root / inst["point_cloud"]).resolve():
                raise ValueError(f"Point cloud identity mismatch for object {oid}")
            verified(cloud, instances["products"][inst["point_cloud"]])
            if [v["frame_id"] for v in selected] != [v["frame_id"] for v in ref["views"]]:
                raise ValueError(f"View ordering mismatch for object {oid}")
            for view, observation in zip(ref["views"], selected):
                frame = frames[view["frame_id"]]
                depth = (out / parsing["depth_manifest"]).parent / frame["depth"]
                if (
                    frame["split"] != "train"
                    or view["rgb"] != frame["image"]
                    or view["bbox"] != observation["bbox"]
                    or (out / view["depth"]).resolve() != depth.resolve()
                ):
                    raise ValueError(f"Observation identity mismatch for object {oid}")
            objects[oid] = {
                "id": oid,
                "category": inst["label"],
                "obb": inst["obb"],
                "reference": path,
                "point_cloud": cloud,
                "views": selected,
                "level": node["level"],
                "parent_id": node["parent_id"],
                "relation": node["relation"],
            }
        return cls(workspace, room, graph, frames, objects)

    def for_asset_inventory(self, rows: dict) -> "InitializationInputs":
        """Select terminal, built assets and remove broken parent chains from the working graph."""
        if rows.keys() != self.objects.keys() or any(
            row["status"] not in {"ready", "failed"} for row in rows.values()
        ):
            raise ValueError("Asset inventory is incomplete")
        failed = {oid for oid, row in rows.items() if row["status"] == "failed"}
        if not failed:
            return self
        if len(failed) == len(rows):
            raise RuntimeError("No successfully built assets to assemble; see assets.json")

        original = {n["id"]: n for n in self.graph["nodes"]}
        detached = {}
        for oid in self.objects.keys() - failed:
            parent = original[oid]["parent_id"]
            while parent is not None and parent not in failed:
                parent = original[parent]["parent_id"]
            if parent is not None:
                detached[oid] = parent

        nodes = []
        objects = {}
        for source in self.graph["nodes"]:
            oid = source["id"]
            if oid in failed:
                continue
            node = dict(
                source,
                children=[c for c in source["children"] if c not in failed],
            )
            if oid in detached:
                node["level"] = None
                if node["parent_id"] in failed:
                    node.update(parent_id=None, relation=None)
            nodes.append(node)
            if oid in self.objects:
                objects[oid] = {
                    **self.objects[oid],
                    **{k: node[k] for k in ("parent_id", "level", "relation")},
                }
                if oid in detached:
                    objects[oid]["source_level"] = source["level"]
        levels = {
            level: [i for i in ids if i not in failed and i not in detached]
            for level, ids in self.graph["levels"].items()
        }
        graph = dict(
            self.graph,
            nodes=nodes,
            levels={k: v for k, v in levels.items() if v},
            edges=[
                e
                for e in self.graph["edges"]
                if e["child"] not in failed and e["parent"] not in failed
            ],
            unresolved=[u for u in self.graph["unresolved"] if u["id"] not in failed]
            + [
                {"id": i, "reason": "ancestor_asset_failed", "ancestor_id": detached[i]}
                for i in sorted(detached)
            ],
        )
        return replace(self, graph=graph, objects=objects)


def assembly_job(inputs, models, output):
    """Map the parsed floor polygon, openings and upright OBB axes into Blender metres."""
    import math

    import numpy as np

    shell = {
        k: inputs.room[k] for k in ("units", "up_axis", "floor_z", "ceiling_z", "floor", "walls")
    }
    polygon = shell["floor"]
    if polygon["type"] != "Polygon" or len(polygon["coordinates"]) != 1:
        raise ValueError("Expected one room floor outline without holes")
    vertices = list(polygon["coordinates"][0])
    if vertices[-1] == vertices[0]:
        vertices.pop()
    shell["floor"] = dict(
        verts=[[*p, shell["floor_z"]] for p in vertices],
        faces=[list(range(len(vertices)))],
    )
    openings = {}
    for op in inputs.room["openings"]:
        host = op["host"]
        w = shell["walls"][host]
        along = np.subtract(w["end"], w["start"])
        center = op["projected_center"]
        openings[op["id"]] = dict(
            type=op["kind"],
            wall=host,
            offset=float((np.subtract(center[:2], w["start"]) @ along) / np.linalg.norm(along)),
            width=op["width"],
            height=op["height"],
            sill=center[2] - op["height"] / 2 - shell["floor_z"],
        )
    shell["openings"] = openings
    shell["objects"] = {}
    for oid in models:
        obj = inputs.objects[oid]
        box = obj["obb"]
        x, y = box["normalizedAxes"][:2]
        shell["objects"][oid] = dict(
            center=box["centroid"],
            size=box["axesLengths"],
            yaw=math.degrees(math.atan2(y, x)),
            category=obj["category"],
        )
        if obj.get("relation") == "attached" and obj["parent_id"] in shell["walls"]:
            # The selected camera centers identify the observed side of a two-sided wall.
            cameras = [
                inputs.frames[v["frame_id"]]["camera_to_world_cv_source_z_up"] for v in obj["views"]
            ]
            shell["objects"][oid]["host_wall"] = obj["parent_id"]
            shell["objects"][oid]["view_center_xy"] = np.mean(
                np.asarray(cameras)[:, :2, 3], axis=0
            ).tolist()
    return dict(
        scene_id=inputs.graph["scene_id"],
        shell=shell,
        models={i: str(p) for i, p in models.items()},
        output=str(output),
        missing=sorted(inputs.objects.keys() - models.keys()),
    )


def run_assembly(args, job, directory):
    """Run Blender with a failing exit code for Python errors and keep its transcript private."""
    import subprocess

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "assembly.json"
    path.write_text(json.dumps(job))
    with (directory / "blender.log").open("w") as log:
        proc = subprocess.run(
            [
                args.blender,
                "-b",
                "-noaudio",
                "--python-exit-code",
                "1",
                "-P",
                Path(__file__).with_name("assemble_initial_scene.py"),
                "--",
                "assemble",
                path,
            ],
            cwd=directory,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise RuntimeError(f"Blender assembly failed; inspect {log.name}")


def assemble_assets(inputs, rows, stage, args, runtime, failed_ids=()):
    """Prepare the observation scene, verify accepted transforms and publish frame-zero assets with joints."""
    import shutil

    from games_boxer.scripts.export_pi3_depth_maps import save_json

    from .align_object_orientations import OrientationAligner
    from .export_editable_room import export_editable_room

    work = stage / ".work"
    models = {oid: stage / row["model"] for oid, row in rows.items()}
    with runtime.step("Orientation alignment"):
        private = work / "observation"
        job = assembly_job(inputs, models, private)
        run_assembly(args, job, private)
        request = private / "observe.json"
        request.write_text(json.dumps({"scene": str(private / "room.blend"), "source_frame": 0}))
        orientations = OrientationAligner(inputs, rows, args).align(stage, request)
        save_json(stage / "orientations.json", orientations)
    with runtime.step("Scene assembly"):
        for oid, model in models.items():
            if file_sha256(model) != orientations[oid]["model_sha256"]:
                raise ValueError(f"Asset changed during orientation: {oid}")
        public = work / "assembled"
        job.update(
            output=str(public),
            orientations=orientations,
            scene_graph=inputs.graph,
            repair_initial_contacts=args.repair_initial_contacts,
            observations=str(inputs.workspace / "scene_parsing/observations/manifest.json"),
        )
        run_assembly(args, job, public)
        report = json.loads((public / "assembly_report.json").read_text())
        layout = json.loads((public / "scene_layout.json").read_text())
        if set(report["placed"]) != set(inputs.objects) or set(orientations) != set(inputs.objects):
            raise RuntimeError("Final scene is missing an asset")
        for row in layout["objects"]:
            node = inputs.objects.get(row["id"])
            if node:
                row.update({key: node[key] for key in ("parent_id", "level", "relation")})
        layout["contact_repair"] = report["layout_repair"]
        layout["opening_cuts"] = report["opening_cuts"]
        save_json(public / "scene_layout.json", layout)
        export_editable_room(job, rows, public / "room.blend", stage / "room", args.blender)
        for name in ("room_preview.png", "room.glb", "room.blend", "scene_layout.json"):
            (public / name).replace(stage / name)
        # Failed object jobs keep their evidence and attempt numbers for --resume.
        for entry in work.iterdir():
            if entry.name not in failed_ids:
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
        if not any(work.iterdir()):
            work.rmdir()
        return {
            "assets": "assets.json",
            "editable_room": "room/Room.py",
            "editable_assets": "room/manifest.json",
            "room_guide": "room/Room.md",
            "orientations": "orientations.json",
            "layout": "scene_layout.json",
            "model": "room.glb",
            "blend": "room.blend",
            "preview": "room_preview.png",
            "contact_checks_passed": report["layout_repair"]["passed"],
        }


def load_published_assets(inputs: InitializationInputs, stage: Path) -> dict:
    """Verify asset identities, reference images, original extents and files before re-alignment."""
    rows = json.loads((stage / "assets.json").read_text())
    if rows.keys() != inputs.objects.keys():
        raise ValueError("Published assets differ from the ready instance inventory")
    for oid, row in rows.items():
        obj = inputs.objects[oid]
        source = row["input"]
        if (
            row["id"] != oid
            or row["category"] != obj["category"]
            or source["dimensions"] != obj["obb"]["axesLengths"]
            or source["reference"] != file_sha256(obj["reference"])
        ):
            raise ValueError(f"Stale or incomplete published asset: {oid}")
        if row["status"] == "failed":
            continue
        if row["status"] != "ready":
            raise ValueError(f"Asset {oid} has no final modeling decision")
        model = stage / row["model"]
        if model.name not in row["files"]:
            raise ValueError(f"Model is missing from the asset index: {oid}")
        for name, digest in row["files"].items():
            if file_sha256(model.parent / name) != digest:
                raise ValueError(f"Changed published asset file: {model.parent / name}")
    return rows


def initialize_scene(args):
    """Run initialization only against a complete, locked parsing snapshot and publish progress."""
    import shutil

    from games_boxer.scripts.export_pi3_depth_maps import save_json

    from utils.load_model_config import load_model_config
    from utils.measure_runtime import StageRuntime
    from utils.store_artifacts import lock_directory as _lock_run

    from .build_object_assets import build_assets

    workspace = args.output_root.resolve() / args.scene.resolve().name
    load_model_config(args)
    for name in (
        *(
            ("trellis_source", "trellis_python", "trellis_checkpoint")
            if not args.from_assets
            else ()
        ),
        "orientation_source",
        "orientation_python",
        "orientation_checkpoint",
        "dinov3_python",
        "dinov3_checkpoint",
    ):
        value = getattr(args, name, None)
        if value is None or not Path(value).exists():
            raise FileNotFoundError(f"Missing {name} in games.json: {value}")
    if not shutil.which(args.blender):
        raise FileNotFoundError(f"Blender not found: {args.blender}")
    if args.object_id is not None:
        raise ValueError("Scene initialization requires the full ready inventory")
    stage = workspace / "scene_initialization"
    entry = workspace / "manifest.json"
    with _lock_run(workspace):
        project = json.loads(entry.read_text())
        manifest = stage / "manifest.json"
        if manifest.exists() and not (args.resume or args.from_assets):
            raise FileExistsError("Use --resume to validate and continue scene initialization")
        previous = json.loads(manifest.read_text()) if manifest.exists() else {}
        stage.mkdir(exist_ok=True)
        state = {
            "scene_id": project["scene_id"],
            "operation": "initialize_scene",
            "status": "running",
        }
        item = project["stages"]["scene_initialization"] = {
            "manifest": "scene_initialization/manifest.json",
            "status": "running",
        }

        def publish(summary):
            state["runtime"] = summary
            if "Orientation alignment" in summary["steps"]:
                state["orientations_ready"] = (
                    summary["steps"]["Orientation alignment"]["status"] == "complete"
                    and (stage / "orientations.json").is_file()
                )
            item["status"] = state["status"]
            save_json(manifest, state)
            save_json(entry, project)

        runtime = StageRuntime(
            previous.get("runtime"),
            publish,
            stage_label="scene_initialization",
            steps=(
                "Modeling routes",
                "Object assets",
                "Orientation alignment",
                "Scene assembly",
            ),
        )
        publish(runtime.snapshot())
        try:
            inputs = InitializationInputs.load(workspace)
            state.update(
                source_sha256=file_sha256(
                    workspace / project["stages"]["scene_parsing"]["manifest"]
                ),
                object_count=len(inputs.objects),
            )
            rows = (
                load_published_assets(inputs, stage)
                if args.from_assets
                else build_assets(inputs, stage, args, runtime)
            )
            failed_ids = sorted(oid for oid, row in rows.items() if row["status"] == "failed")
            if failed_ids:
                state["failed_asset_ids"] = failed_ids
            inputs = inputs.for_asset_inventory(rows)
            rows = {oid: rows[oid] for oid in inputs.objects}
            # Every orientation score depends on the full fixed room and both local models.
            # Preserve the previous room only after checking its published files and all sources.
            from hashlib import sha256

            sources = [
                Path(__file__),
                Path(__file__).with_name("assemble_initial_scene.py"),
                Path(__file__).with_name("export_editable_room.py"),
                Path(__file__).with_name("Room.py.in"),
                Path(__file__).with_name("build_room_geometry.py"),
                Path(__file__).with_name("align_object_orientations.py"),
                Path(__file__).with_name("infer_orientation_evidence.py"),
                args.orientation_checkpoint,
                args.dinov3_checkpoint / "config.json",
                args.dinov3_checkpoint / "preprocessor_config.json",
                args.dinov3_checkpoint / "model.safetensors",
            ]
            sources.extend(sorted(args.orientation_source.rglob("*.py")))
            identity = {
                "parsing": state["source_sha256"],
                "asset_sources": {
                    k: {
                        name: digest
                        for name, digest in r["files"].items()
                        if name in {Path(r["model"]).name, "object.py", "object.md"}
                        or name.startswith(("textures/", "sim/"))
                    }
                    for k, r in rows.items()
                },
                "code_and_weights": [file_sha256(p) for p in sources],
                "render_device": args.render_device,
                "repair_initial_contacts": args.repair_initial_contacts,
                "blender": str(Path(shutil.which(args.blender)).resolve()),
            }
            state["assembly_key"] = sha256(
                json.dumps(identity, sort_keys=True).encode()
            ).hexdigest()
            prior_files = previous.get("products_sha256", {})
            if (
                not args.from_assets
                and previous.get("status") == "complete"
                and previous.get("assembly_key") == state["assembly_key"]
                and prior_files
                and all(
                    (stage / k).is_file() and file_sha256(stage / k) == v
                    for k, v in prior_files.items()
                )
            ):
                state.update(
                    products=previous["products"],
                    products_sha256=prior_files,
                    status="complete",
                )
                work = stage / ".work"
                if work.is_dir() and not any(work.iterdir()):
                    work.rmdir()
                return manifest
            products = assemble_assets(inputs, rows, stage, args, runtime, failed_ids)
            public_files = [stage / p for p in products.values() if isinstance(p, str)]
            public_files.extend(sorted((stage / "alignment").glob("*/*.png")))
            state.update(
                products=products,
                products_sha256={str(p.relative_to(stage)): file_sha256(p) for p in public_files},
                status="partial" if failed_ids else "complete",
            )
        except BaseException as exc:
            state.update(status="partial", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            publish(runtime.snapshot())
    return manifest

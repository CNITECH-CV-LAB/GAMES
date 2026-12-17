"""Refine procedural and mesh objects in parent-first order and publish the assembled room."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from time import monotonic

from scene_initialization.export_editable_room import load_refinement_inputs
from utils.store_artifacts import file_sha256, publish_directory
from utils.store_artifacts import lock_directory as _lock_run
from utils.store_artifacts import write_stage_record as write_json


def plan_object_refinement(inputs, selected=()):
    """Resolve graph dependencies at their actual depth, including parents of requested targets."""
    nodes = {str(n["id"]): n for n in inputs["graph"]["nodes"]}
    if len(nodes) != len(inputs["graph"]["nodes"]):
        raise ValueError("Duplicate graph ID")
    for key, node in nodes.items():
        pid = node.get("parent_id")
        if pid is None:
            if node["level"] not in (None, 1):
                raise ValueError(f"Missing parent for {key}")
        elif (
            pid not in nodes
            or nodes[pid].get("children", []).count(key) != 1
            or not isinstance(node["level"], int)
            or nodes[pid]["level"] != node["level"] - 1
        ):
            raise ValueError(f"Invalid parent chain for {key}")
        for child in node.get("children", []):
            if child not in nodes or nodes[child]["parent_id"] != key:
                raise ValueError(f"Invalid child {child} of {key}")
    groups = inputs["refinement_order"]
    ordered = sorted(groups["parents"] + groups["children"], key=lambda k: (nodes[k]["level"], k))
    ordered += sorted(groups["unresolved"])
    if not selected:
        return ordered
    include = set()
    for key in selected:
        if key not in ordered:
            raise ValueError(f"Target {key} is missing or belongs to the background")
        while key in ordered:
            include.add(key)
            key = nodes[key]["parent_id"]
    return [i for i in ordered if i in include]


def verify_object_observations(inputs, ids):
    """Check selected original RGB-D and calibration against their published training records."""
    manifest = Path(inputs["observations"])
    state = json.loads(manifest.read_text())
    originals = state["inputs"]["source_sha256"]
    frames = {v["frame_index"]: v for v in state["frames"]}
    checked = set()
    for oid in ids:
        for v in inputs["objects"][oid]["views"]:
            fid = v["frame_id"]
            frame = frames[fid]
            image = Path(v["image"])
            depth = Path(v["depth"])
            if (
                frame["split"] != "train"
                or frame["model"] != "PINHOLE"
                or image != Path(frame["image"])
                or depth != manifest.parent / frame["depth"]
                or any(
                    v[k] != frame[k] for k in ("K", "image_size", "camera_to_world_cv_source_z_up")
                )
            ):
                raise ValueError(f"Invalid calibrated observation for {oid}, frame {fid}")
            if fid not in checked:
                if (
                    file_sha256(depth) != frame["sha256"]
                    or file_sha256(image) != originals[str(image)]
                ):
                    raise ValueError(f"Changed source observation at frame {fid}")
                checked.add(fid)


def replace_placement(source, target, placement):
    """Edit only three literal AST spans, preserving all other room code byte for byte."""
    import ast

    tree = ast.parse(source)
    shells = [
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SHELL" for t in n.targets)
    ]
    if len(shells) != 1:
        raise ValueError("Expected one editable room shell")

    def member(node, key):
        matches = [v for k, v in zip(node.keys, node.values) if ast.literal_eval(k) == key]
        if len(matches) != 1:
            raise ValueError(f"Expected one field {key}")
        return matches[0]

    raw = source.encode("utf8")
    lines = raw.splitlines(keepends=True)
    box = member(member(shells[0], "objects"), target)
    edits = []
    for key in ("center", "size", "yaw"):
        node = member(box, key)
        lo = sum(map(len, lines[: node.lineno - 1])) + node.col_offset
        hi = sum(map(len, lines[: node.end_lineno - 1])) + node.end_col_offset
        edits.append((lo, hi, repr(placement[key]).encode("utf8")))
    for lo, hi, value in sorted(edits, reverse=True):
        raw = raw[:lo] + value + raw[hi:]
    return raw.decode("utf8")


def build_object_report(job, destination, obj, result, seconds):
    """Retain calibrated images, explicit measurements, edit decisions and independent checks."""
    destination.mkdir()
    report = {k: obj[k] for k in ("id", "name", "route", "level", "parent_id", "relation")}
    report.update(
        seconds=round(seconds, 2),
        status="completed",
        quality=result.get("quality", "needs_review"),
        placement=result["placement"],
        usage=result.get("usage"),
        rounds=[],
    )
    summary = job / "SUMMARY.md"
    if summary.is_file():
        report["summary"] = summary.read_text()

    def link_image(path):
        name = "_".join(path.relative_to(job).parts)
        shutil.copy2(path, destination / name)
        return name

    if result.get("passes"):
        report["tools"] = []
        notes = []
        for number, record in enumerate(result["passes"], 1):
            temporary = destination / f"pass_{number:02d}"
            build_object_report(
                Path(record["job"]), temporary, obj, record["result"], record["seconds"]
            )
            child = json.loads((temporary / "report.json").read_text())
            for row in child["rounds"]:
                row["label"] = f"Pass {number} · {row['label']}"
                for item in row["frames"]:
                    for key in ("image", "depth"):
                        old = temporary / item[key]
                        item[key] = f"pass_{number:02d}_" + old.name
                        old.rename(destination / item[key])
                report["rounds"].append(row)
            notes.append(child.get("measurements", ""))
            report["tools"].extend(child.get("tools", []))
            report["summary"] = child.get("summary", "")
            shutil.rmtree(temporary)
        report["measurements"] = "\n\n".join(notes)
        report["recipe_diff"] = result.get("recipe_diff", "")
    elif obj["route"] == "procedural":
        for label in ("before", "after"):
            root = job / "views" / label
            frames = [
                {
                    "frame": v["frame_id"],
                    "image": link_image(root / f"frame_{v['frame_id']:03d}/outline_overlay.jpg"),
                    "depth": link_image(root / f"frame_{v['frame_id']:03d}/depth_context.jpg"),
                }
                for v in obj["views"]
            ]
            report["rounds"].append({"label": label, "frames": frames})
        measurements = job / "scratch/measurements.md"
        if not measurements.exists():
            measurements = job / "scratch/measurements.json"
        if measurements.exists():
            report["measurements"] = measurements.read_text()
        report["tools"] = []
        for record in sorted((job / "scratch").glob("measurement_*.json")):
            data = json.loads(record.read_text())
            if "regions" in data:
                data = {
                    "regions": [
                        {k: v for k, v in region.items() if k not in ("points_world_m", "pixels")}
                        for region in data["regions"]
                    ]
                }
            report["tools"].append({"name": record.stem, **data})
        report["recipe_diff"] = result.get("recipe_diff", "")
    else:
        for trial in sorted(
            (job / "iterations").iterdir(), key=lambda p: (p.name == "final", p.name)
        ):
            row = {"label": trial.name}
            for key, file in (("notes", "control_cage.json"), ("check", "report.json")):
                if (trial / file).exists():
                    row[key] = json.loads((trial / file).read_text())
            for key, file in (
                ("overview", "overview.jpg"),
                ("cage", "control_cage.jpg"),
            ):
                if (trial / file).is_file():
                    row[key] = link_image(trial / file)
            stored = job / "scratch/round_notes" / (trial.name + ".json")
            if stored.is_file():
                row["assessment"] = json.loads(stored.read_text()).get("assessment")
            report["rounds"].append(row)
        report.update(
            {k: result[k] for k in ("adopted", "reviewed", "selection", "independent_review")}
        )
    report["independent_geometry_check"] = "passed"
    if "world_error_m" in result:
        report["world_error_m"] = result["world_error_m"]
    write_json(destination / "report.json", report)


class HierarchicalObjectRefinement:
    """Commit one verified asset at a time. Reconstruct the current editable room by replaying receipts."""

    def __init__(self, workspace, settings):
        self.workspace = workspace.resolve()
        self.final = workspace / "scene_refinement"
        self.work = workspace / ".object-work"
        self.settings = dict(settings)
        self.workers = self.settings.pop("workers", 1)
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError("Object refinement workers must be a positive integer")
        for key in ("procedural_max_edit_rounds", "mesh_max_trials"):
            if type(settings[key]) is not int or settings[key] < 1:
                raise ValueError(f"{key} must be a positive integer")

    def _edit_object(self, job, room, blend, obj):
        """Freeze each procedural pass, carrying only its verified asset and placement forward."""
        import asyncio
        import time

        from .objects.deform_object_meshes import MeshRefiner
        from .objects.refine_procedural_objects import ProceduralObjectRefiner

        procedural = obj["route"] == "procedural"
        worker = (
            ProceduralObjectRefiner(self.settings) if procedural else MeshRefiner(self.settings)
        )
        count = self.settings["procedural_max_edit_rounds"] if procedural else 1
        passes = []
        if count > 1:
            job.mkdir()
        for index in range(count):
            directory = job if count == 1 else job / f"pass_{index + 1:02d}"
            start = time.monotonic()
            name = obj["name"]
            print(f"    {name} · prepare {len(obj['views'])} calibrated views", flush=True)
            worker.prepare(directory, room, blend, obj, self.inputs["observations"])
            action = (
                f"procedural edit {index + 1}/{count}"
                if procedural
                else f"control-lattice editing · up to {self.settings['mesh_max_trials']} trials"
            )
            print(f"    {name} · {action}", flush=True)
            result = asyncio.run(worker.edit(directory))
            if count == 1:
                return result
            passes.append(
                {
                    "job": str(directory),
                    "result": result,
                    "seconds": time.monotonic() - start,
                }
            )
            if index + 1 < count:
                room = directory / "room"
                model = next(
                    a["glb"]
                    for a in json.loads((room / "manifest.json").read_text())["assets"]
                    if a["maps_to_prim"] == obj["id"]
                )
                shutil.copy2(result["model"], room / model)
                blend = None
        return {
            **result,
            "passes": passes,
            "last_job": str(directory),
            "usage": [p["result"]["usage"] for p in passes],
        }

    def _working_room(self, room, receipts):
        """Materialize a private source tree from the background and committed object changes."""
        baseline = self.final / "room"
        source = (baseline / "Room.py").read_text()
        overrides = {}
        for receipt in receipts:
            if receipt["status"] != "completed":
                continue
            folder = self.work / "commits" / receipt["name"]
            for relative, digest in receipt["files"].items():
                original = folder / Path(relative).name
                if file_sha256(original) != digest:
                    raise ValueError(f"Changed committed asset: {original}")
                overrides[baseline / relative] = original
            source = replace_placement(source, receipt["id"], receipt["placement"])

        def copy_asset(path, destination):
            path = Path(path)
            return shutil.copy2(overrides.pop(path, path), destination)

        shutil.copytree(baseline, room, copy_function=copy_asset)
        if overrides:
            raise ValueError(
                f"Committed asset missing from background room: {next(iter(overrides))}"
            )
        (room / "Room.py").write_text(source)

    def _record(self, obj, result, job, room, seconds):
        import difflib
        import tempfile

        import numpy as np
        from scipy.spatial import cKDTree

        from .room.rebuild_room import verify_geometry
        from .room.render_observations import extract_object_geometry

        asset = next(
            a
            for a in json.loads((room / "manifest.json").read_text())["assets"]
            if a["maps_to_prim"] == obj["id"]
        )
        dest = self.work / "commits" / obj["name"]
        with tempfile.TemporaryDirectory(dir=self.work) as staging:
            output = Path(staging) / obj["name"]
            output.mkdir()
            copies = {asset["glb"]: Path(result["model"])}
            if obj["route"] == "procedural":
                recipe = str(Path(asset["glb"]).parent / "object.py")
                copies[recipe] = Path(result.get("last_job", job)) / "room" / recipe
                result["recipe_diff"] = "".join(
                    difflib.unified_diff(
                        (room / recipe).read_text().splitlines(True),
                        copies[recipe].read_text().splitlines(True),
                        fromfile="before/object.py",
                        tofile="after/object.py",
                    )
                )
            else:
                # Re-evaluate the original editable static recipe and the cumulative room before commit.
                from .objects.refine_procedural_objects import compile_static_asset

                old_room = (room / "Room.py").read_text()
                original = room / asset["glb"]
                source = Path(staging) / "source.glb"
                shutil.copy2(original, source)
                try:
                    shutil.copy2(result["model"], original)
                    compiled = compile_static_asset(
                        room, asset, self.settings["blender"], Path(staging)
                    )
                    assets = json.loads((room / "manifest.json").read_text())
                    for a in assets["assets"]:
                        a["glb"] = str(
                            compiled if a["maps_to_prim"] == obj["id"] else room / a["glb"]
                        )
                    write_json(Path(staging) / "manifest.json", assets)
                    (room / "Room.py").write_text(
                        replace_placement(old_room, obj["id"], result["placement"])
                    )
                    check = Path(staging) / "check"
                    extract_object_geometry(
                        self.settings["blender"],
                        check,
                        [obj["id"]],
                        room=str(room),
                        assets=staging,
                        observations=str(self.inputs["observations"]),
                        inventory=True,
                    )
                    before = json.loads((job / "geometry/inventory.json").read_text())
                    after = json.loads((check / "inventory.json").read_text())
                    if json.loads(
                        (job / "geometry/protected_scene.json").read_text()
                    ) != json.loads((check / "protected_scene.json").read_text()):
                        raise ValueError(
                            "Mesh edit changed protected materials, topology or animation"
                        )
                    if set(after) != set(before):
                        raise ValueError("Mesh publication changed room handles")
                    verify_geometry(
                        before, after, set(before) - {obj["id"]}, compare_materials=True
                    )
                    if json.loads((job / "geometry/joints.json").read_text()) != json.loads(
                        (check / "joints.json").read_text()
                    ):
                        raise ValueError(
                            "Mesh publication changed target materials or articulation"
                        )
                    expected = np.load(job / "expected_world.npz")
                    actual = np.load(check / f"{obj['id']}.npz")
                    xyz = expected["vertices"].copy()
                    if len(np.unique(np.sort(expected["faces"], axis=1), axis=0)) != len(
                        actual["faces"]
                    ):
                        raise ValueError("Triangle count changed during assembly")
                    # The assembler's explicit floor-grounding policy can add a vertical translation.
                    ground = json.loads((check / "grounding.json").read_text())
                    if ground is not None:
                        dz = ground - xyz[:, 2].min()
                        if abs(dz) > 0.001:
                            xyz[:, 2] += dz
                    av = actual["vertices"]
                    error = max(cKDTree(av).query(xyz)[0].max(), cKDTree(xyz).query(av)[0].max())
                    if error > 1e-5:
                        raise ValueError(f"World mesh differs after assembly: {error:.7f} metres")
                    result["world_error_m"] = float(error)
                finally:
                    shutil.copy2(source, original)
                    (room / "Room.py").write_text(old_room)
            for relative, path in copies.items():
                shutil.copy2(path, output / Path(relative).name)
            geometry = (
                Path(result["model"]).parent if obj["route"] == "procedural" else check
            ) / f"{obj['id']}.npz"
            with np.load(geometry, allow_pickle=False) as evaluated:
                np.savez_compressed(output / "world.npz", vertices=evaluated["vertices"])
            build_object_report(job, output / "preview", obj, result, seconds)
            row = {
                "id": obj["id"],
                "name": obj["name"],
                "parent_id": obj["parent_id"],
                "level": obj["level"],
                "status": "completed",
                "placement": result["placement"],
                "seconds": round(seconds, 2),
                "files": {k: file_sha256(output / Path(k).name) for k in copies},
            }
            if "world_error_m" in result:
                row["world_error_m"] = result["world_error_m"]
            row["world_sha256"] = file_sha256(output / "world.npz")
            row["report_sha256"] = file_sha256(output / "preview/report.json")
            parent = self.inputs["objects"].get(obj["parent_id"])
            if parent:
                row["parent_receipt"] = file_sha256(
                    self.work / "commits" / parent["name"] / "receipt.json"
                )
            write_json(output / "receipt.json", row)
            output.rename(dest)
            return row

    def _refine_one(self, obj, rows, source, resume):
        """Edit in a private room pinned to the exact receipts that produced its evidence."""
        import time

        from .objects.deform_object_meshes import SparseScan

        oid, parent = obj["id"], obj["parent_id"]
        commits = self.work / "commits"
        directory = self.work / "jobs" / obj["name"]
        directory.mkdir(parents=True, exist_ok=True)
        room = directory / "room"
        job = directory / "edit"
        baseline = directory / "source.json"
        if baseline.exists():
            saved = json.loads(baseline.read_text())
            if not resume or saved["source"] != source or saved["id"] != oid:
                raise ValueError(f"Stale working room for {obj['name']}")
            by_id = {r["id"]: r for r in rows}
            rows = [by_id[rid] for rid in saved["committed_ids"]]
            if any(
                file_sha256(commits / r["name"] / "receipt.json") != saved["receipts"][r["id"]]
                for r in rows
            ):
                raise ValueError(f"Source receipt changed for {obj['name']}")
        else:
            write_json(
                baseline,
                {
                    "source": source,
                    "id": oid,
                    "committed_ids": [r["id"] for r in rows],
                    "receipts": {
                        r["id"]: file_sha256(commits / r["name"] / "receipt.json") for r in rows
                    },
                },
            )
        if parent in self.inputs["objects"] and not any(
            r["id"] == parent and r["status"] == "completed" for r in rows
        ):
            raise ValueError(f"Parent {parent} is missing from the working room for {oid}")
        if room.exists():
            shutil.rmtree(room)
        self._working_room(room, rows)
        checkpoint = job / "verified_edit.json"
        dependency = {
            "source": source,
            "id": oid,
            "room": file_sha256(room / "Room.py"),
            "inputs": {r["id"]: r.get("report_sha256") for r in rows},
        }
        saved_edit = None
        frozen_session = False
        if job.exists():
            if not resume:
                raise FileExistsError("Unfinished object job; use --resume")
            if checkpoint.exists():
                saved_edit = json.loads(checkpoint.read_text())
                if saved_edit["dependency"] != dependency:
                    raise ValueError("Verified edit belongs to a different room revision")
                for name, digest in saved_edit["hashes"].items():
                    path = (job / name).resolve()
                    if not path.is_relative_to(job) or file_sha256(path) != digest:
                        raise ValueError(f"Changed verified object edit: {name}")
            elif (job / "session_receipt.json").is_file():
                from .objects.refine_procedural_objects import asset_files

                if (
                    obj["route"] != "procedural"
                    or json.loads((job / "job.json").read_text())["id"] != oid
                    or json.loads((job / "baseline.json").read_text())["files"] != asset_files(room)
                ):
                    raise ValueError("Frozen session belongs to a different object or room")
                frozen_session = True
            else:
                shutil.rmtree(job)
        started = time.monotonic()
        try:
            if saved_edit is None:
                if frozen_session:
                    from .objects.refine_procedural_objects import ProceduralObjectRefiner

                    result = ProceduralObjectRefiner.verify_completed_session(job)
                else:
                    result = self._edit_object(
                        job, room, None if rows else self.final / "room.blend", obj
                    )
                files = [Path(result["model"])]
                if obj["route"] == "procedural":
                    last_pass = Path(result.get("last_job", job))
                    recipe = json.loads((last_pass / "job.json").read_text())["recipe"]
                    files.append(last_pass / "room" / recipe)
                else:
                    files.append(job / "expected_world.npz")
                seconds = time.monotonic() - started
                write_json(
                    checkpoint,
                    {
                        "dependency": dependency,
                        "result": result,
                        "seconds": seconds,
                        "hashes": {str(f.relative_to(job)): file_sha256(f) for f in files},
                    },
                )
            else:
                result, seconds = saved_edit["result"], saved_edit["seconds"]
            print(f"    {obj['name']} · verify assembly and save object result", flush=True)
            row = self._record(obj, result, job, room, seconds)
        except SparseScan as exc:
            d = commits / obj["name"]
            d.mkdir()
            row = {
                "id": oid,
                "name": obj["name"],
                "status": "excluded_sparse_scan",
                "reason": str(exc),
            }
            if parent in self.inputs["objects"]:
                parent_name = self.inputs["objects"][parent]["name"]
                row["parent_receipt"] = file_sha256(commits / parent_name / "receipt.json")
            write_json(d / "receipt.json", row)
        shutil.rmtree(directory)
        return row

    def run(self, resume=False, targets=()):
        import tempfile
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

        with _lock_run(self.workspace):
            started = monotonic()
            print(
                f"[Scene refinement 1/3] {self.workspace.name} · verify background and object inputs",
                flush=True,
            )
            base = json.loads((self.final / "manifest.json").read_text())
            self.inputs = load_refinement_inputs(self.workspace / "scene_initialization/room")
            if (
                "background" not in base["completed"]
                or not base["background"]["geometry_passed"]
                or file_sha256(self.workspace / "scene_initialization/manifest.json")
                != base["source_sha256"]
            ):
                raise ValueError("Expected a verified background for this initialization")
            for rel, digest in base["products_sha256"].items():
                if file_sha256(self.final / rel) != digest:
                    raise ValueError(f"Background/refinement output changed: {rel}")
            order = plan_object_refinement(self.inputs)
            requested = plan_object_refinement(self.inputs, targets)
            if "objects" in base["completed"]:
                if not resume:
                    raise FileExistsError("Objects already refined; use --resume")
                published = {row["id"] for row in base["objects"]["objects"]}
                previous_background = set(base["objects"]["background_objects"])
                if published & previous_background or published | previous_background != set(order):
                    raise ValueError("Published refinement inventory differs from initialization")
                # Older publications kept wall-mounted asset subtrees in the background.
                # Their parent surface and all previously refined assets are already in this room.
                order = [oid for oid in order if oid in previous_background]
                requested = [oid for oid in requested if oid in previous_background]
                if not requested:
                    print(
                        f"  Requested objects already published · {len(published)} scene records verified",
                        flush=True,
                    )
                    return self.final
            verify_object_observations(self.inputs, requested)
            source = file_sha256(self.final / "manifest.json")
            self.work.mkdir(exist_ok=True)
            commits = self.work / "commits"
            commits.mkdir(exist_ok=True)
            marker = self.work / "progress.json"
            previous_seconds = 0.0
            timing_partial = False
            if marker.exists():
                saved = json.loads(marker.read_text())
                if not resume or saved["source"] != source or saved["settings"] != self.settings:
                    raise ValueError("Object work requires compatible --resume")
                previous_seconds = saved.get("elapsed_seconds", 0.0)
                timing_partial = (
                    saved.get("timing_partial", False)
                    or "elapsed_seconds" not in saved
                    or bool(saved.get("active") and not saved.get("error"))
                )

            def elapsed():
                return round(previous_seconds + monotonic() - started, 3)

            rows = []
            live = {}
            failed = {}

            def save(active=None, error=None):
                write_json(
                    marker,
                    {
                        "source": source,
                        "settings": self.settings,
                        "objects": rows,
                        "total": len(order),
                        "scheduled_ids": order,
                        "elapsed_seconds": elapsed(),
                        "timing_partial": timing_partial,
                        "active": active,
                        "error": error,
                        "active_objects": sorted(live.values()),
                        "failed_objects": dict(failed),
                    },
                )

            if not marker.exists():
                if any(commits.iterdir()):
                    raise ValueError("Missing source record for saved object work")
                save()
            for oid in order:
                obj = self.inputs["objects"][oid]
                receipt = commits / obj["name"] / "receipt.json"
                if receipt.is_file():
                    row = json.loads(receipt.read_text())
                    if (row["id"], row["name"]) != (oid, obj["name"]):
                        raise ValueError(f"Receipt identity changed for {oid}")
                    parent = next((r for r in rows if r["id"] == obj["parent_id"]), None)
                    if parent and row.get("parent_receipt") != file_sha256(
                        commits / parent["name"] / "receipt.json"
                    ):
                        raise ValueError(f"Parent receipt changed for {oid}")
                    if obj["parent_id"] in order and parent is None:
                        raise ValueError(f"Missing committed parent for {oid}")
                    if (
                        row["status"] == "completed"
                        and file_sha256(receipt.parent / "preview/report.json")
                        != row["report_sha256"]
                    ):
                        raise ValueError(f"Object report changed for {oid}")
                    rows.append(row)
            processed = {r["id"]: r["status"] for r in rows}
            pending = [oid for oid in requested if oid not in processed]
            finished = len(requested) - len(pending)
            obj_by_id = self.inputs["objects"]
            procedural = sum(obj_by_id[oid]["route"] == "procedural" for oid in requested)
            print(
                f"[Scene refinement 2/3] Refine {len(requested)} objects · {procedural} procedural, "
                f"{len(requested) - procedural} mesh · up to {self.workers} workers · "
                f"{finished} already processed",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=self.workers) as workers:
                while pending or live:
                    for oid in list(pending):
                        if len(live) >= self.workers:
                            break
                        obj = self.inputs["objects"][oid]
                        parent = obj["parent_id"]
                        if parent in order and parent not in processed:
                            continue
                        pending.remove(oid)
                        if parent in order and processed[parent] != "completed":
                            parent_name = self.inputs["objects"][parent]["name"]
                            row = {
                                "id": oid,
                                "name": obj["name"],
                                "status": "blocked",
                                "reason": f"Parent {parent_name}: {processed[parent]}",
                                "parent_receipt": file_sha256(
                                    commits / parent_name / "receipt.json"
                                ),
                            }
                            folder = commits / obj["name"]
                            folder.mkdir()
                            write_json(folder / "receipt.json", row)
                            rows.append(row)
                            processed[oid] = row["status"]
                            finished += 1
                            print(
                                f"  {finished}/{len(requested)} {obj['name']} · blocked · {row['reason']}",
                                flush=True,
                            )
                            continue
                        parent_name = obj_by_id[parent]["name"] if parent in obj_by_id else parent
                        print(
                            f"  Starting {obj['name']} · {obj['route']} · parent {parent_name or 'unresolved'}",
                            flush=True,
                        )
                        task = workers.submit(
                            self._refine_one,
                            obj,
                            tuple(rows),
                            source,
                            resume,
                        )
                        live[task] = oid
                    save(
                        ", ".join(sorted(live.values())) or None,
                        "; ".join(failed.values()) or None,
                    )
                    if not live:
                        if pending and not failed:
                            raise ValueError(f"Unreachable dependencies: {pending}")
                        break
                    done, _ = wait(live, timeout=30, return_when=FIRST_COMPLETED)
                    for task in done:
                        oid = live.pop(task)
                        try:
                            row = task.result()
                        except (
                            Exception
                        ) as exc:  # Report worker failures after independent branches finish.
                            failed[oid] = f"{self.inputs['objects'][oid]['name']}: {exc}"
                            print(f"[Scene refinement] Failed {failed[oid]}", flush=True)
                        else:
                            rows.append(row)
                            processed[oid] = row["status"]
                            finished += 1
                            print(
                                f"  {finished}/{len(requested)} {row['name']} · {row['status']}"
                                + (f" · {row['reason']}" if row.get("reason") else ""),
                                flush=True,
                            )
            if failed:
                error = "; ".join(failed.values())
                save(error=error)
                raise RuntimeError(error)
            rows.sort(key=lambda row: order.index(row["id"]))
            if any(row["status"] == "blocked" for row in rows):
                save(
                    error="Some targets are blocked by their parent. Their original assets are retained."
                )
                return marker
            if len(processed) == len(order):
                try:
                    print(
                        "[Scene refinement 3/3] Assemble, bake and verify the full room", flush=True
                    )
                    save("room_export")
                    with tempfile.TemporaryDirectory(dir=self.work) as private:
                        room = Path(private) / "room"
                        self._working_room(room, rows)
                        return self._publish(room, rows, base, elapsed, timing_partial)
                except Exception as exc:
                    save("room_export", str(exc))
                    raise
            save()
            return marker

    def _publish(self, room, rows, base, elapsed, timing_partial):
        """Build and verify one final room and atomically exchange the complete directory on Linux."""
        import tempfile

        from .room.rebuild_room import export_refined_room

        blender = self.settings["blender"]
        with tempfile.TemporaryDirectory(dir=self.work) as stage:
            stage = Path(stage)
            candidate = stage / "publication"
            candidate.mkdir()
            from .room.save_refinement_checkpoint import ignore_browsing_indexes

            shutil.copytree(
                self.final / "previews", candidate / "previews", ignore=ignore_browsing_indexes
            )
            for row in rows:
                if row["status"] == "completed":
                    shutil.copytree(
                        self.work / "commits" / row["name"] / "preview",
                        candidate / "previews/objects" / row["name"],
                    )
            export_refined_room(
                room,
                stage,
                candidate,
                blender,
                self.inputs["observations"],
                list(self.inputs["objects"]),
                rows,
                self.work / "commits",
                previous_blend=self.final / "room.blend"
                if "objects" in base["completed"]
                else None,
            )
            room.rename(candidate / "room")
            if any(row["status"] == "blocked" for row in rows):
                raise ValueError("Full object publication is blocked by an unresolved parent edit")
            previous = base.get("objects", {}).get("objects", [])
            merged = {row["id"]: row for row in previous}
            merged.update(
                (row["id"], {k: v for k, v in row.items() if k != "files"}) for row in rows
            )
            if "objects" not in base["completed"]:
                base["completed"].append("objects")
            base["objects"] = {
                "objects": [merged[oid] for oid in plan_object_refinement(self.inputs)],
                "background_objects": self.inputs["refinement_order"]["background"],
            }
            reports = [
                json.loads(
                    (candidate / "previews/objects" / row["name"] / "report.json").read_text()
                )
                for row in merged.values()
                if row["status"] == "completed"
            ]
            usage = [
                u
                for r in reports
                for u in (r["usage"] if isinstance(r["usage"], list) else [r["usage"]])
            ]
            counts = {
                k: sum((u or {}).get(k, 0) for u in usage)
                for k in (
                    "input_tokens",
                    "cached_input_tokens",
                    "cache_write_input_tokens",
                    "output_tokens",
                    "reasoning_output_tokens",
                )
            }
            base["products_sha256"] = {
                str(p.relative_to(candidate)): file_sha256(p)
                for p in candidate.rglob("*")
                if p.is_file()
            }
            seconds = elapsed()
            prior = base["runtime"]["steps"].get("Object refinement", {})
            base["runtime"]["steps"]["Object refinement"] = {
                "status": "complete",
                "timing_basis": prior.get("timing_basis", "active_wall_clock"),
                "timing_partial": timing_partial
                or prior.get("timing_partial", False)
                or bool(prior and not prior.get("timing_basis")),
                "seconds": seconds + (prior.get("seconds", 0) if prior.get("timing_basis") else 0),
                **counts,
                "incomplete": any(not u for u in usage),
            }
            base["runtime"]["seconds"] = sum(
                step.get("seconds", 0) for step in base["runtime"]["steps"].values()
            )
            write_json(candidate / "manifest.json", base)
            # Both names stay usable across a crash, even between directory exchange and cleanup.
            from .room.save_refinement_checkpoint import carry_checkpoints

            carry_checkpoints(self.final, candidate)
            publish_directory(candidate, self.final, exchange=True)
        shutil.rmtree(self.work)
        print(f"[Scene refinement] Object refinement · {seconds:.1f}s elapsed", flush=True)
        return self.final

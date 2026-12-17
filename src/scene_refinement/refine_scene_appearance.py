"""Refine and independently reopen a cumulative GAMES room with a replayable appearance recipe."""

import ast
import asyncio
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from utils.store_artifacts import file_sha256, link_or_copy, publish_directory, write_json
from utils.store_artifacts import lock_directory as _lock_run
from utils.store_artifacts import read_json as read

from .appearance.prepare_appearance_inputs import run_blender
from .appearance.refine_multiview_room import UPSTREAM_REVISION, MultiviewAppearance
from .room.rebuild_room import english_blender_command, room_export_boundary
from .room.save_refinement_checkpoint import ignore_browsing_indexes


def fixture_measurements(path, current_ids):
    """Convert predicted metric Z-up fixture boxes without moving the observed points."""
    labels = {
        "lamp",
        "ceiling_lamp",
        "table_lamp",
        "floor_lamp",
        "desk_lamp",
        "wall_lamp",
        "ceiling_light",
        "overhead_light",
        "recessed_light",
        "track_light",
        "pendant_lamp",
        "wall_light",
        "light_fixture",
        "light_panel",
        "sconce",
        "chandelier",
        "pendant_light",
        "spotlight",
    }
    fixtures = []
    for row in read(path)["objects"]:
        category = row["label"].casefold().replace(" ", "_").replace("-", "_")
        if category not in labels:
            continue
        box = row["obb"]
        center = np.asarray(box["centroid"])
        axes = np.asarray(box["normalizedAxes"]).reshape(3, 3)
        dimensions = np.asarray(box["axesLengths"])
        vertical = int(np.argmax(abs(axes[:, 2])))
        horizontal = sorted((i for i in range(3) if i != vertical), key=lambda i: -dimensions[i])
        length, width = horizontal
        axis = axes[length].copy()
        if axis[np.argmax(abs(axis))] < 0:
            axis *= -1
        footprint = [
            center
            + a * axes[length] * dimensions[length] / 2
            + b * axes[width] * dimensions[width] / 2
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        key = str(row["id"])
        cloud = (path.parent / row["point_cloud"]).resolve()
        if not cloud.is_relative_to(path.parent.resolve()):
            raise ValueError(f"Invalid fixture cloud for {key}")
        fixtures.append(
            dict(
                id=key,
                category=category,
                center_z_up_m=center.tolist(),
                bounds_z_up_m=[box["min"], box["max"]],
                footprint_z_up_m=np.asarray(footprint).tolist(),
                long_axis_z_up_unsigned=axis.tolist(),
                size_m=dimensions[[length, width, vertical]].tolist(),
                present_in_current_layout=key in current_ids,
                emission_state="unknown_verify_originals",
                point_cloud=str(cloud),
            )
        )
    return dict(fixtures=fixtures, source=str(path), coordinate_system="Blender Z-up metres")


def observation_views(manifest):
    frames = []
    for frame in read(manifest)["frames"]:
        if frame["split"] != "train":
            raise ValueError("Appearance evidence must come from the selected training views")
        row = dict(
            frame,
            frame_id=frame["frame_index"],
            depth=str(manifest.parent / frame["depth"]),
        )
        if frame.get("mask"):
            row["mask"] = str(manifest.parent / frame["mask"])
        frames.append(row)
    return frames


def verify_saved_views(check, current_result):
    """Compare decoded pixels and saved camera settings against the adopted batch."""
    from PIL import ImageChops

    for v in check["views"]:
        prior = next(x for x in current_result["views"] if x["frame_id"] == v["frame_id"])
        with Image.open(prior["render"]) as x, Image.open(v["render"]) as y:
            if x.size != y.size or any(hi for _, hi in ImageChops.difference(x, y).getextrema()):
                raise ValueError(
                    f"Saved blend differs from the adopted render at frame {v['frame_id']}"
                )
    if check["loaded_render_settings"] != current_result["render_settings"]:
        raise ValueError("Reopened blend changed the active camera or rendering configuration")


def write_editable_recipe(room, edits, source_surfaces, preview_view, render_settings):
    """Replay the adopted edits before Room.py exports, using paths relative to the editable room."""
    folder = room / "appearance"
    folder.mkdir()
    applied = []
    for edit in edits:
        operations = []
        for operation in edit["materials"]:
            op = dict(operation)
            op.pop("source_record", None)
            op.pop("initial_blend", None)
            if op.get("files"):
                files = {}
                for key, path in op["files"].items():
                    img = Path(path)
                    dest = folder / "textures" / (file_sha256(img) + img.suffix)
                    dest.parent.mkdir(exist_ok=True)
                    if not dest.exists():
                        link_or_copy(img, dest)
                    files[key] = str(dest.relative_to(folder))
                op["files"] = files
            operations.append(op)
        applied.append(dict(materials=operations, lighting=edit["lighting"]))
    for batch in applied:
        for op in batch["materials"]:
            if "map" in op:
                img = Path(op["map"])
                dest = folder / "textures" / (file_sha256(img) + img.suffix)
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    link_or_copy(img, dest)
                op["map"] = str(dest.relative_to(folder))
    touched = {op["surface_id"] for batch in applied for op in batch["materials"]}
    for batch in applied:
        for lighting in batch["lighting"]:
            for emitter in lighting.get("emissive_surfaces", []):
                touched.update(emitter["surfaces"])
    surfaces = [surface for surface in source_surfaces if surface["id"] in touched]
    write_json(
        folder / "recipe.json",
        dict(
            edits=applied,
            surfaces=surfaces,
            preview_view={
                key: preview_view[key]
                for key in (
                    "frame_id",
                    "K",
                    "image_size",
                    "camera_to_world_cv_source_z_up",
                )
            },
            **render_settings,
        ),
    )
    script = room / "Room.py"
    text = script.read_text()
    _, export = room_export_boundary(ast.parse(text))
    indent = " " * export.col_offset
    lines = text.splitlines(keepends=True)
    lines.insert(
        export.lineno - 1,
        indent
        + "from scene_refinement.blender.apply_scene_appearance import replay_room_appearance\n"
        + indent
        + "replay_room_appearance(os.path.join(HERE, 'appearance'))\n",
    )
    text = "".join(lines)
    text = text.replace(
        'o.type in {"MESH", "EMPTY"}', 'o.type in {"MESH", "EMPTY", "LIGHT"}'
    ).replace("export_lights=False", "export_lights=True")
    script.unlink()
    script.write_text(text)


class AppearanceRefiner:
    """Refine a verified room using shared-camera calibration and independent visual comparisons."""

    def __init__(self, workspace: Path, blender: str, settings: dict):
        self.workspace = workspace.resolve()
        self.blender = blender
        self.root = self.workspace / ".appearance-work"
        settings = {"max_rounds": 5, **settings}
        self.settings = settings
        if (
            type(settings.get("max_rounds")) is not int
            or type(settings.get("max_views")) is not int
        ):
            raise ValueError("Expected integral round and camera limits")
        if settings.get("workflow") != "multiview" or settings.get("search_policy") != "visual":
            raise ValueError("Appearance refinement requires multiview visual selection")
        if not 1 <= settings["max_rounds"] <= 5 or not 2 <= settings["max_views"] <= 12:
            raise ValueError("Expected 1..5 rounds and 2..12 calibrated cameras")
        device = settings.get("render_device", "CPU")
        if device not in ("CPU", "OPTIX"):
            raise ValueError("Appearance render_device must be CPU or OPTIX")
        self.render_settings = dict(
            samples=settings["samples"],
            max_size=settings["max_size"],
            render_device=device,
        )

    def source(self, preview):
        stage = self.workspace / "scene_refinement"
        state = read(stage / "manifest.json")
        if "contacts" in state.get("completed", []):
            root = stage
            files = state["products_sha256"]
        elif preview:
            from .room.save_refinement_checkpoint import RefinementCheckpoints

            root = self.workspace / ".contact-preview"
            checkpoint = RefinementCheckpoints(self.workspace).preview_input("contacts")
            if checkpoint:
                return checkpoint
            contact = read(root / "previews/contacts/report.json")
            if (
                contact["source_sha256"] != file_sha256(stage / "manifest.json")
                or contact["input_step"] != "completion"
            ):
                raise ValueError("The contact preview is stale or does not include completion")
            files = contact["verified_files"]
            work = self.workspace / ".completion-work"
            candidate = contact.get("completion_candidate")
            if candidate:
                for name, key in (
                    ("review.json", "review_sha256"),
                    ("candidates.json", "candidates_sha256"),
                    ("candidate/Room.py", "recipe_sha256"),
                ):
                    if file_sha256(work / name) != candidate[key]:
                        raise ValueError(f"Completion candidate changed: {name}")
            elif contact.get("completion_receipt") != file_sha256(work / "delivery.json"):
                raise ValueError("Completion receipt changed")
        else:
            raise ValueError(
                "Publish contact correction before adopting appearance; select preview for a verified candidate"
            )
        for path, expected in files.items():
            if file_sha256(root / path) != expected:
                raise ValueError(f"Appearance source changed: {path}")
        return root

    def run(self, *, preview=False, resume=False):
        """Resolve GAMES evidence and execute the fixed upstream multiview controller."""

        with _lock_run(self.workspace):
            mode = "Resume" if resume else "Start"
            print(
                f"[Scene refinement · Appearance] {mode} {self.workspace.name} · "
                f"up to {self.settings['max_rounds']} rounds · {self.render_settings['render_device']}",
                flush=True,
            )
            published = self.workspace / (".appearance-preview" if preview else "scene_refinement")
            if (
                preview
                and not (published / "previews/appearance/report.json").is_file()
                and not (self.root / "run.json").is_file()
            ):
                from .room.save_refinement_checkpoint import RefinementCheckpoints

                checkpoint = RefinementCheckpoints(self.workspace).preview_input("appearance")
                if checkpoint:
                    if not resume:
                        raise FileExistsError(
                            "Appearance already finished; use --resume to verify the checkpoint"
                        )
                    report = read(checkpoint / "previews/appearance/report.json")
                    if (
                        report["source_sha256"] != file_sha256(self.source(True) / "room.blend")
                        or report.get("upstream_revision") != UPSTREAM_REVISION
                        or report.get("render_device", "CPU")
                        != self.render_settings["render_device"]
                        or report.get("round_budget") != self.settings["max_rounds"]
                    ):
                        raise ValueError(
                            "Appearance checkpoint settings or source differ from the requested run"
                        )
                    return checkpoint
            if resume and (published / "previews/appearance/report.json").exists():
                report = read(published / "previews/appearance/report.json")
                if report.get("upstream_revision") != UPSTREAM_REVISION:
                    raise ValueError(
                        "Published appearance comes from a different workflow revision"
                    )
                if not all(
                    file_sha256(published / name) == sha
                    for name, sha in report["verified_files"].items()
                ):
                    raise ValueError("A published appearance product has changed")
                if report.get("round_budget") != self.settings["max_rounds"]:
                    raise ValueError("Published appearance used a different round limit")
                if report.get("render_device", "CPU") != self.render_settings["render_device"]:
                    raise ValueError("Published appearance used a different render device")
                if preview:
                    if file_sha256(self.source(True) / "room.blend") != report["source_sha256"]:
                        raise ValueError(
                            "The appearance preview refers to an earlier contact result"
                        )
                else:
                    manifest = read(published / "manifest.json")
                    report_name = "previews/appearance/report.json"
                    if "appearance" not in manifest["completed"] or manifest["products_sha256"].get(
                        report_name
                    ) != file_sha256(published / report_name):
                        raise ValueError(
                            "Published appearance is missing its verified manifest entry"
                        )
                return published
            source = self.source(preview)
            if self.root.exists() or self.root.is_symlink():
                if not resume:
                    raise FileExistsError(
                        "Appearance work exists; use --resume to restart from contacts"
                    )
                if not (self.root / "run.json").is_file():
                    raise ValueError(f"Unrecognized appearance work directory: {self.root}")
                if self.root.is_symlink():
                    self.root.unlink()
                else:
                    shutil.rmtree(self.root)
            self.root.mkdir()
            state = self.root / "run.json"
            write_json(state, {})
            parsing = self.workspace / "scene_parsing"
            manifest = parsing / "observations/manifest.json"
            graph = parsing / "graph.json"
            instances = parsing / "evidence/instances/manifest.json"
            frames = observation_views(manifest)
            nodes = read(graph)["nodes"]
            layout = read(source / "scene_layout.json")
            assets = read(source / "room/manifest.json")
            owned = {str(x.get("maps_to_prim") or x["object"]) for x in assets["assets"]}
            owned.update(x["id"] for x in assets.get("completion_assets", []))
            current_ids = {x["id"] for x in layout["objects"]}
            fixtures = fixture_measurements(instances, current_ids)
            paths = {
                manifest,
                graph,
                instances,
                source / "room.blend",
                source / "scene_layout.json",
                source / "room/manifest.json",
                source / "previews/contacts/report.json",
            }
            paths.update(Path(v[k]) for v in frames for k in ("image", "depth", "mask") if v.get(k))
            paths.update(Path(f["point_cloud"]) for f in fixtures["fixtures"])
            inputs = {str(p): file_sha256(p) for p in sorted(paths)}
            options = self.settings
            args = SimpleNamespace(
                workspace=self.workspace,
                blender=self.blender,
                model=options["model"],
                appearance_reasoning_effort=options["reasoning_effort"],
                appearance_render_device=self.render_settings["render_device"],
                appearance_search_policy="visual",
                appearance_samples=options["samples"],
                appearance_max_size=options["max_size"],
                appearance_max_views=options["max_views"],
                appearance_material_workers=options["material_workers"],
                appearance_max_refinement_rounds=options["max_rounds"] - 1,
                appearance_token_budget=options["token_budget"],
                appearance_allow_partial=preview,
                appearance_residual_targets=None,
                appearance_auto_color_response=True,
                appearance_auto_exposure=True,
                appearance_step_budget=24,
                appearance_timeout_seconds=options["timeout_seconds"],
            )
            contact = read(source / "previews/contacts/report.json")
            binding = dict(
                stage=str(self.root),
                workspace=str(self.workspace),
                reference_root=str(parsing),
                nodes=nodes,
                levels={n["id"]: n["level"] for n in nodes},
                views=frames,
                inputs=inputs,
                blend=str(source / "room.blend"),
                layout=str(source / "scene_layout.json"),
                partial_objects=[],
                background_ids=sorted(current_ids - owned),
                light_fixture_measurements=fixtures,
                upstream_status="needs_review"
                if (
                    contact.get("accepted") is False
                    or contact.get("completion_quality") == "needs_review"
                    or (contact.get("completion_candidate") or {}).get("quality") == "needs_review"
                )
                else "verified",
            )
            result = asyncio.run(MultiviewAppearance(args, binding).run())
            if result:
                saved = read(state)["appearance"]
                reason = (
                    saved.get("reason")
                    or (saved.get("stop_condition") or {}).get("kind")
                    or "incomplete run"
                )
                raise RuntimeError(f"Appearance paused: {reason}")
            print(
                "[Scene refinement · Appearance] Verify saved renders and rebuild the editable room",
                flush=True,
            )
            return self.publish_room(source, preview)

    def publish_room(self, source, preview):
        """Resolve the chosen checkpoint's complete edit history before verifying editable delivery."""
        record = read(self.root / "run.json")["appearance"]
        output = self.root / "delivery"
        current = self.root / "current"
        selected = read(self.root / "views.json")
        inventory = read(self.root / "inventory.json")
        report = read(self.root / "progress.json")
        delivery = read(output / "index.json")
        chain = []
        checkpoint = (self.root / record["working"]).resolve()
        seen = set()
        while checkpoint != (source / "room.blend").resolve():
            if checkpoint in seen or not checkpoint.is_relative_to(self.root.resolve()):
                raise ValueError(f"Unresolved appearance recipe parent: {checkpoint}")
            seen.add(checkpoint)
            request = read(checkpoint.parent / "request.json")
            if Path(request["save_blend"]).resolve() != checkpoint:
                raise ValueError(f"The recorded operation did not save {checkpoint}")
            lights = [request["lighting"]] if request.get("lighting") else []
            # Exposure fitting can save a second time to the same candidate.
            exposure_request = checkpoint.parent.parent / "exposure_search/save/request.json"
            if exposure_request.is_file():
                exposure = read(exposure_request)
                if (
                    Path(exposure["blend"]).resolve() != checkpoint
                    or Path(exposure["save_blend"]).resolve() != checkpoint
                    or exposure.get("materials")
                ):
                    raise ValueError(f"Exposure adjustment does not belong to {checkpoint}")
                lights.append(exposure["lighting"])
            chain.append(dict(materials=request.get("materials", []), lighting=lights))
            checkpoint = Path(request["blend"]).resolve()
        report.update(
            current=str(current),
            blend=str(output / "room.blend"),
            edits=list(reversed(chain)),
            unresolved=delivery["unresolved"],
            unverified_targets=delivery["unverified_targets"],
            visual_acceptance=delivery["visual_acceptance"],
            masked_restoration=delivery.get("masked_surface_restoration"),
            reason=delivery["review_end_reason"],
            started_at=record["started_at"],
            adopted_blend=str(self.root / record["working"]),
            output_glb=str(output / "room.glb"),
            source_sha256=record["inputs"][str(source / "room.blend")],
        )
        return self.deliver(report, source, inventory, selected, preview)

    def deliver(self, state, source, inventory, selected, preview):
        """Publish the exact serialized edit, its repeatable recipe, and registered comparison frames."""
        import tempfile

        current = Path(state["current"])
        blend = Path(state["blend"])
        glb = Path(state["output_glb"])
        destination = self.workspace / (".appearance-preview" if preview else "scene_refinement")
        if preview and destination.exists():
            raise FileExistsError(f"Existing appearance preview: {destination}")
        views = selected["views"]
        frame_ids = [selected["fit_frames"][0], selected["fit_frames"][-1]]
        reference_views = [view for view in views if view["frame_id"] in frame_ids]
        verification_settings = {**self.render_settings, "render_device": "CPU"}
        current_result = read(current / "result.json")
        if self.render_settings["render_device"] == "OPTIX":
            # OptiX can differ by one quantization level on a repeat of the same file.
            # Compare all serialized scenes on the deterministic CPU reference renderer.
            reference_dir = self.root / "readback/reference"
            current_result = run_blender(
                dict(
                    blend=state["adopted_blend"],
                    geometry=inventory["geometry"],
                    views=reference_views,
                    render_dir=str(reference_dir),
                    **verification_settings,
                ),
                reference_dir,
                self.blender,
            )
        check = run_blender(
            dict(
                blend=str(blend),
                geometry=inventory["geometry"],
                verify_glb=str(glb),
                views=reference_views,
                render_dir=str(self.root / "readback"),
                **verification_settings,
            ),
            self.root / "readback",
            self.blender,
        )
        published_settings = read(self.root / "publish/result.json")["render_settings"]
        current_result = {**current_result, "render_settings": published_settings}
        verify_saved_views(check, current_result)
        with tempfile.TemporaryDirectory(prefix=".appearance-delivery-", dir=self.workspace) as tmp:
            output = Path(tmp) / "publication"
            if preview:
                output.mkdir()
                shutil.copytree(source / "room", output / "room", copy_function=link_or_copy)
                link_or_copy(source / "scene_layout.json", output / "scene_layout.json")
            else:
                shutil.copytree(
                    source,
                    output,
                    copy_function=link_or_copy,
                    ignore=ignore_browsing_indexes,
                )
                for name in ("room.blend", "room.glb"):
                    (output / name).unlink()
            link_or_copy(blend, output / "room.blend")
            link_or_copy(glb, output / "room.glb")
            room = output / "room"
            write_editable_recipe(
                room,
                state["edits"],
                inventory["surfaces"],
                next(v for v in views if v["frame_id"] == selected["fit_frames"][0]),
                self.render_settings,
            )
            rebuilt = Path(tmp) / "rebuild"
            rebuilt.mkdir()
            entry = room / "Room.py"
            command = english_blender_command(
                [
                    self.blender,
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(entry),
                    "--python-expr",
                    "import sys,os;sys.stdout.flush();os._exit(0)",
                    "--",
                    str(self.workspace / "scene_parsing/observations/manifest.json"),
                    str(room),
                    str(rebuilt / "Room.glb"),
                ]
            )
            with (self.root / "readback/rebuild.log").open("w") as stream:
                subprocess.run(
                    command,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=1200,
                    check=True,
                )
            compiled = run_blender(
                dict(
                    blend=str(rebuilt / "Room.blend"),
                    geometry=inventory["geometry"],
                    geometry_reference_blend=state["adopted_blend"],
                    verify_glb=str(rebuilt / "Room.glb"),
                    views=reference_views,
                    render_dir=str(rebuilt),
                    **verification_settings,
                ),
                self.root / "readback/rebuilt",
                self.blender,
            )
            verify_saved_views(compiled, current_result)
            pictures = output / "previews/appearance"
            pictures.mkdir(parents=True)
            for frame in frame_ids:
                for label, directory in (
                    ("before", self.root / "baseline"),
                    ("after", current),
                ):
                    img = next(
                        v["render"]
                        for v in read(directory / "result.json")["views"]
                        if v["frame_id"] == frame
                    )
                    with Image.open(img) as image:
                        image.convert("RGB").save(pictures / f"{label}_{frame}.webp", quality=94)
            report = {
                key: state.get(key)
                for key in (
                    "source_quality",
                    "render_device",
                    "visual_acceptance",
                    "round",
                    "phase",
                    "tasks",
                    "cursor",
                    "unverified_targets",
                    "masked_restoration",
                    "round_budget",
                    "decisions",
                    "before",
                    "after",
                    "unresolved",
                    "input_tokens",
                    "output_tokens",
                    "sessions",
                    "usage_incomplete",
                    "seconds",
                    "source_sha256",
                )
            }
            report.update(
                status="complete",
                preview=preview,
                frames=frame_ids,
                readback={
                    "meshes": len(check["glb_readback"]["mesh_error_m"]),
                    "max_mesh_error_m": max(
                        check["glb_readback"]["mesh_error_m"].values(), default=0.0
                    ),
                    "pixel_reference_device": "CPU",
                    "reopened_pixels_verified": frame_ids,
                    "editable_room_pixels_verified": frame_ids,
                },
            )
            report.update(
                workflow="multiview",
                upstream_revision=UPSTREAM_REVISION,
                reason=state.get("reason"),
                verified_files={
                    str(p.relative_to(output)): file_sha256(p)
                    for p in output.rglob("*")
                    if p.is_file() and p != output / "manifest.json"
                },
            )
            report["seconds"] = round(time.time() - state["started_at"], 1)
            write_json(pictures / "report.json", report)
            if self.source(preview) != source:
                raise ValueError("Appearance source changed during refinement")
            if not preview:
                manifest = read(source / "manifest.json")
                manifest["completed"].append("appearance")
                manifest["appearance"] = {
                    "report": "previews/appearance/report.json",
                    "visual_acceptance": "needs_review",
                }
                runtime = manifest.setdefault("runtime", {"steps": {}})
                steps = runtime["steps"]
                steps["Material and lighting"] = {
                    "status": "complete",
                    "timing_basis": "run_window",
                    "seconds": report["seconds"],
                    "input_tokens": report["input_tokens"],
                    "output_tokens": report["output_tokens"],
                    "incomplete": report["usage_incomplete"],
                }
                runtime["seconds"] = (
                    round(sum(row["seconds"] for row in steps.values()), 3)
                    if all(row.get("seconds") is not None for row in steps.values())
                    else None
                )
                report_name = "previews/appearance/report.json"
                manifest["products_sha256"] = {
                    **report["verified_files"],
                    report_name: file_sha256(output / report_name),
                }
                write_json(output / "manifest.json", manifest)
                from .room.save_refinement_checkpoint import carry_checkpoints

                carry_checkpoints(source, output)
                publish_directory(output, destination, exchange=True)
            else:
                output.rename(destination)
        return destination

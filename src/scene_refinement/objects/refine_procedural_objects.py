"""Refine one procedural asset with calibrated measurements and an independently frozen inspection."""

import ast
import math
import shutil
import subprocess
from pathlib import Path

from agent.run_codex_session import CodexHarness, SessionResult, SessionSpec
from utils.store_artifacts import file_sha256
from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_stage_record as write_json

from ..room.rebuild_room import english_blender_command
from ..room.render_observations import extract_object_geometry, render_object_context
from ..tools import scene_tool_arguments

PROMPT = """Refine ONLY the existing procedural object @TARGET@ against calibrated real photographs and depth, in ONE correction pass within ONE session. Work alone; do not start other agents or model sessions.

CURRENT STATE AND EVIDENCE
The cumulative room is @ROOM@; your report directory is @JOB@. Read Room.md, Room.py (especially SHELL.objects['@ID@']), Objects/Procedural/@TARGET@/object.py and object.md. Existing dimensions/specifications are estimates, not measurements. Ignore old reference-image paths in object.md.
Read @JOB@/job.json and @JOB@/views.json. Open ALL supplied ORIGINAL photographs and ALL initial outline overlays under @JOB@/views/before. These are crop-selected full undistorted frames, with matching depth and calibration. Do not use generated reference images, segmented point clouds, scan meshes, old experiments or other repositories. Do not read upstream modeling stages. The calibrated outline overlays show the target in orange and its read-only parent in muted blue, with their mutual occlusion. Use the actual visible parent surface as context; do not move the parent or children.

COORDINATES AND MEASUREMENT
World coordinates are Z-up metres. Each view supplies K, image_size and camera_to_world_cv_source_z_up; OpenCV camera axes are X right,Y down,Z forward. Depth is uint16 millimetres, zero invalid, positive camera Z. See depth_source for provenance: mesh-rendered depth is NOT sensor depth or an object mask.
A valid original pixel (u,v), Z metres maps to c2w @ [(u-cx)*Z/fx,(v-cy)*Z/fy,Z,1]. First surfaces may belong to foreground objects, contents or walls. Visually select trustworthy target surfaces and landmarks; exclude mixed edge patches and invalid depth. Never force a hidden edge to an occluder's depth. Record uncertainty for concealed dimensions and insufficient depth coverage.
Use sample_depth_regions, fit_surfaces and measure_landmarks when useful. Choose regions, patch size and fitting constraints according to evidence; no fixed 9x9 patch or mandatory plane fit. Plane residuals and overlay colours are diagnostic, not proof of target identity or absolute accuracy. Limited calculation scripts may be saved in @JOB@/scratch when tools do not cover a necessary calculation; do not reimplement rendering or edit tool/framework files.

EDIT SCOPE
Correct measured assembled width/depth/height, world position/yaw, internal proportions, visible structural parts and spacing. Preserve semantic identity, meaningful existing joints/axes and animation organization. Compare at frame 0 (rest). Do not add loose contents or unrelated objects. No material, texture, lighting, camera, background or scene-graph edits.
Edit ONLY Objects/Procedural/@TARGET@/object.py and ONLY the target's center/size/yaw in Room.py. Preserve all other executable Room.py code and SHELL entries. Other objects INCLUDING CHILDREN keep current WORLD geometry/placement, even if temporarily floating or overlapping. Do not distort the target to accommodate unrefined neighbours.
RoomScene.build performs the original fitting and assembly. Changing source overall dimensions alone may be cancelled by target-box fitting; synchronize source part proportions and SHELL target size. Read hardcoded part coordinates and articulation positions, not just top-level dimension constants. Use measured center.z where appropriate; do not change grounding/fitting policy.

ONE-PASS ORDER
1. Before editing, inspect all original photographs and baseline overlays, measure major geometry and placement, then write @JOB@/scratch/measurements.md or measurements.json. Include selected original pixels/regions, equations/tool results, world coordinates, uncertainty and one coherent correction plan. Multiple read-only measurement calls are allowed.
2. Apply ONE coherent correction to the two allowed source locations. Multiple writes and syntax checks preparing the same correction are allowed before observation. No trial candidate Blender builds/renders through shell. If no correction is justified, leave source unchanged and explain.
3. Call inspect_object for ONE successful post-edit observation. It rebuilds the target and current room, checks protected geometry and joints, and returns calibrated outline_overlay, overlay_50 and depth_context images. Allow the tool time to finish. If target construction fails with a Python execution error (missing/wrong argument, undefined name, etc.) BEFORE any post-edit views exist, read the error and observation.json. When retryable=true, repair ONLY the implementation error and call inspect_object again, at most THREE construction attempts total. Keep Room.py, measured dimensions/placement and the correction plan unchanged; no remeasurement or geometric redesign. Scope/material/joint failures, timeouts, and non-retryable errors must stop. A failed build is not a completed refinement pass.
4. After the first successful observation, open ALL post-edit views. DO NOT EDIT MODEL/ROOM AGAIN, call inspection again, or rebuild alternative candidates. Record residual errors honestly and finish. The outer runner independently rebuilds the same frozen source before publishing the single latest scene; this is not another correction session.

Depth_context: amber=model behind measured first scene surface; pink=in front; green=within 3cm. This is NOT a target mask or an accuracy acceptance threshold. A target-only outline crossing foreground contents does not authorize deleting/shrinking occluded structure.

OUTPUT
Give concise progress updates: measurements, correction plan, final observation. Save notes/scripts only in @JOB@/scratch. Write @JOB@/SUMMARY.md with before/after geometry and placement, evidence, remaining problems and uncertainty. Do not claim hidden geometry is exact or that all scene objects are repaired. No language restriction. Finish after first successful pass review; the runner records logs, time and token counts.
"""


def room_contract(path, target):
    tree = ast.parse(Path(path).read_text())
    assignments = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SHELL" for t in n.targets)
    ]
    if len(assignments) != 1:
        raise ValueError("Expected exactly one literal SHELL")
    node = assignments[0]
    if len(node.targets) != 1:
        raise ValueError("SHELL must have one assignment target")
    shell = ast.literal_eval(node.value)
    box = shell["objects"][target]
    placement = {key: box.pop(key) for key in ("center", "size", "yaw")}
    if len(placement["center"]) != 3 or len(placement["size"]) != 3:
        raise ValueError("Expected 3D center and size")
    values = [*placement["center"], *placement["size"], placement["yaw"]]
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values
    ):
        raise ValueError("Non-finite placement")
    if min(placement["size"]) <= 0:
        raise ValueError("Size must be positive")
    tree.body.remove(node)
    return {"code": ast.dump(tree, include_attributes=False), "shell": shell}, placement


def material_contract(path):
    tree = ast.parse(Path(path).read_text())
    names = ("make_plain_material", "make_pbr_material")
    return [
        ast.dump(n, include_attributes=False)
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in names)
        or (
            isinstance(n, ast.Assign)
            and any(
                isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in names
                for c in ast.walk(n)
            )
        )
    ]


def literal_parameters(path):
    values = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names, value = [node.target.id], node.value
        else:
            continue
        try:
            evaluated = ast.literal_eval(value)
        except (ValueError, TypeError):
            continue
        for name in names:
            values[name] = evaluated
    return values


def asset_files(room):
    return {
        str(p.relative_to(room)): file_sha256(p)
        for p in room.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }


def check_scope(job):
    """Validate the target-only AST and file permissions, including the first successful inspection."""
    spec = read(job / "job.json")
    room = job / "room"
    baseline = read(job / "baseline.json")
    contract, placement = room_contract(room / "Room.py", spec["id"])
    if contract != baseline["contract"]:
        raise ValueError("Room edits exceeded the target placement")
    code = room / spec["recipe"]
    if material_contract(code) != baseline["materials"]:
        raise ValueError("Target material definitions changed")
    files = asset_files(room)
    for name in set(files) | set(baseline["files"]):
        if name not in ("Room.py", spec["recipe"]) and files.get(name) != baseline["files"].get(
            name
        ):
            raise ValueError(f"Protected source changed: {name}")
    observation = job / "observation.json"
    if observation.exists():
        status = read(observation)
        if status["room_hash"] != files["Room.py"]:
            raise ValueError("Target placement changed after inspection")
        if status["status"] == "build_failed":
            if not status["retryable"] or literal_parameters(code) != literal_parameters(
                job / "failed_object.py"
            ):
                raise ValueError("Invalid construction retry")
        elif files[spec["recipe"]] != status["recipe_hash"]:
            raise ValueError("The observed target source is frozen")
    return placement


def inspect_candidate(job, *, verify=False):
    """Compile the edited target and evaluate the original room at its actual rest pose."""
    from ..room.rebuild_room import verify_geometry

    check_scope(job)
    spec = read(job / "job.json")
    room = job / "room"
    code = room / spec["recipe"]
    observation = job / "observation.json"
    state = read(observation) if observation.exists() else {}
    if not verify and not any(
        (job / "scratch" / name).is_file() for name in ("measurements.md", "measurements.json")
    ):
        raise ValueError("Record target measurements before inspection")
    if verify != (state.get("status") == "completed"):
        raise ValueError(
            "Expected exactly one successful inspection before independent verification"
        )
    attempt = state.get("attempt", 0) + 1
    output = job / ("verify" if verify else f"build_{attempt:02d}")
    if verify and output.exists():
        suffix = 2
        while (job / f"verify_{suffix:02d}").exists():
            suffix += 1
        output = job / f"verify_{suffix:02d}"
    output.mkdir()
    built = output / (code.parent.name + ".glb")
    cmd = [
        spec["blender"],
        "-b",
        "-noaudio",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(code),
        "--python-expr",
        "import os,sys;sys.stdout.flush();os._exit(0)",
        "--",
        str(code.parent / "textures"),
        str(built),
    ]
    signature = {"room_hash": file_sha256(room / "Room.py"), "recipe_hash": file_sha256(code)}
    with (output / "build.log").open("w") as log:
        result = subprocess.run(
            english_blender_command(cmd), stdout=log, stderr=subprocess.STDOUT, timeout=300
        )
    if result.returncode:
        tail = (output / "build.log").read_text(errors="replace")[-4500:]
        retryable = (
            not verify
            and attempt < 3
            and any(
                name + ":" in tail
                for name in (
                    "TypeError",
                    "NameError",
                    "UnboundLocalError",
                    "AttributeError",
                    "SyntaxError",
                    "IndentationError",
                    "TabError",
                )
            )
        )
        shutil.copy2(code, job / "failed_object.py")
        write_json(
            observation,
            {**signature, "status": "build_failed", "attempt": attempt, "retryable": retryable},
        )
        raise ValueError(f"Target construction failed. retryable={retryable}. {tail}")
    assets = read(room / "manifest.json")
    for entry in assets["assets"]:
        entry["glb"] = str(built if entry["maps_to_prim"] == spec["id"] else room / entry["glb"])
    write_json(output / "manifest.json", assets)
    ids = [spec["id"]] + ([spec["parent_id"]] if spec["parent_id"] else [])
    extract_object_geometry(
        spec["blender"],
        output,
        ids,
        room=str(room),
        assets=str(output),
        observations=spec["observations"],
        inventory=True,
        rebuilt_target=spec["id"],
    )
    if read(job / "before/protected_scene.json") != read(output / "protected_scene.json"):
        raise ValueError(
            "Protected materials, topology or animation changed during object refinement"
        )
    before = read(job / "before/inventory.json")
    after = read(output / "inventory.json")
    if set(before) != set(after):
        raise ValueError("Room handles changed during refinement")
    verify_geometry(before, after, set(before) - {spec["id"]}, compare_materials=True)
    # Joint positions may change to fit a resized part. Preserve type, axis and animation channels.
    if read(job / "before/joints.json") != read(output / "joints.json"):
        raise ValueError("Target articulation or target material assignments changed")
    if verify:
        previous = job / f"build_{state['attempt']:02d}"
        verify_geometry(
            read(previous / "inventory.json"), after, set(after), compare_materials=True
        )
        return {"model": str(built), "placement": check_scope(job)}
    views = render_object_context(
        output,
        spec["id"],
        spec["parent_id"],
        read(job / "views.json"),
        job / "views/after",
        job / "views/before" if spec["parent_id"] else None,
    )
    write_json(
        observation, {**signature, "attempt": attempt, "status": "completed", "retryable": False}
    )
    return {"iteration": "after", "views": views}


class ProceduralObjectRefiner:
    """Run the original measurement/edit/inspect/freeze protocol against one room snapshot."""

    def __init__(self, settings):
        self.settings = settings

    def prepare(self, job, current_room, current_blend, obj, observations):
        job.mkdir()
        room = job / "room"
        shutil.copytree(current_room, room)
        (job / "scratch").mkdir()
        asset = next(
            a for a in read(room / "manifest.json")["assets"] if a["maps_to_prim"] == obj["id"]
        )
        recipe = str(Path(asset["glb"]).parent / "object.py")
        code = room / recipe
        spec = {k: obj[k] for k in ("id", "parent_id", "level", "relation", "name")}
        spec.update(recipe=recipe, observations=str(observations), blender=self.settings["blender"])
        write_json(job / "job.json", spec)
        views = [
            {k: str(val) if isinstance(val, Path) else val for k, val in v.items()}
            for v in obj["views"]
        ]
        write_json(job / "views.json", views)
        ids = [obj["id"]] + ([obj["parent_id"]] if obj["parent_id"] else [])
        source = (
            {"blend": str(current_blend)}
            if current_blend
            else {
                "room": str(room),
                "assets": str(room),
                "observations": str(observations),
            }
        )
        extract_object_geometry(spec["blender"], job / "before", ids, inventory=True, **source)
        render_object_context(
            job / "before", obj["id"], obj["parent_id"], views, job / "views/before"
        )
        contract, placement = room_contract(room / "Room.py", obj["id"])
        write_json(
            job / "baseline.json",
            {
                "contract": contract,
                "placement": placement,
                "files": asset_files(room),
                "materials": material_contract(code),
            },
        )

    async def edit(self, job):
        spec = read(job / "job.json")
        prompt = (
            PROMPT.replace("@TARGET@", spec["name"])
            .replace("@ID@", spec["id"])
            .replace("@ROOM@", str(job / "room"))
            .replace("@JOB@", str(job))
        )
        session = SessionSpec(
            prompt,
            job / "room",
            self.settings["model"],
            self.settings["reasoning_effort"],
            self.settings["timeout_seconds"],
            self.settings["step_budget"],
            writable_root=job,
            tool_arguments=tuple(
                scene_tool_arguments(
                    job,
                    server="refine",
                    names=(
                        "sample_depth_regions",
                        "fit_surfaces",
                        "measure_landmarks",
                        "inspect_object",
                    ),
                )
            ),
        )
        protected = {
            name: file_sha256(job / name)
            for name in (
                "baseline.json",
                "views.json",
                "job.json",
                "before/inventory.json",
                "before/joints.json",
                "before/protected_scene.json",
            )
        }
        terminal = None
        async for event in CodexHarness().run(session):
            if isinstance(event, SessionResult):
                terminal = event
        if not terminal or terminal.is_error or terminal.stopped:
            raise RuntimeError(f"Object edit did not complete: {getattr(terminal, 'result', '')}")
        if any(file_sha256(job / name) != digest for name, digest in protected.items()):
            raise ValueError("Agent changed protected inspection inputs")
        check_scope(job)
        observation = job / "observation.json"
        if not observation.is_file() or read(observation)["status"] != "completed":
            raise RuntimeError("No successful target observation to verify")
        write_json(
            job / "session_receipt.json",
            {
                "protected": protected,
                "observation": file_sha256(observation),
                "usage": (terminal.raw or {}).get("usage"),
            },
        )
        return self.verify_completed_session(job)

    @staticmethod
    def verify_completed_session(job):
        """Reconstruct the frozen session output locally, including after a verification interruption."""
        name = read(job / "job.json")["name"]
        print(f"    {name} · independently rebuild and verify procedural edit", flush=True)
        session = read(job / "session_receipt.json")
        if file_sha256(job / "observation.json") != session["observation"] or any(
            file_sha256(job / name) != digest for name, digest in session["protected"].items()
        ):
            raise ValueError("Frozen procedural observations changed")
        return {**inspect_candidate(job, verify=True), "usage": session["usage"]}


def compile_static_asset(room, asset, blender, directory):
    """Execute the asset's editable recipe before evaluating its assembled geometry."""
    model = room / asset["glb"]
    out = directory / "compiled" / model.name
    out.parent.mkdir()
    cmd = [
        blender,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(model.with_name("object.py")),
        "--python-expr",
        "import os,sys;sys.stdout.flush();os._exit(0)",
        "--",
        str(model.parent / "textures"),
        str(out),
    ]
    with (directory / "compile.log").open("w") as log:
        subprocess.run(
            english_blender_command(cmd),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300,
        )
    return out

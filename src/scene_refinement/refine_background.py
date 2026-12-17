"""Preserve the OPEN edit contract and independently check the resulting architecture."""

import argparse
import ast
import asyncio
import fcntl
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from agent.run_codex_session import (
    CodexHarness,
    SessionResult,
    SessionSpec,
    ToolResultBlock,
    ToolUseBlock,
)
from scene_initialization.export_editable_room import load_refinement_inputs
from utils.store_artifacts import file_sha256
from utils.store_artifacts import lock_directory as _lock_run
from utils.store_artifacts import write_stage_record as write_json

from .background.prepare_background_evidence import prepare_background_evidence
from .room.rebuild_room import (
    compile_room,
    english_blender_command,
    grounding_reference,
    placement_findings,
    read_inventory,
    read_shell,
    verify_assets,
    verify_geometry,
)
from .room.render_observations import render_target, select_views
from .tools import scene_tool_arguments


class BackgroundRefinement:
    """Commit a background candidate only after independent reconstruction and scope checks."""

    def __init__(self, workspace: Path, settings: dict):
        self.workspace = workspace.resolve()
        self.settings = settings

    def run(self, resume: bool = False) -> Path:
        workspace = self.workspace
        initial = workspace / "scene_initialization/room"
        final = workspace / "scene_refinement"
        with _lock_run(workspace):
            inputs = load_refinement_inputs(initial)
            source = file_sha256(initial.parent / "manifest.json")
            project_path = workspace / "manifest.json"
            project = json.loads(project_path.read_text())
            item = {"manifest": "scene_refinement/manifest.json", "status": "running"}
            project["stages"]["scene_refinement"] = item
            if final.exists():
                state = json.loads((final / "manifest.json").read_text())
                if not resume or state.get("source_sha256") != source:
                    raise FileExistsError("Existing refinement requires matching --resume")
                for name, signature in state["products_sha256"].items():
                    if file_sha256(final / name) != signature:
                        raise ValueError(f"Changed refinement result: {name}")
                item["status"] = state["status"]
                write_json(project_path, project)
                pending = workspace / ".background-work"
                if (pending / "job.json").is_file() and json.loads(
                    (pending / "job.json").read_text()
                ).get("source_sha256") == source:
                    shutil.rmtree(pending)
                return final
            work = workspace / ".background-work"
            if work.exists():
                if not resume:
                    raise FileExistsError(
                        "Use --resume to restart the interrupted background session"
                    )
                # Only disposable files from this stage's own failed or interrupted job.
                marker = work / "job.json"
                if (
                    not marker.exists()
                    or json.loads(marker.read_text()).get("source_sha256") != source
                ):
                    raise ValueError("Cannot resume work from a different initialization")
                completed = work / "completed_edit.json"
                if completed.is_file():
                    saved = json.loads(completed.read_text())
                    if saved["room_sha256"] != file_sha256(work / "completed_room.py"):
                        raise ValueError("Saved OPEN edit changed")
                    for child in work.iterdir():
                        if child.name not in {
                            "completed_room.py",
                            "completed_edit.json",
                            "edit_previews",
                            "background_rounds.json",
                            "job.json",
                        }:
                            if child.is_dir() and not child.is_symlink():
                                shutil.rmtree(child)
                            else:
                                child.unlink()
                else:
                    shutil.rmtree(work)
            write_json(project_path, project)
            work.mkdir(exist_ok=True)
            settings = {
                **self.settings,
                "source_sha256": source,
                "source_room": str(initial),
            }
            write_json(work / "job.json", settings)
            try:
                result = BackgroundEditor(work, self.settings).run(initial, inputs, source)
                result.rename(final)
            except BaseException as exc:
                item.update(status="failed", error=str(exc))
                write_json(project_path, project)
                raise
            item["status"] = "needs_review"
            write_json(project_path, project)
            shutil.rmtree(work)
            return final


class BackgroundEditor:
    """Own the private OPEN workspace from calibrated evidence through independent verification."""

    def __init__(self, work: Path, settings: dict):
        self.work = work
        self.settings = settings

    def run(self, initial: Path, inputs: dict, source: str) -> Path:
        """Prepare the observations, edit once, then verify and stage the background for publication."""
        start = time.monotonic()
        protected = protected_files(initial)
        baseline, layout, geometry, before = self._prepare_baseline(initial, inputs, protected)
        session, elapsed = self._apply_open_edit(initial, before, protected, start)
        report, updated = self._verify_edit(initial, inputs, protected, baseline, layout, geometry)
        # Only the editor sees the original three baseline views. Complete any extra
        # camera pairs for the viewer after verification using the original recipe.
        index = self.work / "edit_previews/index.json"
        edits = json.loads(index.read_text()) if index.is_file() else []
        final_hash = file_sha256(self.work / "room/Room.py")
        extra_frames = sorted(
            {
                view["frame"]
                for edit in edits
                if edit["recipe_sha256"] != final_hash
                for view in edit["views"]
                if view["frame"] not in before["frames"]
            }
        )
        if extra_frames:
            original = self.work / "initial_review_room"
            shutil.copytree(initial, original)
            extra = render_target(original, "room", extra_frames)
            before["frames"] = [*before["frames"], *extra_frames]
            before["images"].update(extra["images"])
        after = render_target(self.work / "room", "room", before["frames"])
        return self._stage_result(
            source, before, after, session, start - elapsed, report, updated, baseline
        )

    def _prepare_baseline(self, initial, inputs, protected):
        work = self.work
        room = work / "room"
        shutil.copytree(initial, room)
        print("[Scene refinement 1/3] Prepare calibrated background evidence", flush=True)
        prepare_background_evidence(room, inputs["observations"])
        preview = work / "room_preview"
        blender = self.settings["blender"]
        compile_room(room, preview, blender=blender)
        layout = json.loads((preview / "room_layout.json").read_text())
        shell = read_shell(room)
        ids = set(inputs["objects"])
        prior = json.loads(inputs["layout"].read_text())
        verify_assets(layout, prior, ids)
        if len(layout["cameras"]) != len(inputs["frames"]):
            raise ValueError("Incomplete room camera inventory")
        original_geometry = read_inventory(inputs["blend"], work / "initial-geometry.json", blender)
        baseline_geometry = read_inventory(
            preview / "Room.blend", work / "baseline-geometry.json", blender
        )
        verify_geometry(original_geometry, baseline_geometry, ids, compare_materials=False)
        baseline = dict(
            objects=shell["objects"],
            wall_ids=list(shell["walls"]),
            asset_ids=sorted(ids),
            cameras=layout["cameras"],
            protected_files=protected,
            workspace=str(work.parent),
        )
        path = work / "baseline.json"
        write_json(path, baseline)
        frames = [r["frame"] for r in select_views(room, "room", 3)["frames"]]
        before = render_target(room, "room", frames)
        # A refresh during OPEN editing can already show the observations and baseline.
        live = work / "baseline_previews"
        live.mkdir()
        rows = []
        for idx in frames:
            name = f"{idx:05d}_before.jpg"
            save_camera_preview(before, idx, live / name)
            rows.append({"frame": idx, "before": name})
        write_json(live / "index.json", rows)
        return baseline, layout, baseline_geometry, before

    def _apply_open_edit(self, initial, before, protected, start):
        work = self.work
        room, path = work / "room", work / "baseline.json"
        print(
            f"[Scene refinement 2/3] OPEN background editing · {len(before['frames'])} baseline views",
            flush=True,
        )
        completed = work / "completed_edit.json"
        saved_room = work / "completed_room.py"
        if completed.is_file():
            saved = json.loads(completed.read_text())
            session = saved["session"]
            shutil.copyfile(saved_room, room / "Room.py")
            print("    Reusing the completed OPEN edit", flush=True)
            return session, saved["prior_seconds"]
        session = asyncio.run(edit_background(room, before, path, self.settings))
        remove_session_caches(room, initial)
        if protected_files(room) != protected:
            raise ValueError("OPEN editing changed protected room files")
        shutil.copyfile(room / "Room.py", saved_room)
        write_json(
            completed,
            {
                "room_sha256": file_sha256(saved_room),
                "prior_seconds": time.monotonic() - start,
                "session": session,
            },
        )
        return session, 0.0

    def _verify_edit(self, initial, inputs, protected, baseline, layout, baseline_geometry):
        work = self.work
        room, preview = work / "room", work / "room_preview"
        blender = self.settings["blender"]
        ids = set(inputs["objects"])
        print("[Scene refinement 3/3] Independent rebuild and same-camera comparison", flush=True)
        path = work / "baseline.json"
        write_json(path, baseline)
        compile_room(room, preview, blender=blender)
        report = verify_background(room, path, blender=blender, rebuild=False)
        remove_session_caches(room, initial)
        if not report["pass"] or protected_files(room) != protected:
            raise RuntimeError(
                f"Background validation failed: {work / 'background_validation.json'}"
            )
        updated = json.loads((preview / "room_layout.json").read_text())
        control = grounding_reference(initial, room, work, blender)
        reference_layout, reference_geometry = control or (layout, baseline_geometry)
        verify_assets(updated, reference_layout, ids)
        final_geometry = read_inventory(
            preview / "Room.blend", work / "final-geometry.json", blender
        )
        verify_geometry(reference_geometry, final_geometry, ids, compare_materials=True)
        for row in updated["objects"]:
            oid = row["id"]
            if oid in final_geometry:
                row["matrix_world"] = final_geometry[oid]["matrix_world"]
                row["handle"] = final_geometry[oid]["handle"]
                row["parent_id"] = row.get("rests_on") or row.get("attached_to")
                row["relation"] = (
                    "supported"
                    if row.get("rests_on")
                    else "attached"
                    if row.get("attached_to")
                    else None
                )
        write_json(preview / "room_layout.json", updated)
        ensure_inputs(initial, inputs, protected)
        return report, updated

    def _stage_result(self, source, before, after, session, start, report, layout, baseline):
        work = self.work
        room, preview = work / "room", work / "room_preview"
        frames = before["frames"]
        result = work / "publication"
        dst = result / "previews/background"
        dst.mkdir(parents=True)
        process = publish_background_process(work, dst, report, layout, baseline)
        views = []
        for idx in frames:
            rec = {"frame": idx}
            for label, batch in (("before", before), ("after", after)):
                img = dst / f"{idx:05d}_{label}.jpg"
                cached = work / "baseline_previews" / img.name
                if label == "before" and cached.is_file():
                    shutil.copyfile(cached, img)
                else:
                    save_camera_preview(batch, idx, img)
                rec[label] = str(img.relative_to(result))
            views.append(rec)
        room.rename(result / "room")
        for src, dest in (
            ("Room.blend", "room.blend"),
            ("Room.glb", "room.glb"),
            ("room_layout.json", "scene_layout.json"),
        ):
            (preview / src).rename(result / dest)
        seconds = round(time.monotonic() - start, 2)
        session = {**session, "summary": published_summary(session["summary"], work)}
        state = dict(
            scene_id=work.parent.name,
            stage="scene_refinement",
            status="needs_review",
            completed=["background"],
            checkpoints="checkpoints",
            products={
                "editable_room": "room/Room.py",
                "editable_assets": "room/manifest.json",
                "blend": "room.blend",
                "model": "room.glb",
                "layout": "scene_layout.json",
                "room_guide": "room/Room.md",
            },
            source_sha256=source,
            background=dict(
                mode="open",
                process=process,
                geometry_passed=True,
                wall_rays=report["wall_ray_count"],
                visual_status="pending_review",
                views=views,
                **session,
            ),
            runtime={
                "seconds": seconds,
                "steps": {
                    "Background refinement": {
                        "status": "complete",
                        "seconds": seconds,
                        **(session["usage"] or {"incomplete": True}),
                    }
                },
            },
        )
        state["products_sha256"] = {
            str(p.relative_to(result)): file_sha256(p) for p in result.rglob("*") if p.is_file()
        }
        write_json(result / "manifest.json", state)
        print(
            f"Background geometry passed · {seconds:.1f}s · usage: {session['usage']}", flush=True
        )
        return result


OPEN_PROMPT = """\
You are repairing the ARCHITECTURAL BACKGROUND of a REAL room from a calibrated room capture,
alone and self-paced: its structural shell, complete doors/windows, and fixtures that are
clearly fixed to its walls. The result should match the photographs and measured geometry
from the capture cameras. Work only on this background task.

THE ROOM. `Room.py` in your working directory builds it: a deterministic assembler plus a `SHELL`
dict (walls, openings, floor/ceiling heights, one measured box per piece of furniture) and the
pipeline's reconstructed assets — some are neural meshes of the actual objects, some are
procedural and ARTICULATED (doors, windows, lift tops with real joints). Read `Room.md` first to
understand the helper API and the existing structure. Keep this Room.py/RoomScene framework.
Build it once before you change anything, and render it from a few capture cameras so you know
your starting point. If starting renders have already been supplied below, inspect those first.

THE EVIDENCE — `{evidence}/` beside the room. READ ITS README FIRST; it states every data format
and the coordinate conventions once.
  contact_sheets/   every photograph, upright. Look at ALL of them before editing and record
                    the wall runs/junctions, door/window openings, floor boundary and levels,
                    ceiling shape/height, complete doors/windows and wall-mounted fixtures that
                    the photographs actually support.
  stitches/         one head-on image per wall/floor/ceiling for structural context. Unknown
                    white regions are unobserved; furniture may smear onto the plane. Check
                    the original photographs before interpreting either as missing geometry.
  scan/             {n_frames} RGB frames with poses and intrinsics, plus available geometry.
                    Read README.md and capture_evidence.json for actual inventory, provenance,
                    units and coordinate transforms. Mesh-rendered depth is not sensor LiDAR;
                    do not invent confidence.
  helpers/          plain python you import in your own scripts (`sys.path.insert(0, "{evidence}/helpers")`):
                    `measure.probe_depth` (the 3D point under a photo pixel), `measure.triangulate`
                    (a feature clicked in 2+ photos), `measure.height_profile`, `measure.pcd_slice`
                    (a plan at one height), and `arkit_cameras` (inside Blender: capture cameras,
                    already present in Room.py as cam_NNNNN).
Measure, don't guess: use calibrated depth/cloud for heights and dimensions. Where depth is
unavailable or unreliable, triangulate from two photographs. State measurement uncertainty;
geometry histograms are evidence, not proof that a peak is the intended surface.

WHAT A FINISHED BACKGROUND HAS. Everything here is an observation from the photographs, not
something to invent. The input shell and asset inventory are starting estimates, not ground truth.
• Correct walls, junctions, door/window opening positions and dimensions, floor boundaries and
  levels, ceiling geometry/heights and structural joins where measurements show a discrepancy.
• Complete doors and windows, not just holes. Repair misplaced or malformed openings and the
  corresponding assemblies; reconstruct missing door frames/leaves and window frames/sashes/
  glazing when visible evidence supports them, even when no model was supplied in the manifest.
  Match the photographed open/closed state, reveal depth and visible construction. Do not leave
  an empty doorway where the photographs show a closed door, or an empty window instead of its
  visible frame and glazing. Preserve existing joints; retain or construct supported hinge/slide
  organization for moving parts without inventing an unobserved mechanism.
• Missing fixtures that are clearly fixed to a wall: sockets, switches, trunking, radiators,
  wall-mounted boards/pictures, shelves, hooks, blinds/rails, air conditioners, wall lights and
  attached cable runs, where THIS room's photographs establish their presence and attachment.
  These examples are not a checklist. Build visible multi-part geometry at measured positions,
  never a generic flush slab. Shelves/hooks do not authorize adding their loose contents.
  An object merely standing near a wall or resting on furniture is outside this task.

Before adding anything, inspect existing scene objects and multiple photographs: an existing
object hidden inside an incorrectly placed wall must be uncovered by the wall repair, not
duplicated. Keep uncertainty explicit where dimensions or attachment are concealed. A missing
input model is a reason to reconstruct an evidenced background element, not to skip it.

PRESERVE THE REST. Keep furniture boxes, existing object.py files, reconstructed source assets
and existing articulation intact. Do not refine furniture or add loose objects, tabletop items,
bags/books/boxes, floor-standing equipment or unrelated fixtures. Do not run a material/texture
or lighting pass, change existing materials/textures/material assignments, or add/change Blender
lights. For new background parts reuse suitable existing materials or the neutral shell material;
window glazing may have a simple local glass material where needed, without texture generation,
external material downloads or lighting changes. Visible wall-light housings may be modelled as
geometry only. Let the existing assembler perform its normal grounding against the repaired
floor; do not introduce an artificial old-floor reference that leaves furniture hovering.

Keep the original Room.py/RoomScene framework and existing asset interfaces. Save background
construction in Room.py so a fresh rebuild reproduces it. Use the existing
`group_fixture(name, category, parts, attached_to="WallN")` for each added assembly: one stable,
unique named group with a true measured attachment and indexed mesh descendants. Do not reuse
an opening cutter's object name for its door/window assembly. Index added groups after building
so layout/export/render can see them. Do not modify existing Objects/, manifest or materials/
files to implement this background-only task. Do not edit the pipeline, public framework/tools,
evidence, calibration, source repository or upstream stage outputs. Use only this workspace's
evidence and the current project's installed tools; do not search sibling/old repositories or
invoke their scripts as a fallback. A tool failure must be reported, not bypassed with old code.

TOOLS. `render(target, frames, n)` for 'room', a wall or a floor/ceiling, paired with the real
photo — open the returned image paths and inspect them. Omit frames to auto-select them with
`select_views(target, n)`. These are the two available MCP capabilities. Beyond them you have
a shell, Blender (`{blender}`) and python (`{python}`) with numpy/PIL; write measurement and
comparison scripts under `{scratch}`. Work alone; do not start other agent/model sessions.
Everything that changes the room's structure goes into Room.py so a fresh rebuild reproduces it.

THE BACKGROUND GATE. Before finishing, run the BACKGROUND VALIDATION COMMAND supplied below.
It rebuilds the current Room.py and tests the exported Blender scene against a read-only session
baseline: walls must remain across their full measured extents, door/window apertures must be
clear, the surrounding piers/headers must remain solid, floors/ceilings must exist, assemblies
must be indexed with their wall attachments, and original assets/boxes/cameras/inputs must remain.
Read the actual findings (object ID, code and world position), fix the cause in Room.py, and run
that same command again IN THIS SAME SESSION. A failed or unavailable check is not a pass.
Do not weaken or edit the validator, baseline or inputs; do not hide a wall, delete its record,
restore a solid wall across a required opening, or move the defect to another wall to pass.
A build or convincing closed-door render alone is not validation. Reinspect the same capture
views after the final correction. A room that fails this gate is not finished. The harness
independently runs it once more after you; it does not start a second repair session. If budget
or evidence prevents completion, state the unresolved failure and do not claim success.

HOW YOU WORK IS YOURS to decide: Room.py must remain buildable after each saved edit, and save
as you go — a run that stops keeps only what is on disk. After an edit, render and inspect the
same capture frames before making further corrections. Check door/window cuts against the wall
mesh alone with calibrated rays through the opening: a ray hitting the new door leaf or window
glass does not prove that the wall behind it was cut. Verify the opening across its width and
height, including near the floor for doors, and correct failed Booleans before finishing.
Before finishing, build successfully
and compare the repaired background against those same photographs. Check that every clearly
observed missing door/window or wall fixture was built or explicitly listed as unresolved with
the evidence limitation; empty observed door/window assemblies are not a completed repair.
Report unverified or
ambiguous parts honestly; do not force an edit when the evidence already agrees.

PROGRESS. Give concise progress updates before each group of actions and after each
build/render: which structural issue you are checking, the measurement or image evidence, the
action taken, and the observed result. Use the tools' actual schemas. Finish with
the measured structural changes, the added door/window/wall-fixture inventory with attachment
IDs, before/after comparison paths and unresolved uncertainties.
"""


def register_background_round(room: Path) -> dict | None:
    """Count changed recipes presented to OPEN rendering or verification across processes."""
    work = room.parent
    # The editor can render and validate concurrently. Hold the lock only while updating
    # the small revision ledger, never during a Blender render or a model request.
    with (work / "job.json").open() as stream:
        settings = json.load(stream)
        limit = settings.get("max_edit_rounds")
        if limit is None:
            return None
        if type(limit) is not int or limit < 1:
            raise ValueError("max_edit_rounds must be a positive integer")
        fcntl.flock(stream, fcntl.LOCK_EX)
        ledger = work / "background_rounds.json"
        recent = json.loads(ledger.read_text()) if ledger.exists() else []

        # Formatting and comments cannot change the assembled scene.
        def recipe_key(source):
            tree = ast.parse(source.read_bytes())
            return hashlib.sha256(ast.dump(tree).encode()).hexdigest()

        revision = recipe_key(room / "Room.py")
        initial = recipe_key(Path(settings["source_room"]) / "Room.py")
        if revision != initial and (not recent or recent[-1] != revision):
            if len(recent) >= limit:
                raise ValueError(
                    f"Background edit limit reached ({limit}/{limit}). Finish with the last submitted recipe if it passed, or report the unresolved findings."
                )
            recent.append(revision)
            write_json(ledger, recent)
        return {"used": len(recent), "limit": limit}


def room_compiles(room: Path) -> str:
    """ "" if `Room.py` is valid Python, else the error. A syntax check, not a build.

    Deliberately cheap — `compile()`, no Blender. It runs after every edit, and the failure it
    guards against is syntactic: an `Edit` applied to a file the model was mid-thought about.
    """
    src = room / "Room.py"
    try:
        compile(src.read_text(encoding="utf-8"), str(src), "exec")
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}"
    except OSError as exc:
        return str(exc)
    return ""


def checkpoint(room: Path, where: Path) -> bool:
    """Save `Room.py` as last-known-good if it compiles. Returns True when saved.

    A long session that dies mid-edit used to leave whatever the last write happened to be —
    possibly unparseable, which fails every downstream stage. Keeping the newest COMPILING
    version means a break costs one edit, not the run.
    """
    if room_compiles(room):
        return False
    try:
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_bytes((room / "Room.py").read_bytes())
        return True
    except OSError:
        return False


def describe_tools_line() -> str:
    """Ask the model to label its own shell calls.

    `_bash_summary` is a decent guess, but it is reverse-engineering intent from syntax. The
    `Bash` tool takes a `description`, and when the model fills it in the row reads "Detect
    whiteboard columns on Wall0" instead of the first statement of the script — no heuristic
    competes with that. It supplies one inconsistently, so ask.
    """
    return (
        "\nMCP CAPABILITIES: only `render` and `select_views` are exposed. "
        "Render rebuilds changed room code before producing render/photo comparisons.\n"
        "PROGRESS: before a group of shell/file/MCP actions, give a concise update "
        "describing the structural observation, planned action and measured result. "
        "Use each tool's actual schema; do not add unsupported description fields.\n"
    )


def prompt_line(where) -> str:
    """The instruction to splice into a stage prompt. Empty when there is nowhere to point."""

    if where is None:
        return ""
    return (
        f"\nSCRATCH IMAGES: when you crop, white-balance, tile or otherwise MAKE an image to look\n"
        f"at, write it under `{where}` — NOT /tmp. That directory is kept with the scene, so the\n"
        f"evidence behind your decisions stays reviewable. Name files for what they show\n"
        f"(`Wall2_dado_crop.png`, not `f02.png`).\n"
    )


def open_prompt(room: Path, before: dict, baseline: Path, settings: dict) -> str:
    work = room.parent
    command = shlex.join(
        [
            sys.executable,
            "-m",
            "scene_refinement.refine_background",
            "--room",
            str(room),
            "--baseline",
            str(baseline),
            "--blender",
            settings["blender"],
        ]
    )
    scratch = work / "scratch"
    fills = dict(
        evidence=str(work / "evidence"),
        n_frames=len(list((work / "capture").glob("frame_*.json"))),
        python=sys.executable,
        blender=settings["blender"],
        scratch=str(scratch),
    )
    prompt = OPEN_PROMPT.format(**fills)
    prompt += "\nSTARTING RENDERS (already built from the current Room.py):\n" + json.dumps(
        before, ensure_ascii=False, indent=2
    )
    prompt += "\nBACKGROUND VALIDATION COMMAND (run in this session):\n" + command + "\n"
    if (limit := settings.get("max_edit_rounds")) is not None:
        prompt += (
            f"\nEDIT BUDGET: at most {limit} changed background recipes may be submitted to render "
            "or validation. Group evidence-backed repairs before submitting. Reviewing more "
            "views or rerunning checks on the same recipe costs no extra round. Once the major "
            "observed structures match and all checks pass, finish the same-camera inspection "
            "and report. If the last round fails, report the remaining findings and stop.\n"
        )
    return prompt + prompt_line(scratch) + describe_tools_line()


def record_background_check(checks: list, report: dict) -> None:
    """Keep one summary per consecutive signed editor check; keep independent verification separate."""
    if not report.get("source_sha256") or not report.get("blend_sha256"):
        return
    row = {
        "recipe_sha256": report["source_sha256"],
        "passed": report["pass"],
        "wall_rays": report.get("wall_ray_count", 0),
        "findings": [{"object": f["object"], "code": f["code"]} for f in report["findings"]],
    }
    if not checks or checks[-1] != row:
        checks.append(row)


async def edit_background(room: Path, before: dict, baseline: Path, settings: dict) -> dict:
    work = room.parent
    (work / "scratch").mkdir(exist_ok=True)
    spec = SessionSpec(
        prompt=open_prompt(room, before, baseline, settings),
        cwd=room,
        writable_root=room.parent,
        tool_arguments=tuple(scene_tool_arguments(room)),
        model=settings["model"],
        reasoning_effort=settings["reasoning_effort"],
        timeout_seconds=settings["timeout_seconds"],
        step_budget=settings["step_budget"],
    )
    last_good = work / "checkpoint.py"
    checkpoint(room, last_good)
    completed = None
    tools = {}
    counts = {}
    checks = []
    reported_rounds = 0
    ledger = work / "background_rounds.json"
    report_path = work / "background_validation.json"
    async for event in CodexHarness().run(spec):
        if isinstance(event, SessionResult):
            completed = event
        for block in getattr(event, "content", []):
            if isinstance(block, ToolResultBlock):
                if ledger.is_file():
                    used = len(json.loads(ledger.read_text()))
                    if used > reported_rounds:
                        print(
                            f"  Background · submitted edit {used}/{settings['max_edit_rounds']}",
                            flush=True,
                        )
                        reported_rounds = used
                # The Blender worker writes here before the host signs the completed check.
                try:
                    report = json.loads(report_path.read_text())
                except (FileNotFoundError, json.JSONDecodeError):
                    report = {}
                record_background_check(checks, report)
            if isinstance(block, ToolUseBlock):
                tools[block.id] = block.name
                counts[block.name] = counts.get(block.name, 0) + 1
            elif (
                isinstance(block, ToolResultBlock)
                and not block.is_error
                and tools.get(block.tool_use_id) in ("Edit", "Write", "Bash")
            ):
                checkpoint(room, last_good)
    broken = room_compiles(room)
    if broken and last_good.exists():
        (room / "Room.py").write_bytes(last_good.read_bytes())
        broken = room_compiles(room)
    if completed is None or completed.is_error or completed.stopped or broken:
        reason = broken or (
            completed.stopped or completed.result if completed else "Missing terminal event"
        )
        raise RuntimeError(f"OPEN editing failed: {reason}")
    rounds = register_background_round(room)
    return {
        **({"rounds": rounds} if rounds is not None else {}),
        "usage": completed.raw.get("usage") or None,
        "summary": completed.result,
        "calls": counts,
        "checks": checks,
    }


def protected_files(room: Path) -> dict:
    return {
        str(p.relative_to(room)): file_sha256(p)
        for p in sorted(room.rglob("*"))
        if p.is_file() and p != room / "Room.py"
    }


def published_summary(summary: str, work: Path) -> str:
    """Keep the editor's observations without linking to its disposable work directory."""
    return re.sub(r"\[([^\]\n]+)\]\(" + re.escape(str(work)) + r"/[^)\n]+\)", r"\1", summary)


def remove_session_caches(room: Path, initial: Path) -> None:
    """Drop the imported Room recipe's bytecode and empty sandbox mounts before publication."""
    bytecode = room / "__pycache__"
    if not bytecode.is_symlink():
        for cache in bytecode.glob("Room.*.pyc"):
            if not (initial / cache.relative_to(room)).exists():
                cache.unlink()
    for name in ("__pycache__", ".agents", ".aws", ".codex", ".git"):
        directory = room / name
        if (
            not (initial / name).exists()
            and directory.is_dir()
            and not directory.is_symlink()
            and not any(directory.iterdir())
        ):
            directory.rmdir()


def ensure_inputs(initial: Path, handoff: dict, source_hashes: dict) -> None:
    load_refinement_inputs(initial)
    if protected_files(initial) != source_hashes:
        raise ValueError("Initialization assets changed during refinement")
    obs = json.loads(Path(handoff["observations"]).read_text())
    for frame in obs["frames"]:
        depth = Path(handoff["observations"]).parent / frame["depth"]
        if (
            file_sha256(depth) != frame["sha256"]
            or file_sha256(Path(frame["image"])) != obs["inputs"]["source_sha256"][frame["image"]]
        ):
            raise ValueError(f"Edited observation: {frame['original_name']}")


def save_camera_preview(batch: dict, frame: int, destination: Path) -> None:
    """Publish the source camera render at its original aspect ratio and exposure."""
    comparison = Path(batch["images"][f"room · frame {frame} (render | real photo)"])
    with Image.open(comparison.parent / "_renders" / f"frame_{frame:05d}.png") as image:
        image.convert("RGB").save(destination, quality=94)


def publish_background_process(
    work: Path, dest: Path, report: dict, layout: dict, baseline: dict
) -> dict:
    """Index measured input surfaces, real edit renders, and independently checked wall rays."""
    initial = Path(json.loads((work / "job.json").read_text())["source_room"])
    original, final = read_shell(initial), read_shell(work / "room")
    initial_hash = file_sha256(initial / "Room.py")
    final_hash = file_sha256(work / "room/Room.py")
    if report["source_sha256"] != final_hash or not report["pass"]:
        raise ValueError("Background previews require the verified room recipe")
    evidence = []
    surfaces = sorted({op["wall"] for op in final["openings"].values()})
    if not surfaces:
        surfaces = sorted(
            final["walls"],
            key=lambda w: (
                -np.linalg.norm(np.subtract(final["walls"][w]["end"], final["walls"][w]["start"]))
            ),
        )
    for wall in surfaces[:3]:
        src = work / "surface_ref" / f"{wall}_stitched.jpg"
        if wall not in original["walls"] or not src.exists():
            continue
        name = f"observation-{len(evidence) + 1}.jpg"
        with Image.open(src) as image:
            image.thumbnail((1200, 720), Image.Resampling.LANCZOS)
            image.convert("RGB").save(dest / name, quality=91)
        evidence.append({"wall": wall, "image": name})
    edits = []
    index = work / "edit_previews/index.json"
    for edit in json.loads(index.read_text()) if index.is_file() else []:
        if edit.get("recipe_sha256") in (initial_hash, final_hash):
            continue
        for view in edit["views"]:
            name = view["image"]
            path = (index.parent / name).resolve()
            if (
                Path(name).name != name
                or path.parent != index.parent.resolve()
                or path.suffix != ".jpg"
            ):
                raise ValueError("Invalid edit preview path")
            shutil.copyfile(path, dest / name)
        edits.append(edit)

    walls = []
    for wall, spec in final["walls"].items():
        origin = np.asarray(spec["start"])
        axis = np.subtract(spec["end"], origin)
        length = float(np.linalg.norm(axis))
        points = []
        for ray in report["wall_rays"]:
            if ray["object"] == wall:
                x, y, z = ray["position_world_m"]
                u = float(np.dot(np.subtract([x, y], origin), axis)) / length
                points.append(
                    [round(u, 4), round(z - final["floor_z"], 4), ray["expected_wall"], ray["hit"]]
                )
        walls.append(
            {
                "wall": wall,
                "width": length,
                "height": final["ceiling_z"] - final["floor_z"],
                "samples": points,
            }
        )
    return {
        "shell_heights": {key: [original[key], final[key]] for key in ("floor_z", "ceiling_z")},
        "openings": [
            {
                "id": name,
                "initial": original["openings"].get(name),
                "final": final["openings"].get(name),
            }
            for name in sorted(set(original["openings"]) | set(final["openings"]))
        ],
        "evidence": evidence,
        "edits": edits,
        "walls": walls,
        "cameras": len(baseline["cameras"]),
        "protected_assets": len(baseline["asset_ids"]),
        "added_groups": [
            {"id": obj["id"], "wall": obj["attached_to"]}
            for obj in layout["objects"]
            if obj.get("attached_to") in final["walls"] and obj["id"] not in baseline["asset_ids"]
        ],
    }


# Rebuild and inspect the exported scene in an independent Blender process.
# Bind the report to the baseline and recipe digest so a stale pass cannot be reused.
# Persist failures, including process errors, without starting another editing session.
def verify_background(
    room: Path, baseline: Path, *, blender: str | None = None, rebuild: bool = True
) -> dict:
    room, baseline = Path(room).resolve(), Path(baseline).resolve()
    preview, out = room.parent / "room_preview", room.parent / "background_validation.json"
    log = out.with_suffix(".log")
    report = {"pass": False, "findings": []}
    try:
        record = json.loads(baseline.read_text())
        source_sha = file_sha256(room / "Room.py")
        rounds = register_background_round(room) if rebuild else None
        if rebuild and compile_room(room, preview, blender=blender) is None:
            raise RuntimeError("Room build failed. Inspect room_preview/build.log and fix Room.py")
        if (preview / "build_room.py").read_bytes() != (room / "Room.py").read_bytes():
            raise RuntimeError("Build source differs from Room.py. Rebuild before verifying")
        cmd = [
            blender or "blender",
            "-b",
            "-noaudio",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).with_name("blender") / "verify_scene_edits.py"),
            "--",
            "--worker",
            "--room",
            str(room),
            "--baseline",
            str(baseline),
        ]
        # Flush the report and enforce a timeout on Blender shutdown.
        out.unlink(missing_ok=True)
        with log.open("w") as stream:
            process = subprocess.run(
                english_blender_command(cmd), stdout=stream, stderr=subprocess.STDOUT, timeout=300
            )
        if not out.is_file():
            raise RuntimeError(f"Blender returned {process.returncode} without a report. See {log}")
        report = json.loads(out.read_text())
        if rounds is not None:
            report["edit_rounds"] = rounds
        if process.returncode != 0 and report.get("pass"):
            raise RuntimeError(f"Verifier returned {process.returncode}")
        shell = read_shell(room)
        if shell.get("objects") != record["objects"]:
            report["findings"].append(
                {
                    "object": "SHELL.objects",
                    "code": "furniture_boxes_changed",
                    "detail": "Original furniture box changed",
                }
            )
        for name, expected in record["protected_files"].items():
            p = room / name
            if not p.is_file() or file_sha256(p) != expected:
                report["findings"].append(
                    {
                        "object": name,
                        "code": "protected_asset_changed",
                        "detail": "Protected asset, material or manifest changed",
                    }
                )
        for name, expected in record.get("upstream_inputs", {}).items():
            p = Path(record["workspace"]) / name
            if not p.is_file() or file_sha256(p) != expected:
                report["findings"].append(
                    {"object": name, "code": "upstream_changed", "detail": "Upstream input changed"}
                )
        # The OPEN editor must see placement errors while it can still revise its recipe.
        # The publisher independently repeats these checks with its in-memory baseline.
        if rebuild and record.get("workspace"):
            initial_stage = Path(record["workspace"]) / "scene_initialization"
            expected = grounding_reference(
                initial_stage / "room", room, room.parent, blender or "blender"
            )
            if expected is None:
                expected = (
                    json.loads((initial_stage / "scene_layout.json").read_text()),
                    json.loads((room.parent / "baseline-geometry.json").read_text()),
                )
            ids = set(record["asset_ids"])
            layout = json.loads((preview / "room_layout.json").read_text())
            placements = placement_findings(layout, expected[0], ids)
            report["findings"].extend(placements)
            if not placements:
                geometry = read_inventory(
                    preview / "Room.blend",
                    room.parent / "checked-geometry.json",
                    blender or "blender",
                )
                for oid in sorted(ids):
                    try:
                        verify_geometry(expected[1], geometry, {oid}, compare_materials=True)
                    except (ValueError, KeyError) as exc:
                        report["findings"].append(
                            {"object": oid, "code": "asset_geometry_changed", "detail": str(exc)}
                        )
        if file_sha256(room / "Room.py") != source_sha:
            raise RuntimeError(
                "Room.py changed during verification. Finish editing and rerun the check"
            )
        report.update(
            source_sha256=source_sha,
            blend_sha256=file_sha256(preview / "Room.blend"),
            baseline=str(baseline),
        )
        report["pass"] = not report["findings"] and process.returncode == 0
    except Exception as exc:
        report["pass"] = False
        report["findings"].append(
            {
                "object": "background",
                "code": "validation_error",
                "detail": f"{type(exc).__name__}: {exc}",
            }
        )
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify an edited background against its baseline")
    parser.add_argument("--room", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--blender")
    parser.add_argument("--no-rebuild", action="store_true")
    args = parser.parse_args()
    report = verify_background(
        args.room, args.baseline, blender=args.blender, rebuild=not args.no_rebuild
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "wall_rays"}, ensure_ascii=False, indent=2
        )
    )
    raise SystemExit(0 if report["pass"] else 2)

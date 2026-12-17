"""Compare calibrated observations with the current room to complete independent missing assets."""

from __future__ import annotations

import ast
import asyncio
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from agent.run_codex_session import (
    CodexHarness,
    SessionResult,
    SessionSpec,
    ToolResultBlock,
    ToolUseBlock,
)
from utils.store_artifacts import file_sha256 as digest
from utils.store_artifacts import lock_directory as _lock_run
from utils.store_artifacts import publish_directory
from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_stage_record as write
from viewer.write_candidate_summary import write_completion_summary

from .room.rebuild_room import english_blender_command, room_export_boundary
from .room.save_refinement_checkpoint import ignore_browsing_indexes
from .tools import scene_tool_arguments

FURNITURE_CATEGORIES = frozenset(
    {
        "table",
        "desk",
        "dining_table",
        "coffee_table",
        "side_table",
        "end_table",
        "console_table",
        "bedside_table",
        "nightstand",
        "workbench",
        "cabinet",
        "storage_cabinet",
        "kitchen_cabinet",
        "filing_cabinet",
        "file_cabinet",
        "drawer_cabinet",
        "dresser",
        "chest_of_drawers",
        "sideboard",
        "tv_stand",
        "bookshelf",
        "bookcase",
        "shelf",
        "shelving_unit",
        "counter",
        "countertop",
        "kitchen_island",
    }
)


def normalize_category(value):
    return re.sub(r"[\s-]+", "_", str(value).strip().lower())


def room_grid(layout, spacing=0.2):
    """Sample five heights inside the metric room bounds; depth and occlusion are excluded."""
    coordinate = layout.get("coordinate_frame", {})
    if coordinate.get("up") != "Z" or coordinate.get("units") not in (
        "meters",
        "metres",
        "m",
    ):
        raise ValueError("View selection requires a Z-up metric layout")
    bounds = np.asarray([layout["bounds"]["min"], layout["bounds"]["max"]], dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError("Invalid room bounds")
    floors = [o for o in layout["objects"] if normalize_category(o.get("category", "")) == "floor"]
    ceilings = [
        o for o in layout["objects"] if normalize_category(o.get("category", "")) == "ceiling"
    ]
    source = "scene_bounds_fallback"
    if floors:
        lo = np.asarray([o["bbox_min"] for o in floors], dtype=float)
        hi = np.asarray([o["bbox_max"] for o in floors], dtype=float)
        if (
            lo.shape != hi.shape
            or lo.shape[1:] != (3,)
            or not np.isfinite([lo, hi]).all()
            or np.any(hi < lo)
        ):
            raise ValueError("Invalid floor bounds")
        bounds[0, :2], bounds[1, :2] = lo[:, :2].min(axis=0), hi[:, :2].max(axis=0)
        bounds[0, 2] = hi[:, 2].min()
        source = "floor_bbox_and_scene_height"
    if ceilings:
        ceiling_z = np.asarray([o["bbox_min"][2] for o in ceilings], dtype=float)
        if not np.isfinite(ceiling_z).all():
            raise ValueError("Invalid ceiling height")
        bounds[1, 2] = ceiling_z.max()
        source += "_ceiling"
    if np.any(bounds[1] <= bounds[0]) or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Invalid room volume or grid spacing")
    size = bounds[1] - bounds[0]
    spacing = max(spacing, float(np.sqrt(np.prod(size[:2]) / 6400)))
    nx, ny = np.minimum(160, np.maximum(1, np.ceil(size[:2] / spacing).astype(int)))
    x = bounds[0, 0] + (np.arange(nx) + 0.5) * size[0] / nx
    y = bounds[0, 1] + (np.arange(ny) + 0.5) * size[1] / ny
    inset = min(0.05, size[2] * 0.05)
    z = np.linspace(bounds[0, 2] + inset, bounds[1, 2] - inset, 5)
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    return points, {
        "bounds": bounds.tolist(),
        "source": source,
        "shape": [5, int(ny), int(nx)],
        "z_m": z.tolist(),
        "cell_size_xy_m": (size[:2] / [nx, ny]).tolist(),
    }


def frustum_mask(view, points):
    pose = np.asarray(view["camera_to_world_cv_source_z_up"], dtype=float)
    intrinsic = np.asarray(view["K"], dtype=float)
    width, height = view["image_size"]
    if (
        pose.shape != (4, 4)
        or intrinsic.shape != (3, 3)
        or not np.isfinite(pose).all()
        or not np.isfinite(intrinsic).all()
        or min(width, height, intrinsic[0, 0], intrinsic[1, 1]) <= 0
        or not np.allclose(intrinsic[2], [0, 0, 1])
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1.0, atol=1e-5)
    ):
        raise ValueError("Expected valid pinhole calibration and a rigid camera pose")
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    projected = camera @ intrinsic.T
    depth = camera[:, 2]
    return (
        (depth > 1e-6)
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < width * depth)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height * depth)
    )


def select_views(views, graph, workspace, layout, extra_views=3, aliases=None):
    """Prioritize each furniture reference, then greedily maximize newly covered grid cells."""
    categories = {normalize_category(k): normalize_category(v) for k, v in (aliases or {}).items()}
    if any(
        not k or v not in FURNITURE_CATEGORIES or (k in FURNITURE_CATEGORIES and k != v)
        for k, v in categories.items()
    ):
        raise ValueError("Furniture aliases must resolve to a canonical seed category")
    if type(extra_views) is not int or not 0 <= extra_views <= 32:
        raise ValueError("Extra view count must be an integer between 0 and 32")
    if not views or len({v["frame_id"] for v in views}) != len(views):
        raise ValueError("Empty or duplicate observation frames")
    by_path = {str(Path(v["image"]).resolve()): v["frame_id"] for v in views}
    ids = [v["frame_id"] for v in views]
    regions, selected, reasons, excluded = [], [], {}, []
    for node in graph["nodes"]:
        if node.get("type") != "object":
            continue
        label = normalize_category(node.get("category", ""))
        if categories.get(label, label) not in FURNITURE_CATEGORIES:
            excluded.append({"id": node["id"], "category": node.get("category")})
            continue
        frames = list(
            dict.fromkeys(
                by_path[str((workspace / p["rgb"]).resolve())]
                for p in node.get("references", {}).get("views", [])
            )
        )
        regions.append({"id": node["id"], "kind": "furniture_surfaces", "frames": frames})
        if frames:
            if frames[0] not in selected:
                selected.append(frames[0])
            reasons.setdefault(frames[0], []).append(node["id"])
    points, grid = room_grid(layout)
    masks = np.asarray([frustum_mask(v, points) for v in views])
    lookup = {frame: i for i, frame in enumerate(ids)}
    base = (
        masks[[lookup[f] for f in selected]].any(axis=0)
        if selected
        else np.zeros(len(points), bool)
    )
    covered = base.copy()
    steps = []
    for _ in range(extra_views):
        remaining = [i for i, frame in enumerate(ids) if frame not in selected]
        if not remaining:
            break
        best = max(
            remaining,
            key=lambda i: (
                int((masks[i] & ~covered).sum()),
                int(masks[i].sum()),
                -ids[i],
            ),
        )
        gain = int((masks[best] & ~covered).sum())
        if not gain:
            break
        selected.append(ids[best])
        covered |= masks[best]
        steps.append(
            {
                "frame_id": ids[best],
                "new_grid_points": gain,
                "gain_fraction": gain / len(points),
                "cumulative_fraction": float(covered.mean()),
            }
        )
    available = masks.any(axis=0)
    rows = [
        {
            "frame_id": f,
            "reason": "furniture_first" if f in reasons else "new_frustum_coverage",
            "furniture_ids": reasons.get(f, []),
            "coverage_fraction": float(masks[lookup[f]].mean()),
        }
        for f in selected
    ]
    report = {
        "method": "furniture_first_then_greedy_frustum_union",
        "depth_used_for_selection": False,
        "limitation": "Approximate room AABB samples in camera frusta; NO occlusion, resolution or object completeness guarantee.",
        "grid": grid,
        "available_frames": len(views),
        "extra_views_budget": extra_views,
        "initial_frames": selected,
        "selection": rows,
        "extra_steps": steps,
        "furniture_regions": regions,
        "excluded_categories": excluded,
        "furniture_without_reference": [r["id"] for r in regions if not r["frames"]],
        "coverage": {
            "furniture_fraction": float(base.mean()),
            "selected_fraction": float(covered.mean()),
            "all_available_fraction": float(available.mean()),
            "uncovered_but_available_fraction": float((available & ~covered).mean()),
        },
    }
    overlays = {
        "base": base,
        "selected": covered,
        "available": available,
        "per_frame": {str(f): masks[lookup[f]] for f in selected},
    }
    return report, overlays


TOOLS = (
    "sample_depth_regions",
    "fit_surfaces",
    "measure_landmarks",
    "view_completion_evidence",
    "inspect_completion",
)


FUNCTION = "add_missing_objects"


PROMPT = """Complete photograph-supported missing independent objects in this already-refined scene.
Work alone in ONE session. Do not launch other agents/models. Existing background and objects are frozen.
Read job.json, scene_inventory.json, regions.json, views.json and contact_sheets; then read the initial
before/report.json comparison pairs. Read view_selection/selection.json and view_selection/coverage.png for approximate
frustum coverage gaps: this ignores occlusion and is NOT proof that small objects are visible. Each pair is LEFT render, RIGHT real photo at the SAME calibrated
camera, with temporary inspection lighting that is NOT saved to the scene. Distinguish temporary lighting differences from genuine shape, material and surface-detail mismatches. Contact sheets are for navigation, not sufficient evidence for small details. Review furniture
tops, open shelves, under-table and floor regions; request additional views/crops where necessary.
Background editing has already handled wall/ceiling-mounted objects, background fixtures and their
attachments/surface content; these are OUT OF SCOPE, even if differences remain visible. Do not add
separate overlays to repair them or spend extra views/measurements on them. Focus this session on missing
independent objects on or inside furniture and on the floor.
Match observed instances to the current render and scene_inventory, including background-authored objects absent from the graph.
When similar objects overlap or face different directions, check their occupied positions from complementary angles.
In the existing region reason, record the visible count, the matched inventory IDs and any unmatched position with its frame numbers.
A single ID can account for only one physical item. If overlap makes the match ambiguous, use the existing depth/landmark tools to compare a point on each visible item with the inventory bounds.
Add a separately supported unmatched instance with its own evidence; leave an unresolved count uncertain.
Honor user_excluded_objects in job.json: those exact instances were explicitly declined by the user.
Do not reconstruct them under either their reserved IDs or new completion IDs; record them as out_of_scope
if encountered. This restriction does not exclude other photograph-supported instances of the same category.
Honor user_required_model_routes in job.json as well: an unbuilt instance assigned to trellis must retain
that modeling route. Record it as out_of_scope/pending assembly in this procedural completion session;
do not create a procedural substitute under its reserved ID or a new ID, and do not read stages 05/06.
Explicit user_required_objects in job.json must each appear in candidates.json under their reserved ID.
Review their supplied identity and requested actual support using the photos. For an add decision, retain
source_instance_id, support_id and relation exactly; do not replace the requested instance with a new ID.
If the evidence is insufficient or a modeling-route constraint prevents addition, record uncertain or
out_of_scope with a concrete reason. Never claim an unbuilt requested object was added.
Do not use segmented clouds, scan meshes, generated references, old tests, other repositories or stages 05/06.

Candidate Room.py is in candidate/. Edit ONLY the BODY of add_missing_objects(scene).
Do not edit SHELL, existing object recipes, assets, framework, metadata, cameras, lighting or existing
materials. Use ordinary bpy and the existing group_fixture helper; create separate materials for new parts.
For additions, match the visible base colors in the real photos and use reasonable material roughness;
assign separate materials to visibly distinct parts. Do not leave default-white placeholders where the
photos support another color. Geometry, scale and placement take priority. You may reconstruct text,
logos, printed patterns and fine textures, including UV mapping, when supported by the reference photos;
match the visible instance rather than merely a recognizable category. Reproduce observed silhouette,
proportions, visible component structure, material response and surface-feature layout. Do not replace
clearly visible features with generic templates or random decoration. Preserve clearly resolved structure, count, proportions and distinctive surface patterns. For irregular
or densely repeated geometry, match the overall envelope, distribution, dominant orientation and material
appearance; once these agree, local arrangement and fine irregularities need not be identical. Record
these small approximations in the summary and do not rebuild solely to refine them. This does not excuse
wrong overall shape, placement, missing major components or visibly different materials. Simplify
unsupported/unresolvable details and state the uncertainty. Do not invent unreadable text or unsupported details.
Keep new texture data reproducible from add_missing_objects(scene), using embedded data or generation
code as needed, without dependencies on temporary scratch files. Use glTF-compatible material nodes
and embedded image textures so the appearance survives GLB export and subsequent scene rebuilds.
Map photo textures only to the corresponding observed surface, excluding background and occluders;
do not wrap a whole-object photograph over unrelated parts. Prefer packed PNG/JPEG images with their
correct color-space setting over manually decoded pixel buffers; avoid applying color conversion twice.
When changing a shape or pose, update dependent labels, attachments and contact points together so they
remain on the visible surface and physically connected; inspect normals/UVs before changing global materials.
Each add row represents exactly one independently manipulable physical item. Add instance_count=1 after checking the photograph. Use instance-specific evidence: do not manufacture sheet counts or divide an unresolved pile into evenly spaced boxes. Leave unresolved counts uncertain. Split distinguishable loose items into distinct IDs, evidence boxes, supports and handles, including items in a row or stack. A single sealed package or mechanically connected assembly can have multiple modeled parts. If the photograph cannot establish individual identities or count, mark the ambiguous contents uncertain.
Keep every new object an independent named group with category and rests_on=<actual ID> or attached_to.
Use support_part when the support is articulated. Choose its exact evaluated node name from the inventory support_parts: use the fixed body for objects on the cabinet top and the moving part for objects carried by it. Geometry is Blender Z-up metres.
Do not add invisible supports or generic filler. Existing objects with wrong
geometry/placement are findings, NOT permission to duplicate or edit them.

First write candidates.json:
{"candidates":[{"id":"completion_mug_001","category":"mug","decision":"add","instance_count":1,
"existing_object_id":null,"support_id":"table0","relation":"rests_on","support_part":null,
"evidence":[{"frame_id":7,"box":[10,20,50,80]}],"reason":"visible in ..."}],
"regions":[{"id":"floor","status":"checked","reason":"..."}]}
Decisions: add/existing/uncertain/out_of_scope. All supplied region IDs must be recorded exactly once;
region status checked or insufficient. Reuse a reserved graph ID only when it really is that unbuilt
instance; otherwise use completion_<category>_<number>. No ID may collide with an existing scene object.
Non-add candidates stay in the report; uncertain evidence is never an instruction to invent geometry.
Check every visible occupied surface and open compartment in the chosen furniture views, not just the
most prominent items. If an object's existence, identity and principal extent are supported, uncertain
internal or hidden detail is not a reason to omit it: reconstruct the supported visible structure and
note the uncertainty. Seek an additional useful view for unresolved in-scope contents; never invent
contents behind closed or occluded surfaces. Recheck coverage before spending time on fine refinement.

Depth is original uint16 millimetres, positive camera Z, 0 invalid; pixel coordinates refer to full
undistorted ORIGINAL images. Crop results state their pixel transform. Measure visible trustworthy
surfaces with sample_depth_regions, fit_surfaces, measure_landmarks; reject mixed surfaces and occluders.
For ray_plane/triangulate, pass rays=[{"frame_id":...,"pixel":[u,v]}]; points is reserved for
3D world XYZ in distance/project. Use returned sample filenames and manifest asset paths, not guessed paths.
For uncertain scale or orientation, project proposed world landmarks back to the calibrated image and
compare their extent with the observed object before building. Use multiple views where needed.
Priors are not measured dimensions. Record measurements and uncertainty
in scratch/measurements.md. Fit principal shape, metric position and scale first, not hidden detail.
A support's bounding-box top is NOT necessarily its tabletop/shelf; use actual surfaces.

Batch the initial additions, then call inspect_completion. It rebuilds once, checks existing geometry,
materials/animations, declared finite-mesh contact, and sampled penetration, then returns same-camera
comparison images. On the FIRST and FINAL inspection, read ALL full-scene pairs and object_comparisons
for EVERY addition. These are ID-labelled photo/render crops from the same full renders, not separate
builds; use view_completion_evidence only when another detail crop is useful. Between these complete
reviews, inspect the changed objects, their supports/neighbours and affected views; do not repeatedly
open unchanged object crops. If a shared material or helper changes, review every affected object.
Check silhouette, proportions, structure, placement and visible appearance. Collect issues across
objects and correct the affected objects in ONE batch, then inspect once for that batch. Address known
major visual discrepancies in that batch alongside geometry diagnostics, rather than postponing them
until the final report. Keep resolved distinctive shape and surface features; a photo texture does not
replace the visible three-dimensional silhouette or component arrangement.
Never rebuild separately for each object or minor edit. Repeat only for supported omissions or material errors in shape, placement, major structure or appearance,
not merely because a small difference remains. Keep a correction batch focused on its identified problems;
do not append unrelated cosmetic edits. Confirm intended source replacements actually took effect before
rebuilding. Stop when the above reconstruction criteria are met; note tolerable approximations in summary
rather than treating exact local resemblance as a requirement for pass. Unresolved geometry diagnostics
and significant errors must still be reported honestly; do not relabel them to force acceptance.
For each correction call inspect_completion with target_ids of ALL assets affected by the edit (including shared helpers and dependent children). Batch substantive fixes together. Intermediate checks verify geometry across the whole room but render only the affected evidence frames. Two corrections on the same evidence without reducing a target's outstanding geometry checks exhaust its retries; leave it for review unless a new training frame or relevant calibrated depth sample supports another attempt. For visual-only issues, spend this same limited allowance on significant mismatches, not cosmetic details. New depth_samples must be filenames from sample_depth_regions that measure the target. A repeated request for identical inspected files reuses its result.
When further work would only revisit stalled targets, restore the last inspected Room.py and candidates.json if edited, then call inspect_completion(final=true) to complete all remaining camera views of that same build. Open every final pair and object comparison before writing review.json. After finalization, no more recipe rebuilds are allowed in this session. At wind-down keep the last inspected object roster, use at most one final changed build, and finish review even if quality issues remain.
There is no fixed total round count. Read budget_status.json before each new edit batch.
The 60-minute/default configured time and tool budgets are SOFT: when reached, finish the CURRENT batch,
inspect and review it, save review.json and stop. Do not begin another batch or add scope after that.
Three consecutive construction failures end further build attempts; record the unresolved failure.
Do not rebuild/render manually in shell.
The geometry checker is not a proof of completeness or physical stability; review its diagnostics.
After your final inspection, freeze Room.py AND candidates.json. If validation is failed or
evidence is insufficient, report it honestly; never edit a report to make it pass.

Write review.json AFTER opening final views:
{"source_sha256":"<returned hash>","candidates_sha256":"<returned hash>",
"inspection":"<returned inspection name>","reviewed_frames":[7,8],
"pass":true,"issues":[],"summary":"...",
"objects":[{"id":"completion_mug_001","reviewed_frames":[7],"pass":true,
"issues":[],"summary":"Shape, placement and appearance checked against the paired crop."}]}
Record every added ID exactly once in objects, with at least one of its evidence frames reviewed.
Only use pass=true when all final supplied views and all object crops were reviewed and additions satisfy
the reconstruction criteria above. Apply those SAME criteria to each object's pass: tolerable local
approximations belong in summary, not a failure solely for being non-identical. A blocking visual issue
must describe a supported, significant mismatch in extent, placement, principal shape/component structure
or distinctive appearance. Unresolved geometry diagnostics require pass=false and explicit issues.
A complete review records those findings for downstream contact correction. Do not remove difficult
objects simply to make checks pass.
Finish with a concise summary of additions, supports and unresolved areas.
Do not change existing materials or lighting.
"""


def install_hook(source):
    tree = ast.parse(source)
    if any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == FUNCTION
        for n in ast.walk(tree)
    ):
        raise ValueError("Completion hook is already installed")
    main, export = room_export_boundary(tree)
    if any(
        isinstance(n, (ast.Return, ast.Raise)) and n.lineno < export.lineno for n in ast.walk(main)
    ):
        raise ValueError("Room exits before the completion hook")
    finalizers = [
        (node, statement.value)
        for node in tree.body
        if isinstance(node, ast.If)
        for statement in node.body
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
        and statement.value.func.id == "bind_candidate_supports"
    ]
    if finalizers:
        if any(k.arg == "after_placement" for _, call in finalizers for k in call.keywords):
            raise ValueError("Contact finalizer already has a completion callback")
        if len(finalizers) > 1:
            guard = ast.parse('if __name__ in ("__main__", "room_py_exec"):\n    pass').body[0].test
            for owner, call in finalizers:
                if (
                    ast.dump(owner.test) != ast.dump(guard)
                    or owner.orelse
                    or owner.lineno <= main.end_lineno
                    or not isinstance(owner.body[-1], ast.Expr)
                    or owner.body[-1].value is not call
                    or len(call.args) not in (2, 3)
                    or call.keywords
                    or not isinstance(call.args[0], ast.Name)
                    or call.args[0].id != "ROOM"
                ):
                    raise ValueError("Ambiguous contact finalizer")
                if any(not isinstance(ast.literal_eval(value), dict) for value in call.args[1:]):
                    raise ValueError("Contact finalizer requires literal bindings and translations")
            if tree.body[-1] is not finalizers[-1][0]:
                raise ValueError("Unexpected code after the final contact placement")
        call = finalizers[-1][1]
        raw = source.encode()
        lines = raw.splitlines(keepends=True)
        end = sum(map(len, lines[: call.end_lineno - 1])) + call.end_col_offset - 1
        raw = raw[:end] + b", after_placement=add_missing_objects" + raw[end:]
        result = raw.decode().splitlines(keepends=True)
        result.insert(main.lineno - 1, f"def {FUNCTION}(scene):\n    pass\n\n\n")
        installed = "".join(result)
        source_contract(installed)
        return installed
    lines = source.splitlines(keepends=True)
    lines.insert(
        export.lineno - 1,
        " " * export.col_offset + f"{FUNCTION}({export.value.func.value.id})\n",
    )
    lines.insert(main.lineno - 1, f"def {FUNCTION}(scene):\n    pass\n\n\n")
    result = "".join(lines)
    source_contract(result)
    return result


def source_contract(source):
    tree = ast.parse(source)
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == FUNCTION]
    if len(found) != 1:
        raise ValueError("Expected one add_missing_objects function")
    node = found[0]
    expected = ast.parse("def add_missing_objects(scene):\n    pass").body[0]
    node.body = [ast.Pass()]
    if ast.dump(node) != ast.dump(expected):
        raise ValueError("Only the completion function body may change")
    return ast.dump(tree, include_attributes=False)


def compose_pairs(report, box=None):
    for row in report["views"]:
        with (
            Image.open(row["render"]) as render,
            Image.open(row["original"]) as original,
        ):
            left, right = render.convert("RGB"), original.convert("RGB")
        if left.size != right.size:
            raise ValueError("Render and photograph have different dimensions")
        bounds = list(box) if box is not None else [0, 0, *left.size]
        left, right = left.crop(bounds), right.crop(bounds)
        w, h = left.size
        scale = min(1.0, 900 / h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        canvas = Image.new("RGB", (size[0] * 2 + 8, size[1] + 28), "#202020")
        canvas.paste(left.resize(size), (0, 28))
        canvas.paste(right.resize(size), (size[0] + 8, 28))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 5), f"RENDER frame {row['frame_id']}", fill="white")
        draw.text((size[0] + 12, 5), f"REAL frame {row['frame_id']}", fill="white")
        suffix = "full" if box is None else "_".join(map(str, box))
        pair = Path(row["render"]).with_name(f"pair_{suffix}.jpg")
        canvas.save(pair, quality=95)
        row.update(
            pair=str(pair),
            original_box=bounds,
            display_scale_xy=[size[0] / w, size[1] / h],
            render_origin_xy=[0, 28],
            real_origin_xy=[size[0] + 8, 28],
        )
    return report


def object_comparisons(job, report, candidates):
    import html

    by_frame = {v["frame_id"]: v for v in report["views"]}
    output = job / "views" / report["inspection"] / "objects"
    output.mkdir(exist_ok=True)
    rows, cards = [], []
    for candidate in candidates:
        evidence = []
        for item in candidate["evidence"]:
            frame = by_frame[item["frame_id"]]
            with Image.open(frame["original"]) as image:
                w, h = image.size
            x0, y0, x1, y1 = item["box"]
            padx, pady = (
                max(12, round((x1 - x0) * 0.2)),
                max(12, round((y1 - y0) * 0.2)),
            )
            box = [
                max(0, x0 - padx),
                max(0, y0 - pady),
                min(w, x1 + padx),
                min(h, y1 + pady),
            ]
            view = compose_pairs({"views": [dict(frame)]}, box)["views"][0]
            evidence.append(view)
            relative = os.path.relpath(view["pair"], output)
            cards.append(
                "<article><h3>"
                + html.escape(candidate["id"])
                + " / frame "
                + str(item["frame_id"])
                + "</h3><p>LEFT render / RIGHT photograph; support: "
                + html.escape(candidate["support_id"])
                + '</p><img style="max-width:100%" src="'
                + html.escape(relative, quote=True)
                + '"></article>'
            )
        rows.append(
            {
                "id": candidate["id"],
                "category": candidate["category"],
                "support_id": candidate["support_id"],
                "views": evidence,
            }
        )
    write(output / "index.json", rows)
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Object comparisons</title>'
        + "<style>body{font:16px system-ui;margin:24px}article{margin:24px 0}</style>"
        + "".join(cards)
    )
    return rows


def assess_completion_review(job, inspection, review):
    """Return handoff blockers and quality findings for the exact inspected room."""
    validation = inspection["validation"]
    findings = list(validation["issues"])
    blockers = []
    if inspection.get("scope", "full") != "full" or not inspection.get("frames"):
        blockers.append("Final full-scene evidence has not been rendered")
    if validation.get("protected_scene_unchanged") is False:
        blockers.append("Protected scene geometry changed")
    if not validation["pass"] and not findings:
        blockers.append("Missing geometry inspection findings")
    if (
        check_scope(job, full=True) != inspection["source_sha256"]
        or digest(job / "candidates.json") != inspection["candidates_sha256"]
    ):
        return [*blockers, "Candidate changed after inspection"], findings
    if not review:
        return [*blockers, "Visual review pending"], findings
    if any(
        review.get(k) != inspection[k] for k in ("source_sha256", "candidates_sha256", "inspection")
    ):
        return [*blockers, "Visual review belongs to another inspection"], findings
    if set(review.get("reviewed_frames", [])) != set(inspection["frames"]):
        blockers.append("Incomplete full-frame review")

    additions = {
        c["id"]: c for c in read(job / "candidates.json")["candidates"] if c["decision"] == "add"
    }
    rows = review.get("objects")
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        return [*blockers, "Invalid object review list"], findings
    ids = [r.get("id") for r in rows]
    if len(ids) != len(additions) or set(ids) != set(additions):
        return [*blockers, "Object review IDs do not match additions"], findings
    for row in rows:
        frames = row.get("reviewed_frames", [])
        evidence = {e["frame_id"] for e in additions[row["id"]]["evidence"]}
        if not frames or not set(frames).issubset(evidence):
            blockers.append("Incomplete object evidence: " + row["id"])
    for row in [review, *rows]:
        passed, issues = row.get("pass"), row.get("issues")
        if type(passed) is not bool or not isinstance(issues, list) or (not passed and not issues):
            blockers.append("Incomplete review verdict: " + row.get("id", "room"))
        elif issues:
            for finding in issues:
                if finding not in findings:
                    findings.append(finding)
    return blockers, findings


def validate_candidates(job):
    document = read(job / "candidates.json")
    inventory = {x["id"]: x for x in read(job / "scene_inventory.json")["objects"]}
    views = {v["frame_id"]: v for v in read(job / "views.json")}
    regions = {r["id"] for r in read(job / "regions.json")}
    excluded = set(read(job / "job.json").get("user_excluded_objects", []))
    required_routes = read(job / "job.json").get("user_required_model_routes", {})
    required_objects = {
        item["id"]: item for item in read(job / "job.json").get("user_required_objects", [])
    }
    rows = document.get("regions", [])
    if len(rows) != len(regions) or {r["id"] for r in rows} != regions:
        raise ValueError("Every inspection region must have one decision")
    for row in rows:
        if row.get("status") not in ("checked", "insufficient") or not row.get("reason"):
            raise ValueError("Invalid region decision or missing reason")
    seen, added = set(), []
    for row in document["candidates"]:
        identity = row["id"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", identity) or identity in seen:
            raise ValueError("Invalid or duplicate candidate ID")
        seen.add(identity)
        decision = row["decision"]
        if decision not in (
            "add",
            "existing",
            "uncertain",
            "out_of_scope",
        ) or not row.get("reason"):
            raise ValueError("Invalid candidate decision or missing reason")
        if decision == "existing" and row.get("existing_object_id") not in inventory:
            raise ValueError("An existing candidate must reference the current inventory")
        if (
            identity in required_objects
            and decision == "existing"
            and row.get("existing_object_id") != identity
        ):
            raise ValueError("Requested identity conflicts with existing asset")
        if decision == "add":
            if type(row.get("instance_count")) is not int or row["instance_count"] != 1:
                raise ValueError(
                    f"{identity}: confirm one independently distinguishable physical instance"
                )
            requested = required_objects.get(identity)
            if requested and any(
                row.get(key) != requested[key]
                for key in ("source_instance_id", "support_id", "relation")
            ):
                raise ValueError(f"{identity}: requested source or support mismatch")
            if required_routes.get(identity) == "trellis":
                raise ValueError(
                    f"{identity}: requested mesh route conflicts with procedural completion"
                )
            if identity in excluded or row.get("existing_object_id") in excluded:
                raise ValueError("Explicitly excluded instance cannot be added")
            if identity in inventory or not row.get("category") or row.get("existing_object_id"):
                raise ValueError("New asset conflicts with existing identity")
            if row.get("relation") not in ("rests_on", "attached_to") or not row.get("support_id"):
                raise ValueError("Missing declared support or attachment")
            parts = inventory.get(row["support_id"], {}).get("support_parts")
            if parts and row.get("support_part") not in parts:
                raise ValueError(
                    f"{identity}: choose a supporting node belonging to {row['support_id']}: {parts}"
                )
            if not row.get("evidence"):
                raise ValueError("Missing photographic evidence")
            added.append(row)
        for evidence in row.get("evidence", []):
            view = views.get(evidence["frame_id"])
            if view is None:
                raise ValueError("Unknown evidence frame")
            box = evidence["box"]
            if len(box) != 4 or any(type(x) is not int for x in box):
                raise ValueError("Expected four integer pixel coordinates")
            x0, y0, x1, y1 = box
            w, h = view["image_size"]
            if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
                raise ValueError("Evidence box outside original image")
    missing_requested = required_objects.keys() - seen
    if missing_requested:
        raise ValueError(f"Missing decisions for requested IDs: {sorted(missing_requested)}")
    supports = inventory.keys() | {r["id"] for r in added}
    parents = {r["id"]: r["support_id"] for r in added}
    for identity, parent in parents.items():
        if parent not in supports:
            raise ValueError("Unknown support identity")
        visited = {identity}
        while parent in parents:
            if parent in visited:
                raise ValueError("Cyclic support hierarchy")
            visited.add(parent)
            parent = parents[parent]
    return added


def preview_files(additions):
    """List the complete round-trip deliverables of one isolated, reviewed batch."""
    return {
        "build/Room.blend",
        "build/Room.glb",
        "build/baked.glb",
        "build/room_layout.json",
        "build/readback.json",
        "candidate/Room.py",
        "candidates.json",
        "review.json",
        *(f"build/assets/{row['id']}.glb" for row in additions),
    }


def verified_completion_preview(job, source):
    """Check that a closed, reviewed batch still matches its frozen input and all delivered files."""
    progress = read(job / "progress.json") if (job / "progress.json").is_file() else {}
    if not (
        progress.get("status") == "verified_preview"
        and progress.get("readback")
        and (progress.get("verified") or progress.get("quality") == "needs_review")
        and progress.get("source") == source
        and (job / "delivery.json").is_file()
    ):
        raise ValueError("A verified object-completion preview from the current room is required")
    check_scope(job, full=True)
    additions = validate_candidates(job)
    receipts = read(job / "delivery.json")
    if (
        not read(job / "build/readback.json").get("pass")
        or set(receipts) != preview_files(additions)
        or any(digest(job / name) != sha for name, sha in receipts.items())
    ):
        raise ValueError("Verified preview files changed")
    return additions


def install_completion_assets(job, room, additions, *, copy_asset=os.link):
    """Register the individual GLBs and editable recipes alongside the completed room."""
    from scene_initialization.export_editable_room import write_mesh_recipe

    asset_index = read(room / "manifest.json")
    entries = []
    for item in additions:
        name = item["id"]
        directory = room / "Objects/Procedural" / name
        directory.mkdir(parents=True)
        copy_asset(job / "build/assets" / (name + ".glb"), directory / (name + ".glb"))
        write_mesh_recipe(directory, name, item["category"])
        with (directory / "object.md").open("a") as handle:
            handle.write("\nRoom geometry is authored by add_missing_objects in Room.py.\n")
        entries.append(
            {
                "object": name,
                "category": item["category"],
                "id": name,
                "glb": str((directory / (name + ".glb")).relative_to(room)),
                "parent_id": item["support_id"],
                "support_part": item.get("support_part"),
            }
        )
    asset_index["completion_assets"] = entries
    write(room / "manifest.json", asset_index)


def contact_sheets(job, views):
    destination = job / "contact_sheets"
    destination.mkdir(exist_ok=True)
    for start in range(0, len(views), 24):
        sheet = Image.new("RGB", (960, 6 * 190), "#222222")
        draw = ImageDraw.Draw(sheet)
        for index, view in enumerate(views[start : start + 24]):
            with Image.open(view["image"]) as image:
                thumbnail = image.convert("RGB")
                thumbnail.thumbnail((236, 160))
            x, y = (index % 4) * 240, (index // 4) * 190
            sheet.paste(thumbnail, (x, y + 24))
            draw.text((x + 4, y + 4), str(view["frame_id"]), fill="white")
        sheet.save(destination / f"sheet_{start // 24:03d}.jpg", quality=85)


def recover_inspection(job):
    """Restore the last verified build if a previous candidate worker was interrupted."""
    state = read(job / "observation.json")
    build, backup = job / "build", job / "build_previous"
    hashes = state.get("artifacts", {})

    def matches(root):
        return bool(hashes) and all(
            (root / name).is_file() and digest(root / name) == sha for name, sha in hashes.items()
        )

    if not backup.exists() and state["status"] != "building":
        return
    if hashes and not matches(build):
        if not matches(backup):
            raise ValueError("Neither candidate build matches the last complete inspection")
        if build.exists():
            shutil.rmtree(build)
        backup.rename(build)
    elif backup.exists():
        shutil.rmtree(backup)
    if not hashes and build.exists():
        shutil.rmtree(build)
    state["status"] = "observed" if hashes else "prepared"
    write(job / "observation.json", state)


def correction_evidence(job, rows, samples):
    """Identify distinct training views and valid depth samples overlapping each target."""
    regions = []
    for sample in set(samples):
        if not re.fullmatch(r"measurement_[0-9]+\.json", sample):
            raise ValueError("Expected a depth sample filename from this session")
        sample_rows = read(job / "scratch" / sample).get("regions")
        if not sample_rows:
            raise ValueError("Expected a sample_depth_regions result")
        regions.extend(r for r in sample_rows if r["valid"] > 0)
    evidence = {}
    for row in rows:
        keys = set()
        for item in row["evidence"]:
            frame = item["frame_id"]
            keys.add(f"frame-{frame}")
            x, y, right, bottom = item["box"]
            for region in regions:
                if region["frame_id"] == frame and any(
                    x <= u < right and y <= v < bottom for u, v in region["pixels"]
                ):
                    keys.add(f"depth-{frame}-{region['box']}")
        evidence[row["id"]] = keys
    return evidence


def correction_progress(previous, targets, candidates, validation, evidence):
    """Track the best outstanding diagnostic count per asset and retries on unchanged evidence."""
    counts = dict.fromkeys((c["id"] for c in candidates), 0)
    for issue in validation["issues"]:
        for identity in set(issue.get("ids", [])) | {issue.get("id")}:
            if identity in counts:
                counts[identity] += 1
    progress = dict(previous)
    for identity, count in counts.items():
        past = previous.get(identity, {})
        known = set(past.get("evidence", []))
        fresh = evidence[identity] - known
        best = past.get("best", count)
        stalls = past.get("stalls", 0)
        # A previously clean object can acquire a regression when its neighbour moves.
        new_episode = past.get("count") == 0 and count > 0
        if not past or fresh or new_episode or count < best:
            stalls = 0
        elif identity in targets:
            stalls += 1
        progress[identity] = {
            "count": count,
            "best": count if fresh or new_episode else min(best, count),
            "stalls": stalls,
            "evidence": sorted(known | evidence[identity]),
        }
    return progress


def baseline_views(job, frames, log):
    missing = [
        f for f in frames if not (job / "views/before" / f"frame_{f:05d}/render.png").is_file()
    ]
    if missing:
        worker(job, {"action": "view", "version": "before", "frames": missing}, log)


def complete_inspection_views(job, state, candidates, frames):
    """Complete the same hashed build's missing cameras without repeating geometry or baking."""
    last = state["last"]
    if any(digest(job / "build" / n) != h for n, h in state["artifacts"].items()):
        raise ValueError("Inspected geometry changed before final observation")
    if last.get("scope") != "local":
        return last
    folder = job / "views" / last["inspection"]
    baseline_views(job, frames, folder / "baseline-final.log")
    missing = sorted(set(frames) - set(last["frames"]))
    views = {r["frame_id"]: r for r in last["views"]}
    if missing:
        log = folder / "final.log"
        worker(
            job,
            {"action": "view", "version": last["inspection"], "frames": missing},
            log,
        )
        views.update((r["frame_id"], r) for r in read(log.with_suffix(".result.json"))["views"])
    report = dict(last, scope="full", frames=frames, views=[views[f] for f in frames])
    report["object_comparisons"] = object_comparisons(job, report, candidates)
    if (
        check_scope(job, full=True) != last["source_sha256"]
        or digest(job / "candidates.json") != last["candidates_sha256"]
    ):
        raise ValueError("Candidate changed during final observation")
    write(folder / "report.json", report)
    state["last"] = report
    write(job / "observation.json", state)
    return report


def inspect(job: Path, targets=(), samples=(), final=False) -> dict:
    """Check the full candidate geometry and render the cameras needed for this edit batch."""
    sha = check_scope(job, full=True)
    candidates = validate_candidates(job)
    state = read(job / "observation.json")
    spec = read(job / "job.json")
    candidates_sha = digest(job / "candidates.json")
    last = state.get("last")
    ids = {row["id"] for row in candidates}
    all_frames = sorted(
        set(spec["initial_frames"]) | {e["frame_id"] for c in candidates for e in c["evidence"]}
    )
    budget = read(job / "budget_status.json")
    window = budget["deadline_utc"]

    def winding_down():
        current = read(job / "budget_status.json")
        return (
            current["wind_down"]
            or time.time() >= window
            or current["tool_calls"] >= current["step_budget"]
        )

    closing = winding_down()
    same = last and sha == last["source_sha256"] and candidates_sha == last["candidates_sha256"]
    if same:
        if not (final or closing):
            return last
        state["final_window"] = window
        write(job / "observation.json", state)
        return complete_inspection_views(job, state, candidates, all_frames)
    if state.get("final_window") == window:
        raise ValueError(
            "Rebuilds closed. Restore Room.py and candidates.json from the last inspection and finish its review."
        )
    if state["consecutive_failures"] >= spec["max_build_failures"]:
        raise ValueError("Consecutive candidate build failure limit reached")
    before = {}
    if last:
        snapshot = read(job / "views" / last["inspection"] / "candidates.json")
        before = {c["id"]: c for c in snapshot["candidates"] if c["decision"] == "add"}
    targets = set(targets)
    if targets - (ids | before.keys()):
        raise ValueError("Correction target is outside the current or last inspected additions")
    # Derive inventory/evidence changes from the actual files; recipe-only edits must name their targets.
    targets.update(row["id"] for row in candidates if row != before.get(row["id"]))
    targets.update(before.keys() - ids)
    if last and not targets and (ids or before) and sha != last["source_sha256"]:
        raise ValueError("Name the affected target_ids for this recipe correction")
    if closing and last and ids - before.keys():
        raise ValueError("Wind-down: retain the inspected batch and finish its review")
    evidence = correction_evidence(job, candidates, samples)
    progress = state.get("correction_progress", {})
    if (
        last
        and targets
        and all(
            t in ids
            and progress.get(t, {}).get("stalls", 0) >= 2
            and not evidence[t].difference(progress[t]["evidence"])
            for t in targets
        )
    ):
        raise ValueError(
            "These targets exhausted two corrections without measurable progress. Supply new target evidence or restore the last inspected files and call inspect_completion(final=true)."
        )
    finishing = final or closing
    if finishing:
        # Reserve the one final rebuild before Blender starts, including failed/interrupted attempts.
        state["final_window"] = window
    number = state.get("attempts", 0) + 1
    state.update(attempts=number, status="building")
    write(job / "observation.json", state)
    name = f"inspection_{number:03d}"
    out = job / "views" / name
    out.mkdir(parents=True)
    build = job / "build"
    previous = job / "build_previous"
    if previous.exists():
        raise ValueError("Interrupted candidate build requires recovery")
    if build.exists():
        build.rename(previous)
    build.mkdir()
    whole = not last or finishing or not targets
    # Moving an added support can move its descendants, including children reparented this batch.
    affected_ids = set(targets)
    children = {}
    for row in [*before.values(), *candidates]:
        children.setdefault(row["support_id"], set()).add(row["id"])
    pending = list(targets)
    while pending:
        unseen = children.get(pending.pop(), set()) - affected_ids
        affected_ids.update(unseen)
        pending.extend(unseen)
    affected = [row for row in candidates if row["id"] in affected_ids]
    frames = (
        all_frames
        if whole
        else sorted(
            {
                e["frame_id"]
                for row in [
                    *affected,
                    *(before[t] for t in affected_ids if t in before),
                ]
                for e in row["evidence"]
            }
        )
    )
    try:
        baseline_views(job, frames, out / "baseline.log")
        worker(
            job,
            {
                "action": "inspect",
                "frames": frames,
                "name": name,
                "candidates": candidates,
                "source_sha256": sha,
            },
            out / "build.log",
        )
        if check_scope(job, full=True) != sha or digest(job / "candidates.json") != candidates_sha:
            raise ValueError("Recipe or inventory changed during inspection")
        validation = read(out / "validation.json")
        report = dict(
            read(out / "report.json"),
            source_sha256=sha,
            candidates_sha256=candidates_sha,
            inspection=name,
            validation=validation,
        )
        report["scope"] = "full" if whole else "local"
        progress = correction_progress(progress, targets, candidates, validation, evidence)
        report["stalled_targets"] = sorted(t for t in ids if progress[t]["stalls"] >= 2)
        report["object_comparisons"] = object_comparisons(
            job, report, candidates if whole else affected
        )
        report["object_comparisons_page"] = str(out / "objects/index.html")
        shutil.copy2(job / "candidate/Room.py", out / "Room.py")
        shutil.copy2(job / "candidates.json", out / "candidates.json")
        write(out / "report.json", report)
        if winding_down():
            state["final_window"] = window
        state.update(
            correction_progress=progress,
            successful_builds=state["successful_builds"] + 1,
            consecutive_failures=0,
            status="observed",
            last=report,
            artifacts={
                n: digest(build / n) for n in ("Room.blend", "Room.glb", "room_layout.json")
            },
        )
        write(job / "observation.json", state)
        if previous.exists():
            shutil.rmtree(previous)
        return report
    except BaseException as exc:
        if winding_down():
            state["final_window"] = window
        if build.exists():
            shutil.rmtree(build)
        if previous.exists():
            previous.rename(build)
        state.update(
            status="observed" if state.get("last") else "failed",
            consecutive_failures=state["consecutive_failures"] + 1,
            error=f"{type(exc).__name__}: {exc}",
        )
        write(job / "observation.json", state)
        raise


def view_evidence(job, frames, box=None):
    sha = check_scope(job)
    available = {v["frame_id"]: v for v in read(job / "views.json")}
    if (
        not frames
        or len(frames) > 12
        or len(set(frames)) != len(frames)
        or any(f not in available for f in frames)
    ):
        raise ValueError("Request 1 to 12 distinct registered frames")
    if box is not None:
        if len(frames) != 1 or len(box) != 4:
            raise ValueError("A crop requires one original frame and a pixel rectangle")
        x0, y0, x1, y1 = box
        w, h = available[frames[0]]["image_size"]
        if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
            raise ValueError("Crop exceeds original image")
    state = read(job / "observation.json")
    if state.get("status") == "prepared":
        version = "before"
    elif state.get("status") == "observed" and state["last"]["source_sha256"] == sha:
        version = state["last"]["inspection"]
    else:
        raise ValueError("Inspect the changed candidate before requesting views")
    # A crop of an already observed render needs no Blender process or scene rebuild.
    root = job / "views" / version
    cached = [(frame, root / f"frame_{frame:05d}" / "render.png") for frame in frames]
    if all(path.is_file() for _, path in cached):
        report = {
            "version": version,
            "frames": frames,
            "views": [
                {
                    "frame_id": frame,
                    "render": str(path),
                    "original": available[frame]["image"],
                }
                for frame, path in cached
            ],
        }
        return compose_pairs(report, box)
    request_id = len(list((job / "scratch").glob("view_*.request.json"))) + 1
    log = job / "scratch" / f"view_{request_id:04d}.log"
    worker(job, {"action": "view", "frames": frames, "version": version, "box": box}, log)
    return read(log.with_suffix(".result.json"))


def check_scope(job: Path, *, full=False):
    """Check the protected source and the committed input before each batch."""
    source = job / "candidate/Room.py"
    baseline = read(job / "baseline.json")
    if source.is_symlink() or source_contract(source.read_text()) != baseline["source_contract"]:
        raise ValueError("Edits outside the completion hook")
    if full:
        for path, expected in baseline["inputs"].items():
            if digest(Path(path)) != expected:
                raise ValueError(f"Changed completion input: {path}")
    return digest(source)


def worker(job, request, log):
    config = read(job / "job.json")
    remaining = config["deadline"] - time.time()
    if remaining <= 0:
        raise TimeoutError("Completion deadline reached before Blender could start")
    path = log.with_suffix(".request.json")
    write(path, dict(request, job=str(job)))
    script = Path(__file__).parent / "blender/inspect_completion.py"
    command = [
        config["blender"],
        "-b",
        "-noaudio",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--python-expr",
        "import os,sys;sys.stdout.flush();os._exit(0)",
        "--",
        str(path),
    ]
    with log.open("w") as stream:
        result = subprocess.run(
            english_blender_command(command),
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=remaining,
        )
    if result.returncode:
        raise RuntimeError(f"Blender inspection failed: {log.read_text()[-1800:]}")
    action = request["action"]
    if action in {"baseline", "inspect", "view"}:
        report = (
            job / "views/before/report.json"
            if action == "baseline"
            else job / "views" / request["name"] / "report.json"
            if action == "inspect"
            else log.with_suffix(".result.json")
        )
        write(report, compose_pairs(read(report), request.get("box")))


class ObjectCompleter:
    """Prepare and inspect a batch against one fingerprinted cumulative scene."""

    def __init__(self, workspace: Path, settings: dict):
        self.workspace = workspace.resolve()
        self.stage = self.workspace / "scene_refinement"
        self.job = self.workspace / ".completion-work"
        self.settings = settings
        if (
            "timeout_seconds" in settings
            and not 0 < settings["wind_down_seconds"] < settings["timeout_seconds"]
        ):
            raise ValueError("Completion wind-down must fall inside the stage budget")

    def select_observations(self, deadline: float | None = None) -> tuple[list[dict], dict]:
        """Validate training RGB-D and save the reproducible furniture and coverage selection."""
        job, stage = self.job, self.stage
        parsing = self.workspace / "scene_parsing"
        layout = read(stage / "scene_layout.json")
        graph = read(parsing / "graph.json")
        observations = read(parsing / "observations/manifest.json")
        rows = observations["frames"]
        image_signatures = observations["inputs"]["source_sha256"]
        views = []
        for item in rows:
            if item["split"] != "train":
                raise ValueError("Completion requires training observations")
            depth = (parsing / "observations" / item["depth"]).resolve()
            if item["model"] != "PINHOLE" or not depth.is_relative_to(
                (parsing / "observations").resolve()
            ):
                raise ValueError(f"Invalid calibrated observation for frame {item['frame_index']}")
            if not depth.is_file() or not Path(item["image"]).is_file():
                raise FileNotFoundError(f"Missing RGB-D for frame {item['frame_index']}")
            if (
                digest(depth) != item["sha256"]
                or digest(Path(item["image"])) != image_signatures[item["image"]]
            ):
                raise ValueError(f"Changed RGB-D evidence for frame {item['frame_index']}")
            views.append(
                {
                    key: item[key]
                    for key in (
                        "image",
                        "image_size",
                        "K",
                        "camera_to_world_cv_source_z_up",
                    )
                }
                | {"frame_id": item["frame_index"], "depth": str(depth)}
            )
        by_id = {v["frame_id"]: v for v in views}
        for node in graph["nodes"]:
            for ref in node.get("references", {}).get("views", []):
                if by_id.get(ref["frame_id"], {}).get("image") != ref["rgb"]:
                    raise ValueError(f"Unmatched graph frame for {node['id']}")
        config = dict(
            self.settings,
            room=str(stage / "room"),
            preview=str(stage),
            capture=str(parsing / "observations/manifest.json"),
            max_build_failures=3,
            deadline=deadline or time.time() + self.settings["timeout_seconds"],
        )
        write(job / "job.json", config)
        floor = [o["bbox_max"][2] for o in layout["objects"] if o["category"] == "floor"]
        ceilings = [o for o in layout["objects"] if o["category"] == "ceiling"]
        height_source = "layout"
        if floor and ceilings and max(c["bbox_min"][2] for c in ceilings) <= min(floor):
            worker(job, {"action": "shell_height"}, job / "height.log")
            height = read(job / "shell_height.json")["ceiling_z"]
            for ceiling in ceilings:
                ceiling["bbox_min"] = [*ceiling["bbox_min"][:2], height]
            height_source = "verified_shell_plane"
        selection, overlays = select_views(
            views,
            graph,
            parsing,
            layout,
            self.settings["extra_views"],
            self.settings.get("furniture_aliases"),
        )
        frames = selection["initial_frames"]
        if not frames:
            raise ValueError("No initial completion views")
        selection["height_source"] = height_source
        write(job / "view_selection/selection.json", selection)
        layers = overlays["base"].astype(np.uint8) + overlays["selected"].astype(np.uint8)
        colors = np.array([[75, 75, 80], [65, 164, 136], [76, 144, 212]], np.uint8)
        grid = layers.reshape(selection["grid"]["shape"])
        panels = np.concatenate([plane[::-1] for plane in grid], axis=1)
        img = Image.fromarray(colors[panels])
        img.resize((img.width * 5, img.height * 5), Image.Resampling.NEAREST).save(
            job / "view_selection/coverage.png"
        )
        return views, selection

    def prepare(self, deadline: float | None = None) -> dict:
        """Render same-camera baseline comparisons and freeze the editable room hook."""
        job, stage = self.job, self.stage
        parsing = self.workspace / "scene_parsing"
        source = stage / "room/Room.py"
        views, selection = self.select_observations(deadline)
        frames = selection["initial_frames"]
        config = read(job / "job.json")
        config["initial_frames"] = frames
        write(job / "job.json", config)
        write(job / "views.json", views)
        write(
            job / "regions.json",
            selection["furniture_regions"]
            + [
                {"id": "__floor__", "kind": "floor"},
                {"id": "__overview__", "kind": "overview"},
            ],
        )
        (job / "scratch").mkdir(exist_ok=True)
        (job / "candidate").mkdir(exist_ok=True)
        installed = install_hook(source.read_text())
        (job / "candidate/Room.py").write_text(installed)
        write(
            job / "baseline.json",
            {
                "source_contract": source_contract(installed),
                "inputs": {
                    str(p): digest(p)
                    for p in (
                        source,
                        stage / "manifest.json",
                        parsing / "graph.json",
                        parsing / "observations/manifest.json",
                        job / "views.json",
                        job / "regions.json",
                    )
                },
            },
        )
        write(
            job / "observation.json",
            {"status": "prepared", "successful_builds": 0, "consecutive_failures": 0},
        )
        contact_sheets(job, views)
        print(
            f"[Scene refinement · Completion] {len(frames)} initial views from {len(views)} training frames. Rendering baseline.",
            flush=True,
        )
        worker(job, {"action": "baseline", "frames": frames}, job / "baseline.log")
        baseline = read(job / "baseline.json")
        for path in (
            job / "scene_inventory.json",
            job / "view_selection/selection.json",
        ):
            baseline["inputs"][str(path)] = digest(path)
        # Keep the original RGB-D bindings valid across inspection, resume and delivery.
        observations = read(parsing / "observations/manifest.json")
        images = observations["inputs"]["source_sha256"]
        for frame in observations["frames"]:
            baseline["inputs"][frame["image"]] = images[frame["image"]]
            depth = (parsing / "observations" / frame["depth"]).resolve()
            baseline["inputs"][str(depth)] = frame["sha256"]
        write(job / "baseline.json", baseline)
        return selection

    async def edit(self, deadline: float) -> dict | None:
        """Run one batch editing session and record available token counts across retries."""
        job = self.job
        time_left = deadline - time.time()
        if time_left <= 0:
            raise TimeoutError("Completion evidence preparation exhausted the budget")
        soft = deadline - self.settings["timeout_seconds"] + self.settings["wind_down_seconds"]
        prior = read(job / "budget_status.json") if (job / "budget_status.json").exists() else {}
        write(
            job / "budget_status.json",
            {
                "deadline_utc": soft,
                "wind_down": time.time() >= soft,
                "step_budget": self.settings["step_budget"],
                "tool_calls": 0,
            },
        )
        prompt = PROMPT.replace("before/report.json", "views/before/report.json").replace(
            "The 60-minute/default configured time and tool budgets are SOFT:",
            "The wind-down time and tool budgets in budget_status.json are soft; the session also has a hard wall-clock deadline:",
        )
        if (
            prior
            or (job / "observation.json").is_file()
            and read(job / "observation.json").get("last")
        ):
            prompt += "\nResume from the saved evidence and any complete candidate inspection.\n"
        spec = SessionSpec(
            prompt=prompt,
            cwd=job,
            tool_arguments=tuple(scene_tool_arguments(job, server="complete", names=TOOLS)),
            model=self.settings["model"],
            reasoning_effort=self.settings["reasoning_effort"],
            timeout_seconds=time_left,
            step_budget=0,
        )
        session_path = job / "session.json"
        previous = read(session_path) if session_path.is_file() else {}
        totals = dict(previous.get("usage") or {})
        partial = bool(
            previous.get("incomplete")
            or previous.get("status") == "running"
            or (prior and not previous)
        )
        write(
            session_path,
            {"status": "running", "usage": totals or None, "incomplete": partial},
        )
        result = None
        reported = None
        inspections = set()
        with (job / "codex.log").open("a", buffering=1) as diagnostics:
            spec.log = lambda message: print(message, file=diagnostics)
            async for event in CodexHarness().run(spec):
                blocks = getattr(event, "content", [])
                active_tools = [b for b in blocks if isinstance(b, ToolUseBlock)]
                inspections.update(
                    b.id for b in active_tools if b.name.endswith("__inspect_completion")
                )
                finished = {
                    b.tool_use_id for b in blocks if isinstance(b, ToolResultBlock)
                } & inspections
                if finished or isinstance(event, SessionResult):
                    inspections.difference_update(finished)
                    observation = job / "observation.json"
                    last = read(observation).get("last") if observation.is_file() else None
                    if last:
                        current = (last["inspection"], last.get("scope", "full"))
                        if current != reported:
                            number = int(current[0].removeprefix("inspection_"))
                            print(
                                f"[Scene refinement · Completion] Inspection {number} · {current[1]} scene · "
                                f"{len(last['frames'])} views checked",
                                flush=True,
                            )
                            reported = current
                calls = len(active_tools)
                if calls:
                    budget = read(job / "budget_status.json")
                    budget["tool_calls"] += calls
                    budget["wind_down"] = (
                        time.time() >= soft or budget["tool_calls"] >= budget["step_budget"]
                    )
                    write(job / "budget_status.json", budget)
                if isinstance(event, SessionResult):
                    result = event
        if result is None:
            raise RuntimeError("Completion editor returned no terminal event")
        usage = (result.raw or {}).get("usage") or None
        for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
            if usage and key in usage:
                totals[key] = totals.get(key, 0) + usage[key]
        budget_expired = bool(result.stopped and time.time() >= deadline)
        write(
            session_path,
            {
                "status": "finished",
                "stopped": result.stopped,
                "error": result.is_error,
                "usage": totals or None,
                "incomplete": partial or not bool(usage),
            },
        )
        if result.is_error and not budget_expired:
            with (job / "codex.log").open("a") as diagnostics:
                print((result.raw or {}).get("error_events", []), file=diagnostics)
            raise RuntimeError(
                "Completion editor failed; see the completion work directory's codex.log"
            )
        return totals or None

    def run(self, *, resume: bool = False, preview: bool = False) -> Path:
        """Run against a committed room. Parent-only trials stay in the isolated workspace."""
        stage, job = self.stage, self.job
        mode = "Resume" if resume else "Start"
        print(f"[Scene refinement · Completion] {mode} {self.workspace.name}", flush=True)
        with _lock_run(self.workspace):
            state = read(stage / "manifest.json")
            if "objects" not in state["completed"]:
                raise ValueError("Finish parent–child refinement before object completion")
            if "completion" in state["completed"]:
                if resume:
                    for name, sha in state["products_sha256"].items():
                        if digest(stage / name) != sha:
                            raise ValueError(f"Changed completion artifact: {name}")
                    return stage
                raise FileExistsError("Completion is already published")
            if "contacts" in state["completed"]:
                raise ValueError(
                    "This room already has contact corrections from the earlier stage order"
                )
            started = time.monotonic()
            deadline = time.time() + self.settings["timeout_seconds"]
            for name, sha in state["products_sha256"].items():
                if digest(stage / name) != sha:
                    raise ValueError(f"Changed refinement artifact: {name}")
            source = digest(stage / "manifest.json")
            if job.exists():
                if (
                    resume
                    and not preview
                    and (job / "source.json").is_file()
                    and read(job / "source.json")
                    == {"sha256": source, "preview": True, "settings": self.settings}
                ):
                    progress = read(job / "progress.json")
                    last = read(job / "observation.json")["last"]
                    packaged = progress["status"] == "verified_preview"
                    if packaged:
                        verified_completion_preview(job, source)
                    elif (
                        progress["status"] != "needs_review"
                        or progress.get("inspection") != last["inspection"]
                    ):
                        raise ValueError(
                            "Complete the full-room preview and its review before publication"
                        )
                    if not packaged:
                        config = read(job / "job.json")
                        write(job / "job.json", {**config, "deadline": deadline})
                    progress["preview"] = False
                    self.deliver(state, last, progress, False, deadline, packaged=packaged)
                    return stage
                if (
                    not resume
                    or not (job / "source.json").is_file()
                    or read(job / "source.json")
                    != {"sha256": source, "preview": preview, "settings": self.settings}
                ):
                    raise FileExistsError(
                        "Existing completion work requires matching input, settings and --resume"
                    )
            else:
                job.mkdir()
                write(
                    job / "source.json",
                    {"sha256": source, "preview": preview, "settings": self.settings},
                )
            (stage / "previews/completion/index.md").unlink(missing_ok=True)
            old_report = read(job / "progress.json") if (job / "progress.json").is_file() else {}
            elapsed = old_report.get("seconds", 0)
            progress = dict(
                status="preparing",
                preview=preview,
                published=False,
                seconds=elapsed,
                source=source,
            )

            def record(status, **details):
                progress.update(
                    status=status,
                    seconds=round(elapsed + time.monotonic() - started, 2),
                    **details,
                )
                write(job / "progress.json", progress)
                from viewer.write_candidate_summary import write_refinement_index

                if (self.workspace / "manifest.json").is_file():
                    write_refinement_index(self.workspace, steps=("completion",))

            record("preparing")
            try:
                if (
                    not (job / "views/before/report.json").exists()
                    or not (job / "scene_inventory.json").is_file()
                ):
                    self.prepare(deadline)
                else:
                    check_scope(job, full=True)
                    config = read(job / "job.json")
                    config["deadline"] = deadline
                    write(job / "job.json", config)
                if resume:
                    recover_inspection(job)
                    if (
                        old_report.get("status") == "verified_preview"
                        and preview
                        and (job / "delivery.json").is_file()
                    ):
                        check_scope(job, full=True)
                        if not read(job / "build/readback.json").get("pass"):
                            raise ValueError("Missing verified preview readback")
                        receipts = read(job / "delivery.json")
                        if set(receipts) != preview_files(validate_candidates(job)) or any(
                            digest(job / name) != sha for name, sha in receipts.items()
                        ):
                            raise ValueError("Verified preview files changed")
                        write(job / "progress.json", old_report)
                        write_completion_summary(job, old_report, read(job / "views.json"))
                        return job / "progress.json"
                selection = read(job / "view_selection/selection.json")
                (stage / "previews/contacts/index.md").unlink(missing_ok=True)
                record(
                    "editing",
                    frames=selection["selection"],
                    coverage=selection["coverage"],
                )
                previous = (
                    read(job / "observation.json").get("last")
                    if resume and (job / "observation.json").is_file()
                    else None
                )
                reuse = (
                    previous
                    and old_report.get("inspection") == previous["inspection"]
                    and (old_report.get("verified") or old_report.get("status") == "needs_review")
                )
                if (
                    reuse
                    and not assess_completion_review(
                        job,
                        previous,
                        read(job / "review.json") if (job / "review.json").is_file() else {},
                    )[0]
                ):
                    usage = old_report.get("usage")
                else:
                    print(
                        "[Scene refinement · Completion] Compare photos with the room inventory",
                        flush=True,
                    )
                    usage = asyncio.run(self.edit(deadline))
                session = read(job / "session.json") if (job / "session.json").is_file() else {}
                progress["usage_incomplete"] = bool(session.get("incomplete") or not usage)
                if session.get("stopped"):
                    progress["stop_reason"] = session["stopped"]
                last = read(job / "observation.json").get("last")
                if last is None:
                    print(
                        "[Scene refinement · Completion] Paused · no complete candidate inspection",
                        flush=True,
                    )
                    record("partial", issue="No complete candidate inspection", usage=usage)
                    return job / "progress.json"
                review = read(job / "review.json") if (job / "review.json").exists() else {}
                candidates = read(job / "views" / last["inspection"] / "candidates.json")
                blockers, findings = assess_completion_review(job, last, review)
                issues = blockers + findings
                verified = not issues
                if all(
                    review.get(k) == last[k]
                    for k in ("inspection", "source_sha256", "candidates_sha256")
                ):
                    progress["object_reviews"] = {
                        row["id"]: {
                            "pass": row.get("pass"),
                            "issues": row.get("issues", []),
                        }
                        for row in review.get("objects", [])
                        if "id" in row
                    }
                record(
                    "partial" if blockers else "inspected",
                    inspection=last["inspection"],
                    frames=[
                        next(
                            (row for row in selection["selection"] if row["frame_id"] == f),
                            {"frame_id": f, "reason": "candidate_evidence"},
                        )
                        for f in last["frames"]
                    ],
                    candidates=candidates["candidates"],
                    regions=candidates["regions"],
                    usage=usage,
                    issues=issues,
                    verified=verified,
                    scope=last.get("scope", "full"),
                    stalled_targets=last.get("stalled_targets", []),
                )
                if not blockers:
                    self.deliver(state, last, progress, preview, deadline)
                if preview or blockers:
                    write_completion_summary(job, progress, read(job / "views.json"))
                print(
                    f"[Scene refinement · Completion] {progress['status']} · "
                    f"{len(issues)} open checks · {progress['seconds']:.1f}s",
                    flush=True,
                )
                return job / "progress.json" if preview or blockers else stage
            except Exception as exc:
                session = read(job / "session.json") if (job / "session.json").is_file() else {}
                record(
                    "failed",
                    issue=str(exc),
                    usage=session.get("usage"),
                    usage_incomplete=session.get("incomplete", True),
                )
                raise

    def deliver(
        self,
        state: dict,
        inspection: dict,
        progress: dict,
        preview: bool,
        deadline: float,
        *,
        packaged: bool = False,
    ) -> None:
        """Bake a reviewed batch once. Publish only after independent export readback."""
        import tempfile

        from .room.rebuild_room import verify_exported_bindings

        delivery_started = time.monotonic()
        job, stage = self.job, self.stage
        review = read(job / "review.json")
        blockers, findings = assess_completion_review(job, inspection, review)
        if blockers:
            raise ValueError("Incomplete completion handoff: " + "; ".join(blockers))
        document = read(job / "candidates.json")
        progress.update(
            issues=findings,
            verified=not findings,
            candidates=document["candidates"],
            regions=document["regions"],
            object_reviews={
                row["id"]: {"pass": row["pass"], "issues": row["issues"]}
                for row in review["objects"]
            },
        )
        progress["quality"] = (
            "needs_review"
            if (
                findings
                or any(r["status"] == "insufficient" for r in progress["regions"])
                or any(
                    c["decision"] in {"uncertain", "out_of_scope"} for c in progress["candidates"]
                )
            )
            else "completed"
        )
        observed = read(job / "observation.json")["artifacts"]
        build = job / "build"
        if any(digest(build / name) != sha for name, sha in observed.items()):
            raise ValueError("Inspected candidate artifacts have changed")
        additions = validate_candidates(job)
        print(
            f"[Scene refinement · Completion] Verify handoff · {len(additions)} added objects",
            flush=True,
        )
        if not packaged:
            worker(job, {"action": "package", "candidates": additions}, job / "package.log")
            verify_exported_bindings(build / "Room.glb", build / "baked.glb")
            worker(job, {"action": "readback"}, job / "readback.log")
        if not read(build / "readback.json").get("pass"):
            raise ValueError("Completion export failed independent readback")
        check_scope(job, full=True)
        progress.update(
            status="verified_preview" if preview else "published",
            published=not preview,
            readback=True,
        )
        if time.time() > deadline:
            raise TimeoutError("Completion verification exceeded the time budget")
        if preview:
            write(
                job / "delivery.json",
                {name: digest(job / name) for name in sorted(preview_files(additions))},
            )
            progress["seconds"] = round(
                progress["seconds"] + time.monotonic() - delivery_started, 2
            )
            write(job / "progress.json", progress)
            return
        # Make independent copies only for files that change. Existing linked files are immutable.
        with tempfile.TemporaryDirectory(dir=self.workspace) as tmp:
            candidate = Path(tmp) / "scene_refinement"
            shutil.copytree(stage, candidate, copy_function=os.link, ignore=ignore_browsing_indexes)
            for src, dst in (
                (build / "Room.blend", candidate / "room.blend"),
                (build / "baked.glb", candidate / "room.glb"),
                (build / "room_layout.json", candidate / "scene_layout.json"),
                (job / "candidate/Room.py", candidate / "room/Room.py"),
            ):
                dst.unlink()
                os.link(src, dst)
            install_completion_assets(job, candidate / "room", additions)
            previews = candidate / "previews/completion"
            previews.mkdir(parents=True)
            coverage_image = job / "view_selection/coverage.png"
            if coverage_image.is_file():
                os.link(coverage_image, previews / "coverage.png")
            for kind, folder in (
                ("before", job / "views/before"),
                ("after", job / "views" / inspection["inspection"]),
            ):
                for frame in inspection["frames"]:
                    render = folder / f"frame_{frame:05d}/render.png"
                    with Image.open(render) as image:
                        image.convert("RGB").save(previews / f"{kind}-{frame}.jpg", quality=92)
            progress["frames"] = [
                {
                    "frame_id": f,
                    "reason": next(
                        (r["reason"] for r in progress["frames"] if r["frame_id"] == f),
                        "candidate_evidence",
                    ),
                }
                for f in inspection["frames"]
            ]
            progress["seconds"] = round(
                progress["seconds"] + time.monotonic() - delivery_started, 2
            )
            write(previews / "report.json", progress)
            write_completion_summary(job, progress, read(job / "views.json"), published=candidate)
            state["completed"].append("completion")
            state["completion"] = {
                "published": True,
                "added": len(additions),
                "report": "previews/completion/report.json",
                "quality": progress["quality"],
            }
            state["runtime"]["steps"]["Object completion"] = {
                "seconds": progress["seconds"],
                "status": "complete",
                "timing_basis": "active_wall_clock",
                "incomplete": progress["usage_incomplete"],
                **(progress["usage"] or {}),
            }
            state["runtime"]["seconds"] = sum(
                s.get("seconds", 0) for s in state["runtime"]["steps"].values()
            )
            state["products_sha256"] = {
                str(p.relative_to(candidate)): digest(p)
                for p in candidate.rglob("*")
                if p.is_file() and p != candidate / "manifest.json"
            }
            write(candidate / "manifest.json", state)
            if time.time() > deadline:
                raise TimeoutError("Verified publication exceeded the time budget")
            from .room.save_refinement_checkpoint import carry_checkpoints

            carry_checkpoints(stage, candidate)
            publish_directory(candidate, stage, exchange=True)
        shutil.rmtree(job)


def completion_tools():
    from pydantic import Field

    from .tools import ToolParamsModel
    from .tools.measure_observations import OBJECT_TOOLS

    class ViewParams(ToolParamsModel):
        frames: list[int]
        box: tuple[int, int, int, int] | None = None

    class BatchParams(ToolParamsModel):
        target_ids: list[str] = Field(default_factory=list)
        depth_samples: list[str] = Field(default_factory=list)
        final: bool = False

    return {name: OBJECT_TOOLS[name] for name in TOOLS[:3]} | {
        "view_completion_evidence": (
            ViewParams,
            "View calibrated render/photo pairs with an optional original-pixel crop.",
        ),
        "inspect_completion": (
            BatchParams,
            "First inspect the batch. For corrections specify affected target_ids and optional new depth_samples. Call with final=true on the checked sources for full-frame review.",
        ),
    }


def run_completion_tool(job: Path, name: str, arguments: dict) -> dict:
    """Run a room-bound measurement, evidence request or checked batch reconstruction."""
    from .tools.measure_observations import run_measurement

    check_scope(job)
    params = completion_tools()[name][0].model_validate(arguments)
    if name == "inspect_completion":
        output = inspect(job, params.target_ids, params.depth_samples, params.final)
    elif name == "view_completion_evidence":
        output = view_evidence(job, params.frames, params.box)
    else:
        output = run_measurement(job, name, params)
    budget = read(job / "budget_status.json")
    return dict(
        output,
        session_budget={
            **budget,
            "wind_down": budget["wind_down"] or time.time() >= budget["deadline_utc"],
        },
    )

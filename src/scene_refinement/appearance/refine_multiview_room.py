"""Schedule multiview calibration, scene reviews, visual trials and delivery selection."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

from agent.run_codex_session import ReviewSessions
from utils.store_artifacts import file_sha256 as digest
from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_json as write

from .check_scene_appearance import (
    compare_appearance,
    compare_visual_candidates,
    compose_evidence,
    measure_appearance,
    priority_surfaces,
    reduce_trial_step,
    release_trial_blends,
    repeated_visual_edit,
    select_exposure_candidate,
    shortlist_previous_scene,
    summarize_psnr,
    validate_priority_checks,
    verify_visual_candidate,
)
from .prepare_appearance_inputs import (
    UnsupportedCandidateEdit,
    assert_inputs_current,
    restrict_texture_edits,
    run_blender,
    select_appearance_views,
)
from .review_appearance_edit import (
    AppearanceEditEvidence,
    AppearanceResponseError,
    PreparedAppearanceEdit,
    prepare_material_files,
    request_decision,
    validate_visual_review,
)
from .review_scene_appearance import (
    appearance_todos,
    compose_scene_review,
    identify_appearance_todos,
    plan_review_trials,
    recover_review_trials,
    review_components,
    review_history,
    schedule_appearance_todos,
    window_light_anchors,
)

UPSTREAM_REVISION = "280ec652f43576ee775c12a3b53c9fae13b336d6"


def multiview_round_directory(root, number):
    name = "multiview_calibration" if number == 1 else "multiview_review"
    return root / "passes" / f"{number:03d}_{name}"


def appearance_task_label(tasks, index, max_rounds, categories):
    """Label the actual scheduled task, including its place in this round after a restart."""
    task = tasks[index]
    number = task.get("round", 1)
    prefix = f"[Scene refinement · Appearance] Round {number}/{max_rounds}"
    if task["phase"] == "multiview_calibration":
        return f"{prefix} · Calibrate materials and lighting"
    if task["phase"] == "multiview_review":
        return f"{prefix} · Review shared views and plan proposals"

    proposals = [
        i
        for i, row in enumerate(tasks)
        if row.get("round") == number and row.get("proposal") and not row.get("retry_of")
    ]
    position = sum(i <= index for i in proposals)
    target = str(task["proposal"]["changes"][0]["target"])
    category = categories.get(target)
    name = (
        "room"
        if target == "__scene__"
        else (
            f"{category.replace('_', ' ')} #{target}" if target.isdigit() and category else target
        )
    )
    retry = " (retry)" if task.get("retry_of") else ""
    return f"{prefix} · Proposal {position}/{len(proposals)}{retry} · {task['dimension']} · {name}"


def independent_material_tasks(tasks, workers, usage, args):
    capacity = workers
    history = usage["by_phase"].get("global_materials", usage)
    if args.appearance_token_budget and history.get("known_tokens") and history.get("sessions"):
        average = history["known_tokens"] / history["sessions"]
        remaining = args.appearance_token_budget - usage["known_tokens"]
        capacity = min(capacity, max(1, int(remaining / average)))
    batch, owners = [], set()
    for task in tasks:
        if (
            len(batch) >= capacity
            or task["phase"] != "global_materials"
            or len(task["targets"]) != 1
            or task.get("dimension") not in ("material", "texture")
            or task.get("retry_of")
            or task.get("material_proposal")
            or task.get("decision_validated")
            or task["status"] not in ("pending", "running")
            or task["round"] != tasks[0]["round"]
            or task["targets"][0] in owners
        ):
            break
        batch.append(task)
        owners.add(task["targets"][0])
    return batch


async def request_material_proposals(jobs, args):
    results = await asyncio.gather(
        *(
            request_decision(directory, edit.context, edit.images, args, "global_materials")
            for directory, edit in jobs
        ),
        return_exceptions=True,
    )
    for (directory, _), result in zip(jobs, results):
        if isinstance(result, (AppearanceResponseError, ValueError, TypeError, KeyError)):
            write(directory / "proposal_error.json", {"error": str(result)})
        elif isinstance(result, BaseException):
            raise result
        elif not (directory / "decision.json").is_file():
            write(directory / "decision.json", result)


def material_proposal_scope(edit):
    # Reuse an independent proposal on a new baseline only while its material slots, lighting and
    # evidence frames still match.
    data = [
        edit.context["surfaces"],
        edit.context["lighting"],
        edit.context["fit_frames"],
        edit.context.get("scene_proposal"),
        edit.context.get("current_round_trials"),
        edit.context.get("instance_surface_keys"),
        edit.context.get("shared_parameter_options"),
    ]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def report_progress(stage, record):
    """Publish one current summary for the terminal and viewer from the actual task ledger."""

    tasks = record["tasks"]
    active = next(
        (t for t in tasks if t["status"] in ("running", "pending")),
        tasks[-1] if tasks else {},
    )
    usage = session_usage(stage)
    selected = read(stage / "views.json") if (stage / "views.json").exists() else {}
    frames = selected.get("fit_frames", [])
    current = stage / "current"
    baseline = stage / "baseline"

    def score(directory):
        if frames and (directory / "metrics.json").exists():
            return {"fit": summarize_psnr(read(directory / "metrics.json"), frames)}

    summary = dict(
        workflow="multiview",
        render_device=record["parameters"].get("appearance_render_device", "CPU"),
        status=record["status"],
        phase=active.get("phase", "baseline"),
        round=active.get("round", 1),
        round_budget=record["execution_limits"]["max_refinement_rounds"] + 1,
        reason=record.get("error") or record.get("reason") or record.get("review_end_reason"),
        source_quality=record["upstream_status"],
        tasks=[t["phase"] for t in tasks],
        cursor=sum(t["status"] in ("accepted", "provisional", "kept", "rejected") for t in tasks),
        decisions=[
            {k: t.get(k) for k in ("phase", "status", "round", "targets", "reason")}
            for t in tasks
            if t["status"] not in ("pending", "running")
        ],
        sessions=usage["sessions"],
        usage_incomplete=not usage["all_usage_available"],
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        seconds=round(time.time() - record["started_at"], 1),
        before=score(baseline),
        after=score(current),
        current=str(current),
        fit_frames=frames if (current / "result.json").exists() else [],
        holdout_frames=[],
        upstream_revision=UPSTREAM_REVISION,
    )
    write(stage / "progress.json", summary)
    if (stage.parent / "manifest.json").is_file():
        from viewer.write_candidate_summary import write_refinement_index

        write_refinement_index(stage.parent, steps=("appearance",))


def levels_for_surfaces(graph, layout, surfaces):
    """Resolve completed assets and architectural fixtures through their registered parents."""
    rows = {o["id"]: o for o in layout["objects"]}
    levels = {o["id"]: o["level"] for o in graph["nodes"] if o.get("level") is not None}

    def depth(name, visiting):
        if name in levels:
            return levels[name]
        if name in visiting:
            raise ValueError(f"Cyclic appearance support chain at {name}")
        row = rows.get(name, {})
        if row.get("category") in ("wall", "floor", "ceiling"):
            levels[name] = 1
        else:
            parent = row.get("attached_to") or row.get("rests_on")
            parent_depth = depth(parent, visiting | {name}) if parent else None
            if parent_depth is not None:
                levels[name] = parent_depth + 1
        return levels.get(name)

    groups, unresolved = {}, []
    for name in sorted({s["owner"] for s in surfaces if s["owner"]}):
        level = depth(name, set())
        if level is None:
            unresolved.append(name)
        else:
            groups.setdefault(level, []).append(name)
    return groups, unresolved


def assign_surface_levels(surfaces, inputs, layout):

    groups, missing = levels_for_surfaces(inputs, layout, surfaces)
    unresolved = [{"id": key, "reason": "Object has no resolved support chain"} for key in missing]
    unresolved.extend(
        {"mesh": row["mesh"], "reason": "Mesh has no stable object identity"}
        for row in surfaces
        if row["owner"] is None
    )
    return groups, unresolved


def session_usage(root):
    root = Path(root)
    sessions = list((root / "passes").rglob("session.json"))
    origin = root / "usage_origin.json"
    if origin.is_file():
        excluded = read(origin)["excluded_sessions"]
        prior = [p for p in sessions if p.relative_to(root).as_posix() in excluded]
        if len(prior) != len(excluded) or any(
            digest(p) != excluded[p.relative_to(root).as_posix()] for p in prior
        ):
            raise ValueError("A session in the usage baseline is missing or has changed")
        sessions = [p for p in sessions if p not in prior]
    usage = [read(path) for path in sessions]
    totals = {
        key: sum((item.get("usage") or {}).get(key, 0) or 0 for item in usage)
        for key in ("input_tokens", "cached_input_tokens", "output_tokens")
    }
    phases = {}
    for path, item in zip(sessions, usage):
        directory_name = path.relative_to(root).parts[1]
        known_phases = (
            "initial_lighting",
            "calibrate_lighting",
            "global_lighting",
            "level1_materials",
            "level2_materials",
            "level3_materials",
            "global_materials",
        )
        phase = item.get("phase") or next(
            (
                name
                for name in known_phases
                if directory_name.endswith("_" + name) or directory_name == name
            ),
            directory_name,
        )
        row = phases.setdefault(phase, {"sessions": 0, "known_tokens": 0})
        row["sessions"] += int(not item.get("transport_rate_limited"))
        row["known_tokens"] += item["total_tokens"] or 0
    waits = sum(bool(item.get("transport_rate_limited")) for item in usage)
    return {
        "sessions": len(sessions) - waits,
        "rate_limited_requests": waits,
        "known_tokens": sum(item["total_tokens"] or 0 for item in usage),
        **totals,
        "by_phase": phases,
        "all_usage_available": all(item["total_tokens"] is not None for item in usage),
        "note": "Input tokens include cached tokens. A zero budget is unlimited. Missing usage is unreported.",
    }


def appearance_review_limits(args):
    return {
        "max_refinement_rounds": args.appearance_max_refinement_rounds,
        "token_budget": args.appearance_token_budget,
        "stop_on_refinement_limit": getattr(args, "appearance_stop_on_refinement_limit", True),
    }


def appearance_review_stop(task, usage, args):
    limits = appearance_review_limits(args)
    if task and task.get("refinement_iteration", 0) > limits["max_refinement_rounds"]:
        return {
            "kind": "refinement_round_limit",
            "limit": limits["max_refinement_rounds"],
            "next_round": task["refinement_iteration"],
            "targets": task["targets"],
            "message": "Follow-up limit reached. The best candidate and pending work are available for review.",
        }
    if limits["token_budget"] > 0 and usage["known_tokens"] >= limits["token_budget"]:
        return {
            "kind": "token_budget",
            "limit": limits["token_budget"],
            "used": usage["known_tokens"],
            "message": "Token budget reached. The best candidate and remaining work are available for review.",
        }
    return None


def pause_for_appearance_review(record, usage, condition):
    record.update(
        status="partial",
        usage=usage,
        reason=condition["message"],
        review_required=True,
        stop_condition=condition,
    )


def collect_applied_material_recipes(stage, tasks):
    recipes, sources, unknown, requests = {}, {}, [], []
    fields = {
        "kind",
        "category",
        "color",
        "base_color_scale",
        "roughness",
        "metallic",
        "transmission",
        "ior",
        "specular_ior_level",
        "emission_color",
        "emission_strength",
        "query",
        "tile_size_m",
        "roughness_scale",
        "metallic_scale",
        "transmission_scale",
        "specular_ior_level_scale",
        "pattern_strength",
        "normal_strength",
        "roughness_map_weight",
        "photo_contrast",
        "photo_gain",
    }
    for index, task in enumerate(tasks):
        if task["status"] not in ("accepted", "provisional") or task.get("superseded_for_delivery"):
            continue
        request_path = Path(stage) / task["directory"] / "candidate/request.json"
        if not request_path.is_file():
            if task["phase"] not in (
                "initial_lighting",
                "calibrate_lighting",
                "global_lighting",
            ):
                unknown.append(
                    {
                        "directory": task["directory"],
                        "reason": "Cannot recover a material recipe without its executed request",
                    }
                )
            continue
        request = read(request_path)
        if not request.get("materials"):
            continue
        try:
            directory = request_path.relative_to(Path(stage) / "intermediate/appearance").parts[0]
        except ValueError:
            directory = ""
        match = re.fullmatch(r"run_(\d+)", directory)
        sequence = int(match.group(1)) if match else None
        requests.append((sequence, index, request_path, request))
    versioned = [sequence is not None for sequence, _, _, _ in requests]
    if any(versioned) and not all(versioned):
        raise ValueError(
            "Mixed request paths lack sufficient run provenance to establish their adoption order"
        )
    if all(versioned):
        requests.sort(key=lambda row: (row[0], row[1]))
    order_basis = (
        "run_sequence_then_record_order"
        if requests and all(versioned)
        else "unversioned_input_order"
    )
    for _, _, request_path, request in requests:
        checksum = digest(request_path)
        sources[str(request_path)] = checksum
        provenance = {"request": str(request_path), "sha256": checksum}
        for operation in request["materials"]:
            declaration = {key: value for key, value in operation.items() if key in fields}
            identifier = operation["surface_id"]
            if operation["kind"] in ("photo", "pbr", "procedural"):
                recipes[identifier] = {
                    "texture_operation": declaration,
                    "parameter_operations_after": [],
                    "sources": [provenance],
                    "order_basis": order_basis,
                    "meaning": "Accepted operations in application order, not evaluated shader or texel values.",
                }
            elif operation["kind"] == "multiview":
                recipes[identifier] = {
                    "texture_operation": {
                        key: operation[key]
                        for key in (
                            "kind",
                            "surface_id",
                            "mode",
                            "map",
                            "map_sha256",
                            "weight",
                        )
                    },
                    "parameter_operations_after": [],
                    "sources": [provenance],
                    "order_basis": order_basis,
                }
            elif operation["kind"] == "parameters":
                recipe = recipes.setdefault(
                    identifier,
                    {
                        "texture_operation": None,
                        "parameter_operations_after": [],
                        "sources": [],
                        "order_basis": order_basis,
                        "meaning": "Accepted operations in application order, not evaluated shader or texel values.",
                    },
                )
                recipe["parameter_operations_after"].append(declaration)
                recipe["sources"].append(provenance)
    return recipes, sources, unknown


def storage_pause_reason(stage, required_bytes=0):
    if required_bytes < 0:
        raise ValueError("Reserved disk space must be nonnegative")
    free = shutil.disk_usage(stage).free
    if free < 5 * 2**30:
        return f"Less than 5 GiB free ({free / 2**30:.2f} GiB). Retained the working directory."
    if free - required_bytes < 5 * 2**30:
        return f"Available: {free / 2**30:.2f} GiB. The estimated {required_bytes / 2**30:.2f} GiB peak would leave less than 5 GiB."
    return None


def set_texture_edit_permissions(surfaces, background_ids, scope):
    if scope not in ("background", "all"):
        raise ValueError("Unknown appearance texture-edit scope")
    background = set(background_ids)
    for surface in surfaces:
        surface["texture_editable"] = bool(surface.get("owner")) and (
            scope == "all" or surface["owner"] in background
        )
        if surface.get("members"):
            set_texture_edit_permissions(surface["members"], background, scope)


def mark_content_texture_preferences(surfaces, categories):
    pattern = r"\b(?:whiteboard|white board|blackboard|chalkboard|painting|picture|poster|sign|artwork|wall art|art print|portrait print|mural|canvas|calendar|notice board)\b"
    for surface in surfaces:
        mesh = (
            re.sub(r"(?<=[a-z])(?=[A-Z])", " ", surface.get("mesh", ""))
            .replace("_", " ")
            .replace("-", " ")
            .casefold()
        )
        label = " ".join(
            (
                categories.get(surface.get("owner"), ""),
                surface.get("owner") or "",
                surface.get("mesh", ""),
            )
        )
        label = (
            re.sub(r"(?<=[a-z])(?=[A-Z])", " ", label)
            .replace("_", " ")
            .replace("-", " ")
            .casefold()
        )
        sensitive = bool(
            re.search(pattern, label)
            or any(word in label for word in ("壁画", "白板", "黑板", "海报", "画作", "标识"))
        )
        accessory = bool(
            set(mesh.split())
            & {
                "frame",
                "backing",
                "back",
                "tray",
                "fixing",
                "screw",
                "rail",
                "lip",
                "border",
                "mount",
            }
        )
        surface["content_sensitive"] = sensitive
        surface["texture_preference"] = (
            "photo_first"
            if sensitive
            and not accessory
            and surface.get("texture_editable")
            and surface.get("plane") is not None
            else None
        )
        if surface.get("members"):
            mark_content_texture_preferences(surface["members"], categories)


def finalize_masked_surface_restoration(inputs, inventory, selected, record, root, args):
    from .review_appearance_edit import prepare_masked_photo_restoration

    stage = Path(inputs["stage"])
    working = stage / record["working"]
    if not getattr(args, "appearance_restore_masked_textures", True) or not any(
        view.get("mask") for view in inputs["views"]
    ):
        return working
    previous = record.get("masked_surface_restoration", {})
    if previous.get("status") in (
        "accepted",
        "provisional",
        "not_needed",
        "needs_review",
    ):
        return working
    reason = storage_pause_reason(stage, required_bytes=2 * working.stat().st_size)
    if reason:
        record.update(status="partial", reason=reason)
        return None
    number = 1
    while (root / f"masked_texture_restoration/{number:03d}").exists():
        number += 1
    job = root / f"masked_texture_restoration/{number:03d}"
    job.mkdir(parents=True)
    result = {
        "status": "running",
        "directory": str(job.relative_to(stage)),
        "origin": "program",
        "policy": "Restore only unobserved texels inside the official mask. Preserve valid pixels, baseline and regression evidence.",
    }
    record["masked_surface_restoration"] = result
    current = run_blender(
        {
            "blend": str(working),
            "geometry": inventory["geometry"],
            "surfaces_file": str(root / "inventory.json"),
            "summarize": True,
        },
        job / "inspect",
        args.blender,
        render_device=args.appearance_render_device,
    )
    sources = [
        view for view in inputs["views"] if view["frame_id"] not in selected["holdout_frames"]
    ]
    prepared = prepare_masked_photo_restoration(
        current["surfaces"], inventory["surfaces"], sources, inputs["blend"], job
    )
    result.update(
        operations=prepared["operations"],
        skipped=prepared["skipped"],
        unresolved=prepared["unresolved"],
    )
    record["unresolved"].extend(prepared["unresolved"])
    if not prepared["operations"]:
        result["status"] = "needs_review" if prepared["unresolved"] else "not_needed"
        write(job / "report.json", result)
        return working
    reason = storage_pause_reason(stage, required_bytes=2 * working.stat().st_size)
    if reason:
        result["status"] = "partial"
        record.update(status="partial", reason=reason)
        write(job / "report.json", result)
        return None
    candidate = job / "candidate/candidate.blend"
    after = run_blender(
        {
            "blend": str(working),
            "geometry": inventory["geometry"],
            "surfaces_file": str(root / "inventory.json"),
            "materials": prepared["operations"],
            "save_blend": str(candidate),
            "views": selected["views"],
            "render_dir": str(job / "candidate"),
            "samples": args.appearance_samples,
            "max_size": args.appearance_max_size,
        },
        job / "candidate",
        args.blender,
        render_device=args.appearance_render_device,
    )
    result.update(
        candidate_blend=str(candidate.relative_to(stage)),
        candidate_sha256=digest(candidate),
    )
    metrics = measure_appearance(
        selected["views"], after["views"], inventory["surfaces"], job / "candidate"
    )
    targets = sorted(
        {surface["owner"] for surface in inventory["surfaces"] if surface["owner"]}
        - set(selected["unverified_targets"])
    )
    gate = compare_appearance(
        read(root / "current/metrics.json"),
        metrics,
        targets,
        selected["fit_frames"],
        selected["holdout_frames"],
        shared_views=selected.get("shared_views", False),
    )
    original_gate = compare_appearance(
        read(root / "baseline/metrics.json"),
        metrics,
        targets,
        selected["fit_frames"],
        selected["holdout_frames"],
        shared_views=selected.get("shared_views", False),
    )
    restored = after.get("masked_texture_restorations", [])
    parts = ("fit",) if selected.get("shared_views") else ("fit", "holdout")
    bounded = all(part in gate["psnr"] and gate["psnr"][part]["gain_db"] >= -0.01 for part in parts)
    verified = (
        bool(restored)
        and all(item["valid_texels_unchanged"] for item in restored)
        and any(item["restored_texels"] > 0 for item in restored)
    )
    quality_accepted = gate["accepted"] and bounded and verified and original_gate["accepted"]
    advance = quality_accepted
    result.update(
        gate=gate,
        initial_gate=original_gate,
        restored=restored,
        bounded_change=bounded,
        valid_texels_unchanged=verified,
        accepted=quality_accepted,
        candidate_selected=advance,
        selection_policy=args.appearance_search_policy,
    )
    if advance:
        working = candidate
        record["working"] = str(working.relative_to(stage))
        record["working_sha256"] = digest(working)
        write(root / "current/result.json", after)
        write(root / "current/metrics.json", metrics)
        result["status"] = "accepted" if quality_accepted else "provisional"
    else:
        result["status"] = "needs_review"
        record["unresolved"].append(
            {
                "targets": [operation["surface_id"] for operation in prepared["operations"]],
                "reason": "Masked restoration failed a target regression check or the 0.01 dB tolerance. Retained the previous candidate and evidence.",
            }
        )
    write(job / "report.json", result)

    return working


def prepare_appearance_inventory(inputs, args, stage, root, record):
    """Inspect the fixed room and register the shared cameras and first calibration task."""
    print(
        "[Scene refinement · Appearance] Inspect surfaces and render baseline views",
        flush=True,
    )
    source_blend = inputs["blend"]
    inspection = run_blender(
        {
            "blend": source_blend,
            "inspect": True,
            "inspect_multiview": True,
            "texture_owners": None,
            "group_foreground": False,
        },
        root / "inspect",
        args.blender,
        render_device=args.appearance_render_device,
    )
    surfaces = inspection["surfaces"]
    layout = read(Path(inputs["layout"]))
    categories = {
        row["id"]: str(row.get("category", "")).casefold()
        for row in [*inputs["nodes"], *layout.get("objects", [])]
    }
    for surface in surfaces:
        surface["appearance_category"] = categories.get(surface["owner"], "")
        surface["texture_editable"] = surface["owner"] in inputs.get("background_ids", [])
        if "Base Color" not in surface.get("material", {}).get("linked_inputs", []):
            surface.setdefault(
                "original_base_color_linear",
                surface.get("material", {}).get("Base Color"),
            )
    set_texture_edit_permissions(surfaces, inputs.get("background_ids", []), "all")
    mark_content_texture_preferences(surfaces, categories)
    inspection["surfaces"] = surfaces
    groups, unresolved = assign_surface_levels(surfaces, inputs, layout)
    if not any(groups.values()):
        raise ValueError("No editable scene surface has a stable ID")
    selected = select_appearance_views(
        surfaces,
        inputs["views"],
        max_views=args.appearance_max_views,
        distinct_poses=True,
        shared_views=True,
    )
    if len(selected["fit_frames"]) < 2:
        raise ValueError("Multiview refinement requires at least two distinct camera poses")
    restrict_texture_edits(surfaces, categories, selected["views"])
    write(root / "inventory.json", inspection)
    write(root / "views.json", selected)
    record["unresolved"] = unresolved
    record["unresolved"].extend(
        (
            {
                "id": identifier,
                "reason": "The selected photos do not provide the required coverage for this target.",
            }
            for identifier in selected["unverified_targets"]
        )
    )
    first = {
        "phase": "multiview_calibration",
        "targets": sorted(set().union(*groups.values())),
    }
    record["base_task_identities"] = [first]
    record["tasks"] = [
        {
            **first,
            "status": "pending",
            "directory": str(multiview_round_directory(root, 1).relative_to(stage)),
        }
    ]
    record["working"] = inputs["blend"]


def open_proposal_directory(stage, task):
    """Resolve the next attempt without overwriting a previous model receipt."""
    job = stage / task["directory"]
    resume_validation = (
        task["status"] == "pending"
        and (job / "decision.json").is_file()
        and (job / "validation_error.json").is_file()
    )
    if (
        (job / "session.json").exists()
        and (not task.get("decision_validated"))
        and (not resume_validation)
    ):
        attempt = 1
        original_job = job
        while (original_job / f"retry_{attempt:03d}").exists():
            attempt += 1
        job = original_job / f"retry_{attempt:03d}"
        task["directory"] = str(job.relative_to(stage))
    job.mkdir(parents=True, exist_ok=True)
    return job


def export_appearance_candidate(inputs, args, root, record, inventory, selected, working):
    """Export the selected room, reopen its GLB and sign the files used by final verification."""
    stage = Path(inputs["stage"])
    views = selected["views"]
    comparison_frames = selected["fit_frames"]
    output = stage / "delivery"
    output.mkdir(parents=True, exist_ok=True)
    final = run_blender(
        {
            "blend": str(working),
            "geometry": inventory["geometry"],
            "surfaces_file": str(root / "inventory.json"),
            "summarize": True,
            "save_blend": str(output / "room.blend"),
            "export_glb": str(output / "room.glb"),
            "engine": "CYCLES",
            "samples": args.appearance_samples,
            "max_size": args.appearance_max_size,
            "preview_view": next(
                (view for view in views if view["frame_id"] in selected["fit_frames"])
            ),
        },
        root / "publish",
        args.blender,
        render_device=args.appearance_render_device,
    )
    readback = run_blender(
        {
            "blend": str(output / "room.blend"),
            "geometry": inventory["geometry"],
            "verify_glb": str(output / "room.glb"),
        },
        root / "readback",
        args.blender,
        render_device=args.appearance_render_device,
    )
    write(output / "readback.json", readback)
    write(output / "lighting.json", final["lighting"])
    material_sources = []
    for task in record["tasks"]:
        request_path = stage / task["directory"] / "candidate/request.json"
        if (
            task["status"] not in ("accepted", "provisional")
            or task.get("superseded_for_delivery")
            or (not request_path.is_file())
        ):
            continue
        for operation in read(request_path).get("materials", []):
            source = {key: value for key, value in operation.items() if key != "files"}
            if operation.get("source_record"):
                source["source_record"] = read(operation["source_record"])
            material_sources.append(source)
    write(
        output / "materials.json",
        {
            "surfaces": final["surfaces"],
            "tasks": record["tasks"],
            "material_sources": material_sources,
            "masked_surface_restoration": record.get("masked_surface_restoration"),
            "limitations": final.get("glb_limitations", []),
            "source": inputs["inputs"],
        },
    )
    final_metrics = read(root / "current/metrics.json")
    comparison = {
        "review_end_reason": record.get("review_end_reason"),
        "shared_view_comparison": {
            "frame_ids": comparison_frames,
            "summary": summarize_psnr(final_metrics, comparison_frames),
            "metrics": str((root / "current/metrics.json").relative_to(stage)),
        },
    }
    write(
        output / "index.json",
        {
            **comparison,
            "status": "needs_review",
            "all_tasks_processed": True,
            "selection_policy": args.appearance_search_policy,
            "delivery_selection": record.get("delivery_selection"),
            "upstream_status": inputs["upstream_status"],
            "partial_objects": inputs["partial_objects"],
            **{"appearance_todos": appearance_todos(record["tasks"])},
            "source_context": inputs.get("source_context"),
            "background_texture_ids": inputs.get("background_ids", []),
            "unresolved": record["unresolved"],
            "provisional_tasks": [
                t["directory"] for t in record["tasks"] if t["status"] == "provisional"
            ],
            "rejected_tasks": [
                t["directory"] for t in record["tasks"] if t["status"] == "rejected"
            ],
            "unreviewed_surfaces": [
                item for task in record["tasks"] for item in task.get("omitted_surfaces", [])
            ],
            "unverified_targets": selected["unverified_targets"],
            "blend": "room.blend",
            "glb": "room.glb",
            "lighting": "lighting.json",
            "materials": "materials.json",
            "geometry_unchanged": True,
            "usage": session_usage(root),
            "masked_surface_restoration": record.get("masked_surface_restoration"),
            "visual_acceptance": "needs_review",
        },
    )
    record.update(
        status="needs_review",
        output=str((output / "index.json").relative_to(stage)),
        usage=session_usage(root),
    )


class AppearanceBudgetReached(Exception):
    """End the current stage when its configured session or time budget is exhausted."""


class MultiviewAppearance:
    """Calibrate one room, schedule evidence-backed edits and deliver the selected candidate."""

    def __init__(self, args, inputs):
        self.args = args
        self.inputs = inputs
        self.root = Path(self.inputs["stage"])
        self.state_path = self.root / "run.json"
        self.state = {}
        self.record = {
            "started_at": time.time(),
            "status": "running",
            "root": ".",
            "run_id": "multiview",
            "inputs": self.inputs["inputs"],
            "parameters": {"appearance_render_device": self.args.appearance_render_device},
            "tasks": [],
            "unresolved": [],
            "partial_objects": self.inputs["partial_objects"],
            "source_context": self.inputs.get("source_context"),
            "upstream_status": self.inputs["upstream_status"],
        }
        self.state["appearance"] = self.record
        self.record.update(
            status="running",
            review_required=False,
            execution_limits=appearance_review_limits(self.args),
        )
        self.record["execution_limits"]["material_workers"] = getattr(
            self.args, "appearance_material_workers", 2
        )
        write(self.state_path, self.state)
        self.active = None

    def check_budget(self):
        """Stop before starting another model session when the run budget is spent."""
        usage = session_usage(self.root)
        condition = appearance_review_stop(self.active, usage, self.args)
        if condition:
            pause_for_appearance_review(self.record, usage, condition)
            raise AppearanceBudgetReached()

    async def compare_checked(
        self, directory, cameras, before, after, targets, target_surfaces=None
    ):
        """Compare candidates at the same cameras and preserve an inconclusive review."""
        try:
            return await compare_visual_candidates(
                directory,
                cameras,
                before,
                after,
                targets,
                self.args,
                target_surfaces,
                before_session=self.check_budget,
                target_part=self.active.get("part") if self.active and target_surfaces else None,
            )
        except (AppearanceResponseError, json.JSONDecodeError) as exc:
            reason = {
                "directory": str(directory.relative_to(self.root)),
                "reason": str(exc),
            }
            self.record["unresolved"].append(reason)
            write(directory / "comparison_error.json", reason)
            return {"selected": False, "reason": str(exc), "views": []}

    def prepare(self):
        """Bind shared views, measure the baseline and initialize the evidence for this room."""
        prepare_appearance_inventory(self.inputs, self.args, self.root, self.root, self.record)
        self.inventory, self.selected = (
            read(self.root / "inventory.json"),
            read(self.root / "views.json"),
        )
        self.surfaces = self.inventory["surfaces"]
        self.views = self.selected["views"]
        self.comparison_frames = self.selected["fit_frames"]
        self.comparison_views = [v for v in self.views if v["frame_id"] in self.comparison_frames]
        self.working = Path(self.record["working"])
        if not self.working.is_absolute():
            self.working = self.root / self.working
        self.base_report = self.root / "current/result.json"
        baseline = self.root / "baseline"
        current = run_blender(
            {
                "blend": str(self.working),
                "geometry": self.inventory["geometry"],
                "views": self.views,
                "render_dir": str(baseline),
                "samples": self.args.appearance_samples,
                "max_size": self.args.appearance_max_size,
            },
            baseline,
            self.args.blender,
            render_device=self.args.appearance_render_device,
        )
        metrics = measure_appearance(self.views, current["views"], self.surfaces, baseline)
        write(self.base_report, current)
        write(self.root / "current/metrics.json", metrics)
        observed = {
            owner
            for owner, scores in metrics["targets"].items()
            if any(str(frame) in scores for frame in self.selected["fit_frames"])
        }
        absent = {surface["owner"] for surface in self.surfaces if surface["owner"]} - observed
        self.selected["unverified_targets"] = sorted(
            set(self.selected["unverified_targets"]) | absent
        )
        write(self.root / "views.json", self.selected)

        self.record["unresolved"].extend(
            (
                {
                    "id": owner,
                    "reason": "Source depth does not confirm the required visible pixels for this target; material retained.",
                }
                for owner in sorted(absent)
            )
        )
        self.verified_targets = sorted(observed - set(self.selected["unverified_targets"]))
        write(self.state_path, self.state)
        self.update_material_recipes()
        from .prepare_appearance_inputs import compose_light_fixture_evidence

        evidence_views = self.inputs["views"]
        measurements = self.inputs.get("light_fixture_measurements")
        if measurements is not None:
            evidence_views = self.inputs.get("object_view_pool", evidence_views)
        evidence = compose_light_fixture_evidence(
            self.inputs.get("light_fixture_measurements"),
            evidence_views,
            self.selected["holdout_frames"],
            self.root / "light_fixture_evidence",
        )
        if measurements is not None:
            from .calibrate_multiview_appearance import locate_unlisted_fixtures

            regions, sources = locate_unlisted_fixtures(
                evidence_views,
                measurements["fixtures"],
                self.root / "light_fixture_evidence/unlisted",
            )
            evidence["unlisted"] = regions
            evidence["inputs"].update(sources)
        self.record["light_fixture_evidence"] = evidence
        write(self.state_path, self.state)

        self.evidence = AppearanceEditEvidence(
            self.args,
            self.inputs,
            self.inventory,
            self.selected,
            self.verified_targets,
            self.record,
        )
        self.categories = {
            str(s["owner"]): s.get("appearance_category") for s in self.surfaces if s.get("owner")
        }
        self.round_limit = self.record["execution_limits"]["max_refinement_rounds"] + 1
        self.prepared_materials = {}

    def update_material_recipes(self):
        """Keep the effective surface operations and their source files for the retained room."""
        recipes, sources, unresolved = collect_applied_material_recipes(
            self.root, self.record["tasks"]
        )
        self.record.update(
            material_recipes=recipes,
            material_recipe_sources=sources,
            material_recipe_unknown=unresolved,
        )

    def refresh_views(self):
        """Render missing global views after a local material candidate was adopted."""
        if not self.record.get("shared_render_pending"):
            return
        folder = self.working.parent / "shared_scene"
        result = read(self.working.parent / "result.json")
        completed = {row["frame_id"]: row for row in result["views"]}
        missing = [v for v in self.views if v["frame_id"] not in completed]
        if missing:
            extra = run_blender(
                {
                    "blend": str(self.working),
                    "geometry": self.inventory["geometry"],
                    "views": missing,
                    "render_dir": str(folder / "renders"),
                    "samples": self.args.appearance_samples,
                    "max_size": self.args.appearance_max_size,
                },
                folder / "renders",
                self.args.blender,
                render_device=self.args.appearance_render_device,
            )
            completed.update({row["frame_id"]: row for row in extra["views"]})
        result = {**result, "views": [completed[v["frame_id"]] for v in self.views]}
        write(folder / "result.json", result)
        metrics = measure_appearance(self.views, result["views"], self.surfaces, folder)
        write(self.base_report, result)
        write(self.root / "current/metrics.json", metrics)

        self.record.pop("shared_render_pending")

    async def calibrate(self, task, job, current, fit_views):
        """Fit the first lighting and surface response and schedule the first room review."""
        from .calibrate_multiview_appearance import (
            review_initial_fixtures,
            run_multiview_calibration,
        )

        audit = await review_initial_fixtures(
            job / "fixture_review",
            self.inputs.get("light_fixture_measurements"),
            self.record["light_fixture_evidence"],
            fit_views,
            current,
            self.args,
            self.check_budget,
        )
        if audit and audit.get("review_error"):
            self.record["unresolved"].append(
                {
                    "phase": "fixture_initialization",
                    "reason": audit["review_error"],
                    "targets": [row["id"] for row in audit["fixtures"]],
                }
            )
        outcome = run_multiview_calibration(
            self.working,
            self.root,
            job,
            self.inventory,
            self.selected,
            self.verified_targets,
            self.args,
            audit,
        )
        task.update(outcome["task"])
        if outcome.get("candidate"):
            task["round"] = 1
            verdict = await self.compare_checked(
                job / "visual_comparison",
                fit_views,
                current,
                outcome["after"],
                ["__scene__"],
            )
            gate = read(job / "gate.json")
            gate["visual_comparison"] = verdict
            guard = await verify_visual_candidate(
                job,
                verdict,
                self.comparison_views,
                current,
                outcome["after"],
                read(self.root / "current/metrics.json"),
                outcome["metrics"],
                self.compare_checked,
            )
            gate["validation_guard"] = guard
            write(job / "gate.json", gate)
            task["candidate_selected"] = guard["selected"]
            if not guard["selected"]:
                task["status"] = "rejected"
                outcome["after"] = None
        if outcome.get("after") is not None:
            self.working = Path(outcome["candidate"])
            self.record.update(
                working=str(self.working.relative_to(self.root)),
                working_sha256=digest(self.working),
            )
            task.update(
                candidate_blend=self.record["working"],
                candidate_sha256=self.record["working_sha256"],
            )
            write(self.base_report, outcome["after"])
            write(self.root / "current/metrics.json", outcome["metrics"])
            self.update_material_recipes()

        next_round = 2  # Calibration always occupies the first round.
        if (
            self.args.appearance_residual_targets != 0
            and next_round <= appearance_review_limits(self.args)["max_refinement_rounds"] + 1
        ):
            self.record["tasks"].append(
                {
                    "phase": "multiview_review",
                    "targets": self.verified_targets,
                    "round": next_round,
                    "refinement_iteration": next_round - 1,
                    "status": "pending",
                    "directory": str(
                        (multiview_round_directory(self.root, next_round) / "review").relative_to(
                            self.root
                        )
                    ),
                }
            )
        write(self.state_path, self.state)
        if task.get("candidate_blend"):
            release_trial_blends(self.root, self.root, self.record, self.comparison_frames)
        report_progress(self.root, self.record)
        self.active = None

    def schedule_review(
        self,
        task,
        decision,
        plan,
        trials,
        review_errors,
        coverage_gaps,
        frames,
        target_metrics,
        prior_trials,
        todos,
    ):
        """Schedule actionable room findings and the next review within the configured round limit."""
        number = task["round"]
        task["status"] = "kept"
        if not review_errors:
            task["scene_review"] = decision
            if coverage_gaps:
                task["review_errors"] = coverage_gaps
                self.record["unresolved"].extend(
                    ({"round": number, "task": task["directory"], **gap} for gap in coverage_gaps)
                )
        task["require_reopen_evidence"] = bool(todos)
        task["identified_trials"] = trials
        impact = {
            owner: sum(
                (rows[str(f)]["pixels"] * rows[str(f)]["mse"] for f in frames if str(f) in rows)
            )
            for owner, rows in target_metrics.items()
        }
        trials = schedule_appearance_todos(
            self.record["tasks"], self.args.appearance_residual_targets, impact
        )
        print(
            f"[Scene refinement · Appearance] Round {number}/{self.round_limit} · "
            f"{len(trials)} proposals scheduled",
            flush=True,
        )
        for index, trial in enumerate(trials):
            directory = (
                multiview_round_directory(self.root, number)
                / "edits"
                / f"{index + 1:03d}_{trial['dimension']}"
            )
            previous = next(
                (
                    r
                    for r in reversed(prior_trials)
                    if r["dimension"] == trial["dimension"]
                    and r["proposal"]["changes"][0]["target"]
                    == trial["proposal"]["changes"][0]["target"]
                    and all(
                        (
                            r["proposal"]["changes"][0].get(k)
                            == trial["proposal"]["changes"][0].get(k)
                            for k in ("part", "issue")
                        )
                    )
                    and ("materials" in r)
                ),
                None,
            )
            if previous:
                trial["feedback"] = {
                    "previous_decision": {k: previous[k] for k in ("materials", "lighting")},
                    "previous_outcome": previous["status"],
                    "fit_gain_db": previous.get("fit_gain_db"),
                    "target_checks": previous.get("target_checks", []),
                }
            self.record["tasks"].append(
                {
                    **trial,
                    "round": number,
                    "status": "pending",
                    "directory": str(directory.relative_to(self.root)),
                }
            )
        revisit = bool(trials) or (
            bool(task.get("review_errors"))
            or any((check["status"] == "insufficient_evidence" for check in plan.values()))
        )
        self.record["last_review_round"] = number
        if number > appearance_review_limits(self.args)["max_refinement_rounds"]:
            self.record["review_end_reason"] = "round_limit"
            self.record["round_limit_reached"] = True
        elif revisit and getattr(self.args, "appearance_refine_until_stable", True):
            self.record["tasks"].append(
                {
                    "phase": "multiview_review",
                    "targets": self.verified_targets,
                    "round": number + 1,
                    "refinement_iteration": number,
                    "status": "pending",
                    "directory": str(
                        (multiview_round_directory(self.root, number + 1) / "review").relative_to(
                            self.root
                        )
                    ),
                }
            )
        else:
            self.record["review_end_reason"] = (
                "matched_or_exhausted" if not revisit else "followup_disabled"
            )
        for dimension, check in plan.items():
            if check["status"] in ("insufficient_evidence", "exhausted"):
                self.record["unresolved"].append(
                    {
                        "round": number,
                        "dimension": dimension,
                        "reason": check["observation"],
                    }
                )
        self.record["usage"] = session_usage(self.root)
        write(self.state_path, self.state)
        report_progress(self.root, self.record)
        self.active = None

    async def apply_trial(
        self,
        task_index,
        task,
        job,
        decision,
        edit,
        lighting_phase,
        single_material,
        current,
    ):
        """Render the proposed change, compare it to the retained room and record adoption."""
        omitted = edit.omitted
        current_metrics = edit.current_metrics
        current_inventory = edit.current_inventory
        edit_views = edit.edit_views
        edit_frames = [v["frame_id"] for v in edit_views]
        local_views = edit_views if single_material else []
        local_before = edit.local_before
        scoped_surfaces = edit.scoped_surfaces
        editable_targets = edit.editable_targets
        task["omitted_surfaces"] = omitted
        self.record["unresolved"].extend(decision["unresolved"])
        gate = None
        task["visual_review"] = decision["visual_review"]
        if decision["visual_review"]["action"] == "trial":
            history = review_history(self.record["tasks"], self.root)
            if repeated_visual_edit(task, decision, history):
                task.update(
                    status="kept",
                    reason="These parameters repeat a previous trial or restore an earlier setting. Skip the duplicate render.",
                )
                write(self.state_path, self.state)
                self.active = None
                return
            condition = appearance_review_stop(task, session_usage(self.root), self.args)
            if condition:
                task["status"] = "pending"
                pause_for_appearance_review(self.record, session_usage(self.root), condition)
                return 2
        exposure_already_optimal = task.get("feedback", {}).get(
            "exposure_search_already_optimal"
        ) and (not decision["lighting"])
        auto_exposure = (
            lighting_phase
            and getattr(self.args, "appearance_auto_exposure", True)
            and (not exposure_already_optimal)
        )
        color_already_optimal = task.get("feedback", {}).get(
            "color_response_search_already_optimal"
        ) and (not decision["lighting"])
        auto_color = (
            lighting_phase
            and getattr(self.args, "appearance_auto_color_response", True)
            and (not color_already_optimal)
        )
        auto_exposure = auto_color = False
        texture_views = edit_views
        prepared = prepare_material_files(decision, self.surfaces, texture_views, job / "materials")
        material_operations = prepared["operations"]
        self.record["unresolved"].extend(prepared["unresolved"])
        if (
            not material_operations
            and (not decision["lighting"])
            and (not auto_exposure)
            and (not auto_color)
        ):
            task["status"] = "kept"
            if prepared["unresolved"]:
                task.update(
                    reason="Material declaration lacks a usable source and was not applied.",
                    unapplied_materials=prepared["unresolved"],
                )
            else:
                task["reason"] = decision["visual_review"]["expected_change"]
        else:
            candidate = job / "candidate/candidate.blend"
            request = {
                "blend": str(self.working),
                "geometry": self.inventory["geometry"],
                "surfaces_file": str(self.root / "inventory.json"),
                "materials": material_operations,
                "lighting": decision["lighting"],
                "save_blend": str(candidate),
                "views": local_views if single_material else self.views,
                "render_dir": str(job / "candidate"),
                "samples": self.args.appearance_samples,
                "max_size": self.args.appearance_max_size,
            }
            reason = storage_pause_reason(self.root, required_bytes=2 * self.working.stat().st_size)
            if reason:
                task["status"] = "pending"
                self.record.update(status="partial", reason=reason, usage=session_usage(self.root))
                return 2
            if not lighting_phase:
                request["lock_scene_lighting"] = True
            if auto_exposure or (
                auto_color and getattr(self.args, "appearance_auto_exposure", True)
            ):
                request["exposure_values"] = [index / 4 for index in range(-16, 17)]
            if auto_color:
                from .prepare_appearance_inputs import prepare_fit_color_inputs

                request["color_response_inputs"] = prepare_fit_color_inputs(
                    self.views,
                    self.selected["fit_frames"],
                    self.args.appearance_max_size,
                    job / "color_response_fit_inputs",
                )
            try:
                after = run_blender(
                    request,
                    job / "candidate",
                    self.args.blender,
                    render_device=self.args.appearance_render_device,
                )
            except UnsupportedCandidateEdit as exc:
                task.update(status="kept", reason=str(exc))
                self.record["unresolved"].append(
                    {
                        "round": task["round"],
                        "targets": task["targets"],
                        "reason": str(exc),
                    }
                )
                write(self.state_path, self.state)
                self.active = None
                return
            if auto_color:
                selection = after["color_response_selection"]
                task["automatic_color_response"] = {
                    **selection,
                    "exposure_searched": bool(request.get("exposure_values")),
                }
                selected_lighting = {
                    "exposure": selection["exposure"],
                    "look": selection["look"],
                }
            elif auto_exposure:
                selection = select_exposure_candidate(
                    self.views,
                    after["views"],
                    self.selected["fit_frames"],
                    job / "exposure_search",
                    after["lighting"]["exposure"],
                )
                task["automatic_exposure"] = {
                    key: value for key, value in selection.items() if key != "views"
                }
                after["views"] = selection["views"]
                selected_lighting = {"exposure": selection["exposure"]}
            if auto_color or auto_exposure:
                saved = run_blender(
                    {
                        "blend": str(candidate),
                        "geometry": self.inventory["geometry"],
                        "lighting": selected_lighting,
                        "save_blend": str(candidate),
                        "preview_view": next(
                            (
                                view
                                for view in self.views
                                if view["frame_id"] in self.selected["fit_frames"]
                            )
                        ),
                        "samples": self.args.appearance_samples,
                        "max_size": self.args.appearance_max_size,
                    },
                    job / "exposure_search/save",
                    self.args.blender,
                    render_device=self.args.appearance_render_device,
                )
                after.update(lighting=saved["lighting"], render_settings=saved["render_settings"])
            task["candidate_blend"] = str(candidate.relative_to(self.root))
            task["candidate_sha256"] = digest(candidate)
            if single_material:
                task["local_trial_frames"] = edit_frames
                metrics = measure_appearance(
                    local_views, after["views"], scoped_surfaces, job / "candidate"
                )
                gate = compare_appearance(
                    current_metrics,
                    metrics,
                    editable_targets,
                    edit_frames,
                    [],
                    require_improvement=True,
                    shared_views=True,
                )
                gate["scope"] = "object_views"
            else:
                metrics = measure_appearance(
                    self.views, after["views"], self.surfaces, job / "candidate"
                )
                gate = compare_appearance(
                    read(self.root / "current/metrics.json"),
                    metrics,
                    self.verified_targets,
                    self.selected["fit_frames"],
                    self.selected["holdout_frames"],
                    require_improvement=True,
                    shared_views=True,
                )
                original_gate = compare_appearance(
                    read(self.root / "baseline" / "metrics.json"),
                    metrics,
                    self.verified_targets,
                    self.selected["fit_frames"],
                    self.selected["holdout_frames"],
                    shared_views=True,
                )
                gate["initial_baseline"] = original_gate
                gate["accepted"] = gate["accepted"] and original_gate["accepted"]
            gate["unverified_targets"] = self.selected["unverified_targets"]
            write(job / "gate.json", gate)
            judge_views = edit_views
            verdict = await self.compare_checked(
                job / "visual_comparison",
                judge_views,
                local_before or current,
                after,
                ["__scene__"] if lighting_phase else editable_targets,
                [s for s in scoped_surfaces if s["owner"] in editable_targets]
                if not lighting_phase
                else None,
            )
            guard = await verify_visual_candidate(
                job,
                verdict,
                local_views if single_material else self.comparison_views,
                local_before if single_material else current,
                after,
                current_metrics,
                metrics,
                self.compare_checked,
            )
            advance = guard["selected"]
            gate["validation_guard"] = guard
            if (
                verdict["selected"]
                and (not advance)
                and (not task.get("retry_of"))
                and (not guard["missing_frames"])
            ):
                retry = {k: task[k] for k in ("phase", "targets", "dimension", "round", "proposal")}
                if task.get("todo_id"):
                    retry.update(todo_id=task["todo_id"], part=task["part"])
                retry.update(
                    status="pending",
                    retry_of=task["directory"],
                    directory=str((job / "reduced_step").relative_to(self.root)),
                    feedback={
                        "previous_outcome": "rejected",
                        "previous_decision": decision,
                        "instruction": "Retry once from the retained scene. Use one quarter of the previous change where meaningful, or narrow its spatial scope. Keep it if evidence is insufficient.",
                    },
                )
                reduced = reduce_trial_step(decision, current_inventory["lighting"])
                if reduced is not None:
                    retry["reduced_decision"] = reduced
                self.record["tasks"].insert(task_index + 1, retry)
            gate["visual_comparison"] = verdict
            write(job / "gate.json", gate)
            task.update(
                selection_policy=self.args.appearance_search_policy,
                candidate_selected=advance,
                quality_accepted=gate["accepted"],
            )
            if advance:
                self.working = candidate
                self.record["working"] = str(self.working.relative_to(self.root))
                self.record["working_sha256"] = digest(self.working)
                if single_material:
                    self.record["shared_render_pending"] = self.record["working"]
                else:
                    write(self.base_report, after)
                    write(self.root / "current/metrics.json", metrics)
                task["status"] = "accepted" if gate["accepted"] else "provisional"
            else:
                task["status"] = "rejected"
        if task["status"] in ("accepted", "provisional"):
            self.update_material_recipes()

        self.record["usage"] = session_usage(self.root)
        write(self.state_path, self.state)
        if task.get("candidate_blend"):
            release_trial_blends(self.root, self.root, self.record, self.comparison_frames)
        report_progress(self.root, self.record)
        self.active = None

    def prepare_review(self, task_index, task, job, current, fit_views):
        """Collect the target inventory, pending findings and calibrated evidence for a room review."""
        frames = self.selected["fit_frames"]
        target_metrics = read(self.root / "current/metrics.json")["targets"]
        available = {
            owner: [f for f in frames if str(f) in target_metrics.get(owner, {})]
            for owner in self.verified_targets
        }
        photo_faces = {}
        for surface in self.surfaces:
            owner = surface["owner"]
            if surface.get("texture_policy") == "photo_content" and available.get(owner):
                photo_faces.setdefault(owner, []).append(surface["id"])
        photo_targets = sorted(photo_faces)
        prior_trials = review_history(self.record["tasks"], self.root)
        images = compose_scene_review(fit_views, current["views"], job / "evidence")
        context = {
            "round": task["round"],
            "available_targets": available,
            "photo_targets": photo_targets,
            "fit_frames": frames,
            "target_limit": self.args.appearance_residual_targets,
            "history": prior_trials,
        }
        priority = priority_surfaces(
            self.surfaces,
            available,
            read(self.root / "current/metrics.json"),
            frames,
        )
        context["priority_surfaces"] = priority
        context["previous_review_errors"] = next(
            (
                t.get("review_errors", [])
                for t in reversed(self.record["tasks"][:task_index])
                if t["phase"] == "multiview_review"
            ),
            [],
        )
        context["initialization_issues"] = [
            r
            for r in self.record["unresolved"]
            if isinstance(r, dict) and r.get("phase") == "fixture_initialization"
        ]
        context["execution_controls"] = (
            "Propose executable changes on evidenced surfaces. base_color_scale is one scalar, not an RGB multiplier. An existing normal chain cannot receive an additive micro-bump with the parameter interface. For a blocked mechanism use a different supported trial or inspect another unresolved component. Use existing_name for measured AREA lights."
        )
        parts, required, faces = review_components(
            self.surfaces, available, self.inputs.get("background_ids", [])
        )
        for owner, identifiers in photo_faces.items():
            parts[owner] = list(dict.fromkeys([*parts.get(owner, []), *identifiers]))
        context["photo_faces"] = photo_faces
        todos = appearance_todos(self.record["tasks"])
        context.update(
            available_parts=parts,
            required_component_checks=required,
            architectural_faces=faces,
            appearance_todos=[
                {
                    k: r[k]
                    for k in (
                        "dimension",
                        "target",
                        "part",
                        "status",
                        "first_round",
                    )
                }
                | {"finding": r["trial"]["proposal"]["changes"][0]}
                for r in todos
            ],
        )
        for mesh, owner in required.items():
            if not available.get(owner):
                continue
            component = [
                s
                for s in self.surfaces
                if s["owner"] == owner and (mesh == owner or s.get("mesh") == mesh)
            ]
            folder = job / "component_evidence" / str(len(images))
            pictures = compose_evidence(
                component,
                [v for v in fit_views if v["frame_id"] in available[owner]],
                current["views"],
                [owner],
                folder,
                label=mesh,
            )
            images.extend(pictures)
            context.setdefault("component_image_labels", []).extend(
                (
                    {"image": Path(path).relative_to(job).as_posix(), "mesh": mesh}
                    for path in pictures
                )
            )
        calibration = next(
            (t for t in self.record["tasks"] if t["phase"] == "multiview_calibration"),
            None,
        )
        if calibration:
            branch = self.root / calibration["directory"]
            colors = branch / "surface_colors/selection.json"
            if colors.exists():
                report = read(colors)
                context["local_color_calibration"] = {
                    "candidate_selected": calibration.get("candidate_selected"),
                    "fit_frames": report.get("fit_frames", []),
                    "applied_if_selected": report["selected"],
                    "remaining_proposed": [
                        sid
                        for sid in report.get("proposed", [])
                        if sid not in {op["surface_id"] for op in report["selected"]}
                    ],
                }
        context["window_light_anchors"] = [
            {k: a[k] for k in ("id", "owner", "mesh", "frames")}
            for a in window_light_anchors(self.surfaces, fit_views)
        ]
        context["lighting_controls"] = (
            "Measured AREA lights support uplight_fraction at fixed total power. Test daylight only at calibrated panes supported by fit photos."
        )
        for entry in priority:
            best = next((v for v in fit_views if v["frame_id"] == entry["frames"][0]))
            images.extend(
                compose_evidence(
                    self.surfaces,
                    [best],
                    current["views"],
                    [entry["target"]],
                    job / "priority_evidence" / entry["target"],
                )
            )
        return context, images, target_metrics, todos

    async def prepare_proposal(
        self, task_index, task, job, single_material, current, fit_views, usage
    ):
        """Prepare independent proposals together and reuse an edit only against its retained base."""
        if (
            single_material
            and task["directory"] not in self.prepared_materials
            and (not task.get("material_proposal"))
            and (not (job / "decision.json").exists())
        ):
            batch = independent_material_tasks(
                self.record["tasks"][task_index:],
                getattr(self.args, "appearance_material_workers", 2),
                usage,
                self.args,
            )
            if len(batch) > 1:
                if not self.record.get("working_sha256"):
                    self.record["working_sha256"] = digest(self.working)
                pending_calls = []
                for offset, item in enumerate(batch):
                    owner_job = self.root / item["directory"]
                    if (owner_job / "decision.json").exists() or (
                        owner_job / "session.json"
                    ).exists():
                        break
                    branch = owner_job / "parallel_proposal" / self.record["working_sha256"]
                    evidence_dir = owner_job if offset == 0 else branch
                    edit = self.evidence.prepare(
                        self.working,
                        task_index + offset,
                        item,
                        evidence_dir,
                        True,
                        current,
                        fit_views,
                    )
                    self.prepared_materials[item["directory"]] = (
                        self.working,
                        edit,
                        evidence_dir,
                    )
                    if isinstance(edit, PreparedAppearanceEdit):
                        item["material_proposal"] = {
                            "directory": str(branch.relative_to(self.root)),
                            "base_sha256": self.record["working_sha256"],
                            "scope": material_proposal_scope(edit),
                        }
                        pending_calls.append((branch, edit))
                write(self.state_path, self.state)
                await request_material_proposals(pending_calls, self.args)
        prepared = self.prepared_materials.pop(task["directory"], None)
        if prepared and prepared[0] == self.working:
            edit = prepared[1]
            sources = prepared[2] / "evidence_sources.json"
            if sources.parent != job and sources.is_file():
                write(job / sources.name, read(sources))
        else:
            edit = self.evidence.prepare(
                self.working,
                task_index,
                task,
                job,
                single_material,
                current,
                fit_views,
            )
        return edit

    async def run_task(self, task_index, task):
        """Prepare and validate a scene review or a local edit before evaluating its result."""
        if task["status"] in ("accepted", "kept", "rejected", "provisional"):
            return
        usage = session_usage(self.root)
        condition = appearance_review_stop(task, usage, self.args)
        if condition:
            if condition["kind"] == "refinement_round_limit" and (
                not appearance_review_limits(self.args)["stop_on_refinement_limit"]
            ):
                task["review_deferred"] = condition
                return
            pause_for_appearance_review(self.record, usage, condition)
            return 2
        task.pop("review_deferred", None)
        reason = storage_pause_reason(self.root, required_bytes=2 * self.working.stat().st_size)
        if reason:
            self.record.update(status="partial", reason=reason, usage=usage)
            return 2
        self.active = task
        job = open_proposal_directory(self.root, task)
        print(
            appearance_task_label(
                self.record["tasks"], task_index, self.round_limit, self.categories
            ),
            flush=True,
        )
        task["status"] = "running"
        write(self.state_path, self.state)
        report_progress(self.root, self.record)
        single_material = task["phase"] == "global_materials" and len(task["targets"]) == 1
        if not single_material:
            self.refresh_views()
        current = read(self.base_report)
        fit_views = [view for view in self.views if view["frame_id"] in self.selected["fit_frames"]]
        if task["phase"] == "multiview_calibration":
            await self.calibrate(task, job, current, fit_views)
            return
        scene_review = task["phase"] == "multiview_review"
        proposal_job = None
        if scene_review:
            context, images, target_metrics, todos = self.prepare_review(
                task_index, task, job, current, fit_views
            )
            available = context["available_targets"]
            frames = context["fit_frames"]
            prior_trials = context["history"]
            photo_targets = context["photo_targets"]
            parts = context["available_parts"]
            required = context["required_component_checks"]
            priority = context["priority_surfaces"]
        else:
            edit = await self.prepare_proposal(
                task_index, task, job, single_material, current, fit_views, usage
            )
            if isinstance(edit, dict):
                task.update(status="kept", **edit)
                if "visual_review" not in edit:
                    self.record["unresolved"].append(
                        {"targets": task["targets"], "reason": edit["reason"]}
                    )
                write(self.state_path, self.state)
                self.active = None
                return
            context, images = (edit.context, edit.images)
            current_inventory = edit.current_inventory
            visible_surfaces = edit.visible_surfaces
            review_targets = edit.review_targets
            evidence_frames = edit.evidence_frames
            lighting_phase = task["phase"] in (
                "initial_lighting",
                "calibrate_lighting",
                "global_lighting",
            )
            proposal = task.get("material_proposal")
            if proposal and material_proposal_scope(edit) == proposal["scope"]:
                source = self.root / proposal["directory"]
                same_base = self.record["working_sha256"] == proposal["base_sha256"]
                if (source / "decision.json").is_file():
                    raw = read(source / "decision.json")
                    if same_base or (
                        isinstance(raw, dict)
                        and isinstance(raw.get("visual_review"), dict)
                        and (
                            raw["visual_review"].get("action") in ("trial", "insufficient_evidence")
                        )
                    ):
                        proposal_job = source
                elif same_base and (source / "proposal_error.json").exists():
                    proposal_job = source
        decision = None
        last_response, review_errors, coverage_gaps = ({}, [], [])
        for validation_attempt in range(3):
            decision_job = (
                proposal_job or job
                if validation_attempt == 0
                else job / f"schema_retry_{validation_attempt:03d}"
            )
            try:
                if (decision_job / "decision.json").exists():
                    decision = read(decision_job / "decision.json")
                elif (
                    decision_job == proposal_job
                    and (decision_job / "proposal_error.json").is_file()
                ):
                    raise AppearanceResponseError(
                        read(decision_job / "proposal_error.json")["error"]
                    )
                elif validation_attempt == 0 and task.get("reduced_decision"):
                    decision = task["reduced_decision"]
                    write(decision_job / "decision.json", decision)
                else:
                    usage = session_usage(self.root)
                    reason = storage_pause_reason(self.root)
                    condition = appearance_review_stop(task, usage, self.args)
                    if reason or condition:
                        task["status"] = "pending"
                        if reason:
                            self.record.update(status="partial", usage=usage, reason=reason)
                        else:
                            pause_for_appearance_review(self.record, usage, condition)
                        return 2
                    decision = await request_decision(
                        decision_job, context, images, self.args, task["phase"]
                    )
                if not isinstance(decision, dict):
                    raise ValueError("Provide a JSON object for the requested review")
                last_response = decision
                if scene_review:
                    plan = {
                        k: v
                        for k, v in decision.items()
                        if k not in ("priority_checks", "component_checks")
                    }
                    trials = plan_review_trials(
                        plan,
                        available,
                        frames,
                        self.args.appearance_residual_targets,
                        prior_trials,
                        photo_targets,
                        independent=True,
                        register_todos=True,
                    )
                    coverage_gaps = identify_appearance_todos(
                        trials,
                        parts,
                        required,
                        decision.get("component_checks", {}),
                        available,
                        frames,
                        todos,
                    )
                    validate_priority_checks(
                        decision.get("priority_checks"),
                        priority,
                        trials + [row["trial"] for row in todos if row["status"] == "pending"],
                    )
                else:
                    lights = current_inventory["lighting"].get("lights", [])
                    validate_visual_review(
                        decision,
                        visible_surfaces,
                        review_targets,
                        task["phase"],
                        lights,
                        evidence_frames,
                        task.get("feedback"),
                    )
                    if (
                        not self.args.appearance_auto_color_response
                        and "view_transform" in decision["lighting"]
                    ):
                        raise ValueError(
                            "The color response is fixed for this run; preserve the existing view_transform."
                        )
            except (ValueError, TypeError, KeyError, AppearanceResponseError) as exc:
                write(
                    decision_job / "validation_error.json",
                    {"error": str(exc), "attempt": validation_attempt},
                )
                if validation_attempt == 2:
                    review_errors = [
                        {
                            "reason": str(exc),
                            "directory": str(decision_job.relative_to(self.root)),
                        }
                    ]
                    if scene_review:
                        trials, issues = recover_review_trials(
                            last_response,
                            available,
                            frames,
                            prior_trials,
                            photo_targets,
                            parts,
                            required,
                            todos,
                        )
                        review_errors.extend(issues)
                        try:
                            validate_priority_checks(
                                last_response.get("priority_checks"),
                                priority,
                                trials
                                + [row["trial"] for row in todos if row["status"] == "pending"],
                            )
                        except ValueError as priority_error:
                            review_errors.append(
                                {
                                    "scope": "priority_checks",
                                    "reason": str(priority_error),
                                }
                            )
                        plan = {}
                    break
                context = {
                    **context,
                    "validation_feedback": {
                        "error": str(exc),
                        "invalid_decision": last_response,
                        "instruction": "Correct the invalid declaration using supported controls and supplied evidence.",
                    },
                }
            else:
                break
        if review_errors:
            task.update(
                review_errors=review_errors,
                reason=review_errors[0]["reason"],
                decision_validated=False,
            )
            self.record["unresolved"].extend(
                (
                    {"round": task["round"], "task": task["directory"], **issue}
                    for issue in review_errors
                )
            )
            if not scene_review:
                task["status"] = "kept"
                write(self.state_path, self.state)
                self.active = None
                return
        else:
            task["decision_file"] = str((decision_job / "decision.json").relative_to(self.root))
            task["decision_validated"] = True
        if scene_review:
            self.schedule_review(
                task,
                decision,
                plan,
                trials,
                review_errors,
                coverage_gaps,
                frames,
                target_metrics,
                prior_trials,
                todos,
            )
            return
        return await self.apply_trial(
            task_index,
            task,
            job,
            decision,
            edit,
            lighting_phase,
            single_material,
            current,
        )

    async def finish(self):
        """Select the final retained room and export its replayable edit history."""
        self.refresh_views()
        self.record["rendered_rounds"] = sorted(
            {t["round"] for t in self.record["tasks"] if t.get("candidate_blend") and "round" in t}
        )
        assert_inputs_current(self.record.get("material_recipe_sources", {}))
        assert_inputs_current(self.inputs["inputs"])
        assert_inputs_current(self.record.get("light_fixture_evidence", {}).get("inputs", {}))
        reason = storage_pause_reason(self.root)
        if reason:
            self.record.update(status="partial", reason=reason, usage=session_usage(self.root))
            return 2
        usage = session_usage(self.root)
        condition = appearance_review_stop(None, usage, self.args)
        if condition:
            pause_for_appearance_review(self.record, usage, condition)
            return 2
        deferred = next(
            (
                task
                for task in self.record["tasks"]
                if task["status"] == "pending" and task.get("review_deferred")
            ),
            None,
        )
        if deferred:
            pause_for_appearance_review(
                self.record,
                usage,
                {
                    **deferred["review_deferred"],
                    "message": "Completed the other tasks. Follow-ups at the revision limit remain available for review.",
                },
            )
            return 2
        print(
            "[Scene refinement · Appearance] Select the final room and export",
            flush=True,
        )
        if not self.record.get("delivery_selection"):
            prior = shortlist_previous_scene(
                self.root, self.root, self.record, self.comparison_frames
            )
            selection = {
                "latest": self.record["working"],
                "historical": prior,
                "selected": self.record["working"],
            }
            if prior:
                historical = Path(prior["blend"])
                if digest(historical) != prior["sha256"]:
                    raise ValueError(
                        "The delivery comparison scene does not match the selected candidate fingerprint"
                    )
                folder = Path(prior["directory"])
                previous_render = read(folder / "result.json")
                last_round = self.record.get("last_review_round") or 1
                verdict = await self.compare_checked(
                    multiview_round_directory(self.root, last_round) / "delivery_selection",
                    self.comparison_views,
                    read(self.base_report),
                    previous_render,
                    ["__scene__"],
                )
                selection["comparison"] = verdict
                if verdict["selected"]:
                    chosen = (
                        str(historical.relative_to(self.root))
                        if historical.is_relative_to(self.root)
                        else str(historical)
                    )
                    self.record.update(working=chosen, working_sha256=prior["sha256"])
                    selection["selected"] = chosen
                    write(self.base_report, previous_render)
                    write(
                        self.root / "current/metrics.json",
                        read(folder / "metrics.json"),
                    )
                    for task in self.record["tasks"][prior["index"] + 1 :]:
                        if task.get("candidate_selected"):
                            task["superseded_for_delivery"] = True
                    self.update_material_recipes()
            self.record["delivery_selection"] = selection
            write(self.root / "delivery_selection.json", selection)
            write(self.state_path, self.state)
        self.working = finalize_masked_surface_restoration(
            self.inputs,
            self.inventory,
            self.selected,
            self.record,
            self.root,
            self.args,
        )
        if self.working is None:
            return 2
        write(self.state_path, self.state)
        reason = storage_pause_reason(self.root, required_bytes=2 * self.working.stat().st_size)
        if reason:
            self.record.update(status="partial", reason=reason, usage=session_usage(self.root))
            return 2
        export_appearance_candidate(
            self.inputs,
            self.args,
            self.root,
            self.record,
            self.inventory,
            self.selected,
            self.working,
        )
        return 0

    async def run(self):
        """Run the multiview workflow and publish progress on both completion and failure."""
        self.args.review_sessions = ReviewSessions(
            "Scene refinement · Appearance", self.check_budget
        )
        try:
            reason = storage_pause_reason(self.root)
            if reason:
                self.record.update(status="partial", reason=reason, usage=session_usage(self.root))
                return 2
            self.prepare()
            for index, task in enumerate(self.record["tasks"]):
                if await self.run_task(index, task) == 2:
                    return 2
            return await self.finish()
        except AppearanceBudgetReached:
            if self.active is not None:
                self.active["status"] = "pending"
            return 2
        except BaseException as exc:
            self.record.update(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                usage=session_usage(self.root),
            )
            if self.active:
                self.active["status"] = "failed"
                job = self.root / self.active["directory"]
                job.mkdir(parents=True, exist_ok=True)
                write(job / "error.json", {"error": self.record["error"]})
            raise
        finally:
            if (
                self.record.get("shared_render_pending")
                and self.record.get("stop_condition")
                and (self.record["status"] == "partial")
            ):
                self.refresh_views()
            self.state["appearance"] = self.record
            write(self.state_path, self.state)
            report_progress(self.root, self.record)

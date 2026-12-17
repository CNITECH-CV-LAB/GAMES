"""Review visible room components and schedule evidence-backed appearance edits."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from utils.store_artifacts import read_json as read

from .check_scene_appearance import target_rectangle


def _signature(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def identify_instance_surfaces(surfaces, geometry):
    parts = {}
    assemblies = defaultdict(set)
    identities = {}
    for surface in surfaces:
        owner, name = surface.get("owner"), surface.get("mesh")
        obj = geometry.get(name, {})
        material = surface.get("material") or {}
        if not owner or not obj.get("mesh") or not obj.get("matrix"):
            continue
        pair = owner, name
        if pair not in parts:
            matrix = np.asarray(obj["matrix"])
            root = geometry.get(owner, {}).get("matrix")
            relative = np.linalg.pinv(np.asarray(root)) @ matrix if root is not None else matrix
            role = re.sub(r"(?:[. _-]*\d+)+$", "", name)
            # Match repeated parts under rigid motion within an object. Preserve scale, handedness
            # and relative component poses across objects.
            linear = matrix[:3, :3]
            form = [
                role,
                obj["mesh"],
                (np.round(linear.T @ linear, 6) + 0.0).tolist(),
                int(np.sign(np.linalg.det(linear))),
            ]
            parts[pair] = _signature(form)
            assemblies[owner].add(
                _signature([role, obj["mesh"], (relative.round(6) + 0.0).tolist()])
            )
        if (
            surface.get("texture_policy") != "preserve_maps"
            or surface.get("content_sensitive")
            or surface.get("members")
        ):
            continue
        if not material.get("name") or material.get("parts") or not surface.get("polygons"):
            continue
        slot = surface.get("slot")
        if slot is None:
            continue
        identities[surface["id"]] = (
            owner,
            _signature(
                [
                    parts[pair],
                    slot,
                    sorted(surface["polygons"]),
                    surface.get("plane") is not None,
                    material,
                    surface.get("texture_editable"),
                    surface.get("appearance_category"),
                ]
            ),
        )
    families = {
        owner: _signature(sorted(parts)) if geometry.get(owner, {}).get("matrix") else owner
        for owner, parts in assemblies.items()
    }
    return {sid: _signature([families[owner], key]) for sid, (owner, key) in identities.items()}


def shared_parameter_options(surfaces, identities, recipes):
    by_family = defaultdict(list)
    for sid, recipe in recipes.items():
        if sid in identities:
            by_family[identities[sid]].append(recipe)
    options = {}
    for surface in surfaces:
        sid = surface["id"]
        current = recipes.get(sid, {})
        applied = current.get("parameter_operations_after", [])
        candidates = {}
        for peer in by_family.get(identities.get(sid), ()):
            if current.get("texture_operation") != peer.get("texture_operation"):
                continue
            ops = peer.get("parameter_operations_after", [])
            if len(ops) <= len(applied) or ops[: len(applied)] != applied:
                continue
            op = ops[len(applied)]
            if op.get("kind") == "parameters":
                for key, value in op.items():
                    if key != "kind":
                        candidates.setdefault(key, {})[_signature(value)] = value
        values = {k: next(iter(v.values())) for k, v in candidates.items() if len(v) == 1}
        if values:
            options[sid] = values
    return options


def group_instance_surfaces(context):
    groups = {}
    rows = []
    members = {}
    shared = context.get("shared_parameter_options", {})
    identities = context.get("instance_surface_keys", {})
    for surface in context.get("surfaces", []):
        sid = surface["id"]
        key = identities.get(sid)
        if (
            key is None
            or surface.get("texture_policy") != "preserve_maps"
            or surface.get("content_sensitive")
        ):
            rows.append(surface)
            continue
        material = {k: v for k, v in surface.get("material", {}).items() if k != "name"}
        key = (surface["owner"], key, _signature(material), _signature(shared.get(sid)))
        if key not in groups:
            groups[key] = sid
            rows.append(surface)
            members[sid] = []
        members[groups[key]].append(sid)
    return rows, {sid: ids for sid, ids in members.items() if len(ids) > 1}


def expand_instance_parameters(decision, groups, shared):
    if not isinstance(decision, dict) or not isinstance(decision.get("materials"), list):
        return decision
    hidden = {sid for first, ids in groups.items() for sid in ids if sid != first}
    operations = []
    for op in decision["materials"]:
        if not isinstance(op, dict):
            operations.append(op)
            continue
        sid = op.get("surface_id")
        if sid in hidden or (sid in groups and op.get("kind") != "parameters"):
            raise ValueError("Select a listed representative surface for a shared parameter edit.")
        for member in groups.get(sid, [sid]):
            values = shared.get(member, {}) if op.get("kind") == "parameters" else {}
            operations.append(
                {**op, **{k: v for k, v in values.items() if k in op}, "surface_id": member}
            )
    return {**decision, "materials": operations}


TODO_PROMPT = """
For this run proposals are a persistent issue register. Record EVERY actionable difference you identify, even if you intend to work on another part first. By default every supported finding is scheduled. An explicit owner limit applies only after registration. Group surfaces sharing a room-lighting cause under one light trial. For each proposal include part (an exact mesh from available_parts[target], or the target ID for a whole-owner change), issue (a short stable English snake_case mechanism), and frames (specific supplied fit frame IDs). For __scene__ use part=__scene__. For independent components, register separate proposals, even under one owner. Reuse the same target, part and issue for the same finding across rounds. Cite the photographed discrepancy and a feasible change in each proposal. Do not repeat a rejected/blocked proposal unless there is a materially different way to test it. Pending issues are scheduled automatically; check the retained scene before applying one.
For a content restoration, use the eligible surface ID from photo_faces as part when identifiable. Give priority to visible discrepancies in the writing or artwork. A backing mesh may include the exposed writing face; use the listed face ID and photographic evidence.
Inspect the entire architectural inventory before selecting changes. Use required_component_checks as the coverage list. Walk every wall segment, the full ceiling and floor, columns, beams and returns, soffits, piers, skirting, openings, and junctions with adjoining surfaces. Inspect the room-facing face, underside, end caps, narrow flanges, and curved sides independently where visible. An acceptable main wall can have an incorrect gray trim or a missing warm light gradient. A change on one face does not establish that its neighbors match. Review color, material finish, existing texture detail, lighting direction and falloff against the corresponding photographs. Keep ordinary maps intact. Never infer a specific face from a whole-object bounding box alone.
Return component_checks keyed by EVERY entry in required_component_checks, even if it is outside priority_surfaces or below the execution budget. For each provide state=actionable|matched|insufficient_evidence, frames, and a specific reason. Record distinct causes separately. For several components affected by one room-wide light, set lighting_issue on each component check to the exact issue key of the shared __scene__ lighting proposal and cite an overlapping frame. Use lighting_issue=null on every other component check. One physical light change should be scheduled once. For a localized correction use the exact surface ID in architectural_faces when identifiable, otherwise use its mesh and describe the affected side. If the relevant face is hidden or indistinguishable, explain the missing evidence; for an owner without a supplied fit view use insufficient_evidence and frames=[]. Never label an unseen structure matched. Assign each local finding to the exact owner that would be edited. When a neighboring object explains a discrepancy, register the edit on that object. Assess the listed component itself separately and use insufficient_evidence if its own appearance cannot be isolated. Scheduling and A/B acceptance happen after discovery.
"""


def review_components(surfaces, available, background_ids):
    shell_roles = {
        "wall",
        "floor",
        "ceiling",
        "beam",
        "column",
        "pillar",
        "pier",
        "roof",
        "soffit",
        "skirting",
        "baseboard",
        "stair",
        "stairs",
        "staircase",
        "wall_enclosure",
        "wall_junction",
        "window_reveal",
        "window_sill",
    }
    background = set(background_ids)
    meshes, required, faces = {}, {}, {}
    for surface in surfaces:
        owner, mesh = surface["owner"], surface.get("mesh")
        if not owner or not mesh:
            continue
        role = str(surface.get("appearance_category") or "").casefold()
        shell = role in shell_roles or role.startswith(("structural_", "architectural_"))
        if shell:
            required[mesh] = owner
            if surface.get("plane"):
                plane = surface["plane"]
                faces.setdefault(mesh, {})[surface["id"]] = {
                    k: plane[k] for k in ("center", "u_axis", "v_axis", "size_m") if k in plane
                }
        elif owner in background or role in ("window", "door"):
            required[owner] = owner
        if not available.get(owner):
            continue
        bounds = surface.get("bounds")
        size = sorted((b - a for a, b in zip(*bounds)), reverse=True) if bounds else [0, 0]
        meshes.setdefault(owner, {})[mesh] = size[0] * size[1]
    parts = {
        owner: sorted(rows, key=lambda m: (-rows[m], m))[:12] for owner, rows in meshes.items()
    }
    for mesh, owner in required.items():
        if mesh not in parts.setdefault(owner, []):
            parts[owner].append(mesh)
        parts[owner].extend(faces.get(mesh, {}))
    return parts, required, faces


def identify_appearance_todos(trials, parts, required, checks, available, fit_frames, pending):
    if not isinstance(checks, dict) or set(checks) != set(required):
        raise ValueError("component_checks must cover all required component meshes exactly")
    keys = set()
    for trial in trials:
        (op,) = trial["proposal"]["changes"]
        target, part, issue = (op.get(k) for k in ("target", "part", "issue"))
        if part != target and part not in parts.get(target, []):
            raise ValueError(f"Unknown component {part} for {target}")
        if (
            not isinstance(issue, str)
            or not issue.isascii()
            or not issue.isidentifier()
            or issue != issue.lower()
        ):
            raise ValueError("Provide a stable English snake_case issue key")
        frames = op.get("frames")
        allowed = fit_frames if target == "__scene__" else available[target]
        if (
            not isinstance(frames, list)
            or not frames
            or any(type(f) is not int or f not in allowed for f in frames)
        ):
            raise ValueError(f"{part} needs its own photographic fit frames")
        key = json.dumps([trial["dimension"], target, part, issue], separators=(",", ":"))
        if key in keys:
            raise ValueError(
                f"Duplicate finding for {part} and {issue}; use one trial per distinct mechanism"
            )
        keys.add(key)
        trial.update(todo_id=key, part=part)
        trial["proposal"]["frames"] = frames
    covered = {(t["proposal"]["changes"][0]["target"], t["part"]) for t in trials}
    covered.update((t["target"], t["part"]) for t in pending if t["status"] == "pending")
    scene_lights = {
        t["proposal"]["changes"][0]["issue"]: t["proposal"]["frames"]
        for t in [*trials, *(r["trial"] for r in pending if r["status"] == "pending")]
        if t["dimension"] == "lighting" and t["proposal"]["changes"][0]["target"] == "__scene__"
    }
    coverage_gaps = []
    for mesh, owner in required.items():
        row = checks[mesh]
        if (
            not isinstance(row, dict)
            or row.get("state") not in ("matched", "actionable", "insufficient_evidence")
            or not isinstance(row.get("reason"), str)
            or not row["reason"].strip()
            or not isinstance(row.get("frames"), list)
            or (
                not row["frames"]
                and (row["state"] != "insufficient_evidence" or available.get(owner))
            )
            or any(type(f) is not int or f not in available.get(owner, []) for f in row["frames"])
        ):
            raise ValueError(f"Provide a photographic assessment for {mesh}")
        if row["state"] == "actionable":
            # Previous decisions may cite issue keys in their rationale. Require the full key and
            # matching cameras for room lighting.
            named = row.get("lighting_issue")
            if any(
                (
                    named == issue
                    if named is not None
                    else issue in re.findall(r"[A-Za-z0-9_]+", row["reason"])
                )
                and set(row["frames"]).intersection(frames)
                for issue, frames in scene_lights.items()
            ):
                continue
        if row["state"] == "actionable" and not any(
            target == owner and (mesh == owner or part == mesh or part.startswith(mesh + "::"))
            for target, part in covered
        ):
            coverage_gaps.append(
                {
                    "component": mesh,
                    "assessment": row,
                    "reason": f"{mesh} is actionable: register a separate proposal for this component",
                }
            )
    return coverage_gaps


def recover_review_trials(
    decision, available, frames, history, photo_targets, parts, required, pending
):
    decision = decision if isinstance(decision, dict) else {}
    tasks, errors, seen = [], [], set()
    for dimension in DIMENSIONS:
        check = decision.get(dimension)
        proposals = check.get("proposals") if isinstance(check, dict) else None
        items = (
            [{**check, "proposals": [op]} for op in proposals]
            if isinstance(proposals, list) and proposals
            else [check]
        )
        for item in items:
            try:
                trials = plan_dimension_trials(
                    dimension, item, available, frames, history, photo_targets, True, True
                )
                identify_appearance_todos(trials, parts, {}, {}, available, frames, pending)
                for trial in trials:
                    if trial["todo_id"] in seen:
                        raise ValueError("Duplicate proposal")
                    seen.add(trial["todo_id"])
                    tasks.append(trial)
            except ValueError as exc:
                errors.append(
                    {
                        "dimension": dimension,
                        "proposal": item.get("proposals") if isinstance(item, dict) else None,
                        "reason": str(exc),
                    }
                )
    checks = decision.get("component_checks")
    registered = [
        *pending,
        *(
            {
                "target": t["proposal"]["changes"][0]["target"],
                "part": t["part"],
                "trial": t,
                "status": "pending",
            }
            for t in tasks
        ),
    ]
    for mesh, owner in required.items():
        assessment = checks.get(mesh) if isinstance(checks, dict) else None
        try:
            errors.extend(
                identify_appearance_todos(
                    [], parts, {mesh: owner}, {mesh: assessment}, available, frames, registered
                )
            )
        except ValueError as exc:
            errors.append({"component": mesh, "assessment": assessment, "reason": str(exc)})
    return tasks, errors


def appearance_todos(tasks):
    rows = {}
    for task in tasks:
        for trial in task.get("identified_trials", []):
            key = trial["todo_id"]
            op = trial["proposal"]["changes"][0]
            row = rows.setdefault(
                key,
                dict(
                    id=key,
                    first_round=task["round"],
                    target=op["target"],
                    dimension=trial["dimension"],
                    part=trial["part"],
                    attempts=[],
                ),
            )
            # Reopen a resolved issue only when its current residual is explained. Track distinct
            # components and mechanisms independently.
            if (
                task.get("require_reopen_evidence")
                and trial["dimension"] != "lighting"
                and row["attempts"]
                and row.get("status") != "pending"
            ):
                evidence = op.get("reopen") or {}
                previous = row["trial"]["proposal"]["changes"][0]
                supported = (
                    isinstance(evidence, dict)
                    and evidence.get("basis")
                    in ("visible_residual", "new_mechanism", "changed_lighting")
                    and isinstance(evidence.get("observation"), str)
                    and evidence["observation"].strip()
                )
                if row["status"] in ("blocked", "rejected") and supported:
                    supported = (
                        evidence["basis"] == "changed_lighting"
                        or op["change"].strip().casefold() != previous["change"].strip().casefold()
                        or bool(set(op["frames"]) - set(previous["frames"]))
                    )
                if not supported:
                    row["last_seen_round"] = task["round"]
                    continue
            row.update(status="pending", trial=trial, last_seen_round=task["round"])
        key = task.get("todo_id")
        if key is None:
            continue
        row = rows[key]
        status = task["status"]
        if task.get("superseded_for_delivery"):
            status = "superseded"
        elif task.get("candidate_selected") and task.get("candidate_blend"):
            status = "applied"
        elif status == "kept":
            status = (
                "matched"
                if task.get("visual_review", {}).get("action") == "matched"
                and not task.get("unapplied_materials")
                else "blocked"
            )
        row["status"] = status
        row["attempts"].append(
            {
                "round": task["round"],
                "status": status,
                "directory": task["directory"],
                "reason": task.get("reason") or task.get("visual_review", {}).get("observation"),
            }
        )
    return list(rows.values())


def schedule_appearance_todos(tasks, limit, impact_by_owner=None):
    owners, trials = set(), []
    pending = [row for row in appearance_todos(tasks) if row["status"] == "pending"]
    impact = impact_by_owner or {}
    dimension_order = {"lighting": 0, "texture": 1, "material": 2}
    for row in sorted(
        pending,
        key=lambda r: (
            dimension_order[r["dimension"]],
            bool(r["attempts"]),
            r["first_round"],
            -impact.get(r["target"], 0.0),
        ),
    ):
        owner = row["target"]
        if owner != "__scene__":
            if limit is not None and owner not in owners and len(owners) >= limit:
                continue
            owners.add(owner)
        trials.append(row["trial"].copy())
    return trials


DIMENSIONS = ("texture", "material", "lighting")
SCENE_REVIEW_PROMPT = """Inspect the provided indoor scene. Each pair shows a real photograph on the left and the retained same-camera render on the right. Use fit views only. Inspect texture, material and lighting every round.
For texture, inspect visible photo_targets each round. Compare the actual writing, print or artwork on each front with the render, including whiteboard handwriting and poster graphics. Register a texture trial for missing, blurry, misaligned or visibly incorrect content, even when the target is small. Cite the specific visible marks and frames. A blank or already matching front needs no photo transfer. If detail is unreadable, record insufficient evidence. Preserve ordinary surface maps. Assign color, shading or reflections on floors, walls, beams, ceilings and furniture to material or lighting.
For material, distinguish base color from illumination. Inspect roughness, metallic, transmission, specular intensity and material category. For lighting, inspect actual emitters, direction, shading, indirect light and shadows across cameras.
Return the prescribed JSON object. Review findings belong under texture, material or lighting. Within each dimension return exactly status, frames, observation and proposals. Put individual findings ONLY inside proposals[]. Describe the hypothesized correction in the change string and the photographic prediction in expected. Window anchors identify possible photographic evidence; raw light definitions, transforms, rendering commands and material operations belong to the subsequent execution stage.
Keep illumination fixed when diagnosing a local material or texture difference. A room lighting proposal requires separate photographic evidence of an illumination pattern on modeled receiving surfaces, such as a shadow, falloff or spill. A color mismatch on one object alone does not establish that cause. Route every physical light change to lighting with target=__scene__. Use material or texture for passive surface properties on individual owners, including fixture housings. Inspect all supplied room structures before ranking edits. The target_limit controls scheduling. A null target_limit allows all evidenced owners. For a numeric limit without a persistent issue register, propose at most that many distinct local owners. Split independent mechanisms. For no proposal use matched, insufficient_evidence or exhausted with proposals=[] and specific evidence. Use exhausted only for a previously rendered mechanism. Review history and try other plausible causes when a proposal fails. Read-only: use the attachments, return JSON, do not invoke tools or other models."""


def object_schema(fields):
    """Require all declared fields and reject extra response properties."""
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def scene_review_schema(context):
    text = {"type": "string"}
    frame = {"type": "integer"}
    if context.get("fit_frames"):
        frame["enum"] = context["fit_frames"]
    frames = {"type": "array", "items": frame}
    proposal = {"target": text, "change": text, "expected": text}
    if "appearance_todos" in context:
        proposal.update(part=text, issue=text, frames=frames)
        if context.get("appearance_todos"):
            proposal["reopen"] = {
                "anyOf": [
                    {"type": "null"},
                    object_schema(
                        {
                            "basis": {
                                "type": "string",
                                "enum": ["visible_residual", "new_mechanism", "changed_lighting"],
                            },
                            "observation": text,
                        }
                    ),
                ]
            }
    dimension = object_schema(
        {
            "status": {
                "type": "string",
                "enum": ["trial", "matched", "insufficient_evidence", "exhausted"],
            },
            "frames": frames,
            "observation": text,
            "proposals": {"type": "array", "items": {"$ref": "#/$defs/proposal"}},
        }
    )
    definitions = {"dimension": dimension, "proposal": object_schema(proposal)}
    fields = {key: {"$ref": "#/$defs/dimension"} for key in DIMENSIONS}
    if "appearance_todos" in context:
        # Bind room lighting to the room executor when constructing the response schema.
        local_fields = {k: v for k, v in proposal.items() if k != "reopen"}
        scene_proposal = object_schema(
            {
                **local_fields,
                "target": {"type": "string", "enum": ["__scene__"]},
                "part": {"type": "string", "enum": ["__scene__"]},
            }
        )
        fields["lighting"] = object_schema(
            {**dimension["properties"], "proposals": {"type": "array", "items": scene_proposal}}
        )
    assessment = {
        "state": {"type": "string", "enum": ["actionable", "matched", "insufficient_evidence"]},
        "frames": frames,
        "reason": text,
    }
    if "priority_surfaces" in context:
        definitions["priority"] = object_schema(assessment)
        fields["priority_checks"] = object_schema(
            {row["target"]: {"$ref": "#/$defs/priority"} for row in context["priority_surfaces"]}
        )
    if "appearance_todos" in context:
        definitions["component"] = object_schema(
            {**assessment, "lighting_issue": {"type": ["string", "null"]}}
        )
        fields["component_checks"] = object_schema(
            {mesh: {"$ref": "#/$defs/component"} for mesh in context["required_component_checks"]}
        )
    return {**object_schema(fields), "$defs": definitions}


def check_review_fields(value, fields, path):
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected an object with keys {sorted(fields)}")
    missing, extra = sorted(fields - value.keys()), sorted(value.keys() - fields)
    if missing or extra:
        raise ValueError(
            f"{path}: missing keys {missing}; unexpected keys {extra}; allowed keys {sorted(fields)}"
        )


def compose_scene_review(views, rendered, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {v["frame_id"]: v["render"] for v in rendered}
    images = []
    for view in views:
        frame = view["frame_id"]
        with Image.open(view["image"]) as source, Image.open(paths[frame]) as candidate:
            photo = source.convert("RGB")
            photo.thumbnail((800, 720), Image.Resampling.LANCZOS)
            current = candidate.convert("RGB").resize(photo.size, Image.Resampling.LANCZOS)
        if view.get("mask"):
            with Image.open(view["mask"]) as mask:
                hidden = (
                    mask.convert("L")
                    .resize(photo.size, Image.Resampling.BOX)
                    .point(lambda x: 255 if x < 255 else 0)
                )
            for item in (photo, current):
                item.paste((96, 96, 96), mask=hidden)
        w, h = photo.size
        sheet = Image.new("RGB", (2 * w, h + 24), "white")
        ImageDraw.Draw(sheet).text((5, 5), f"frame {frame} | ORIGINAL / CURRENT", fill="black")
        sheet.paste(photo, (0, 24))
        sheet.paste(current, (w, 24))
        path = directory / f"frame_{frame}.jpg"
        sheet.save(path, quality=92)
        images.append(str(path))
    return images


def window_light_anchors(surfaces, fit_views):
    panes = {}
    for surface in surfaces:
        if surface.get("appearance_category") != "window" or not surface.get("plane"):
            continue
        material = surface.get("material", {})
        if material.get("Transmission Weight", 0) < 0.5 and not any(
            word in material.get("name", "").lower() for word in ("glass", "glaz")
        ):
            continue
        plane = surface["plane"]
        normal = np.cross(plane["u_axis"], plane["v_axis"]).astype(float)
        if abs(normal[2]) > 0.05:
            continue
        area = math.prod(plane["size_m"])
        mesh = surface["mesh"]
        if mesh not in panes or area > panes[mesh][0]:
            panes[mesh] = (area, surface, normal)
    anchors = []
    for mesh, (_, surface, normal) in sorted(panes.items()):
        plane = surface["plane"]
        center = np.array(plane["center"])
        views = [v for v in fit_views if target_rectangle([surface], v)]
        if not views:
            continue
        sides = [
            np.dot(np.asarray(v["camera_to_world_cv_source_z_up"])[:3, 3] - center, normal)
            for v in views
        ]
        if min(sides) <= 0 <= max(sides):
            continue
        normal *= np.sign(sides[0])
        width, height = plane["size_m"]
        if abs(plane["u_axis"][2]) > abs(plane["v_axis"][2]):
            width, height = height, width
        anchors.append(
            {
                "owner": surface["owner"],
                "mesh": mesh,
                "frames": [v["frame_id"] for v in views],
                "id": "window_" + hashlib.sha256(mesh.encode()).hexdigest()[:16],
                "type": "AREA",
                "position": (center + normal * 0.025).tolist(),
                "rotation": [math.pi / 2, 0, math.atan2(-normal[0], normal[1])],
                "size": width,
                "size_y": height,
            }
        )
    return anchors


def plan_review_trials(
    decision,
    targets,
    frames,
    target_limit,
    history,
    photo_targets=None,
    *,
    independent=False,
    register_todos=False,
):
    if not isinstance(decision, dict) or set(decision) != set(DIMENSIONS):
        raise ValueError("Review texture, material and lighting in every round")
    tasks = []
    for dimension in DIMENSIONS:
        tasks.extend(
            plan_dimension_trials(
                dimension,
                decision[dimension],
                targets,
                frames,
                history,
                photo_targets,
                independent,
                register_todos,
            )
        )
    owners = {task["targets"][0] for task in tasks if task["phase"] != "global_lighting"}
    if not register_todos and target_limit is not None and len(owners) > target_limit:
        raise ValueError(
            f"At most {target_limit} distinct local material or texture targets are allowed per round"
        )
    return sorted(tasks, key=lambda t: t["phase"] != "global_lighting")


def plan_dimension_trials(
    dimension, check, targets, frames, history, photo_targets, independent, register_todos
):
    tasks = []
    check_review_fields(check, {"status", "frames", "observation", "proposals"}, dimension)
    seen = check["frames"]
    if (
        not isinstance(seen, list)
        or not seen
        or any(type(i) is not int or i not in frames for i in seen)
    ):
        raise ValueError(f"{dimension} must cite supplied fit frames")
    if not isinstance(check["observation"], str) or not check["observation"].strip():
        raise ValueError(f"{dimension} needs a photographic observation")
    proposals = check["proposals"]
    if not isinstance(proposals, list) or check["status"] not in (
        "trial",
        "matched",
        "insufficient_evidence",
        "exhausted",
    ):
        raise ValueError(f"{dimension} has an invalid status or proposals")
    if bool(proposals) != (check["status"] == "trial"):
        raise ValueError(f"{dimension} status must agree with its proposals")
    if check["status"] == "exhausted" and not any(
        r["dimension"] == dimension and r["rendered"] for r in history
    ):
        raise ValueError(f"{dimension} has no previously rendered trial")
    by_target = {}
    for index, op in enumerate(proposals):
        fields = {"target", "change", "expected"} | (
            {"part", "issue", "frames"} if register_todos else set()
        )
        path = f"{dimension}.proposals[{index}]"
        if register_todos and isinstance(op, dict) and "reopen" in op:
            check_review_fields(op, fields | {"reopen"}, path)
        else:
            check_review_fields(op, fields, path)
        for key in sorted(fields - {"frames"}):
            if not isinstance(op[key], str) or not op[key].strip():
                raise ValueError(f"{path}.{key}: expected a nonempty string")
        target = op["target"]
        if register_todos and (target == "__scene__") != (dimension == "lighting"):
            raise ValueError(
                f"{path}: reserve __scene__ for independent lighting trials; use material or texture for local edits"
            )
        if dimension == "texture" and photo_targets is not None and target not in photo_targets:
            raise ValueError(
                f"{target} has no eligible printed front; assign ordinary surface changes to material"
            )
        if target != "__scene__" or dimension != "lighting":
            if target not in targets:
                raise ValueError(f"No verifiable paired views for {target}")
            if isinstance(targets, dict) and not set(targets[target]).intersection(seen):
                raise ValueError(f"No paired observation of {target} in the cited evidence frames")
        by_target.setdefault(target, []).append(op)
    for changes in [[op] for op in proposals] if independent else by_target.values():
        target = changes[0]["target"]
        tasks.append(
            {
                "phase": "global_lighting" if target == "__scene__" else "global_materials",
                "targets": list(targets) if target == "__scene__" else [target],
                "dimension": dimension,
                "proposal": {
                    "frames": seen,
                    "observation": check["observation"],
                    "changes": changes,
                },
            }
        )
    return tasks


def review_history(tasks, stage):
    history = []
    for task in tasks:
        if "dimension" not in task or task["status"] not in (
            "kept",
            "accepted",
            "provisional",
            "rejected",
        ):
            continue
        record = {
            "round": task["round"],
            "dimension": task["dimension"],
            "proposal": task["proposal"],
            "status": task["status"],
            "rendered": bool(task.get("candidate_blend")),
            "reason": task.get("reason"),
        }
        if task.get("decision_file"):
            decision = read(stage / task["decision_file"])
            record.update(materials=decision["materials"], lighting=decision["lighting"])
        gate = stage / task["directory"] / "gate.json"
        if gate.exists():
            scores = read(gate)
            if "visual_comparison" in scores:
                record["visual_comparison"] = scores["visual_comparison"]
            record["fit_gain_db"] = scores.get("psnr", {}).get("fit", {}).get("gain_db")
            record["target_checks"] = [
                r
                for r in scores.get("checks", [])
                if r["partition"] == "fit" and r["target"] in task["targets"]
            ][:24]
        history.append(record)
    return history


def relevant_trial_history(history, task):
    target = task["proposal"]["changes"][0]["target"]
    rows = []
    for old in history:
        if old["round"] != task["round"] or not old["rendered"]:
            continue
        changes = old["proposal"]["changes"]
        same = any(op["target"] == target for op in changes)
        applied_light = old["dimension"] == "lighting" and old["status"] in (
            "accepted",
            "provisional",
        )
        if same or applied_light:
            vote = old.get("visual_comparison") or {}
            rows.append(
                {
                    "changes": changes,
                    "materials": old.get("materials"),
                    "lighting": old.get("lighting"),
                    "status": old["status"],
                    "visual_comparison": {
                        k: vote[k] for k in ("wins", "losses", "selected") if k in vote
                    },
                }
            )
    return rows

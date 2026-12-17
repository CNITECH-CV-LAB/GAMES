"""Validate typed visual decisions and materialize individual appearance proposals."""

from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path

from agent.run_codex_session import ReviewSessionSpec
from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_json as write

from .check_scene_appearance import (
    MISSING_BACKGROUND_RULE,
    compose_evidence,
    measure_appearance,
    object_evidence_views,
    summarize_psnr,
)
from .prepare_appearance_inputs import (
    SurfaceObservationError,
    check_texture_edit,
    extract_surface_texture,
    materialize,
    run_blender,
    search_assets,
)
from .review_scene_appearance import (
    expand_instance_parameters,
    group_instance_surfaces,
    identify_instance_surfaces,
    object_schema,
    relevant_trial_history,
    review_history,
    shared_parameter_options,
    window_light_anchors,
)


@dataclasses.dataclass
class PreparedAppearanceEdit:
    context: dict
    images: list
    scoped_surfaces: list
    visible_surfaces: list
    omitted: list
    editable_targets: list
    review_targets: list
    evidence_frames: set
    edit_views: list
    local_before: dict
    current_metrics: dict
    current_inventory: dict


def select_material_channel_views(views, metrics, targets, fit_frames, limit=2):
    ranked = []
    for view in views:
        frame = view["frame_id"]
        if frame not in fit_frames:
            continue
        rows = [metrics["targets"].get(target, {}).get(str(frame)) for target in targets]
        rows = [row for row in rows if row and row.get("pixels", 0) >= 16]
        if rows:
            mass = sum(row["mse"] * row["pixels"] for row in rows)
            ranked.append((mass, frame, view))
    return [view for _, _, view in sorted(ranked, key=lambda row: (-row[0], row[1]))[:limit]]


def material_matches_after_lighting(previous, task, local, local_frames, shared, discovery_frames):
    if len(set(local_frames)) < 2 or not discovery_frames:
        return False
    if not any(
        t["phase"] == "global_lighting"
        and t.get("round") == task["round"]
        and t.get("candidate_selected")
        for t in previous
    ):
        return False
    owner = task["targets"][0]
    for metrics, frames in ((local, local_frames), (shared, discovery_frames)):
        for frame in frames:
            row = metrics["targets"].get(owner, {}).get(str(frame), {})
            if row.get("pixels", 0) < 128 or row.get("close_pixel_fraction", 0.0) < 0.995:
                return False
    return True


def compact_surface(surface):
    return {
        key: surface[key]
        for key in (
            "id",
            "owner",
            "mesh",
            "plane",
            "material",
            "content_sensitive",
            "texture_preference",
            "texture_policy",
            "texture_editable",
            "part_count",
        )
        if key in surface
    }


def select_context_surfaces(surfaces, targets, lighting=False):
    def area(surface):
        if surface["plane"]:
            return surface["plane"]["size_m"][0] * surface["plane"]["size_m"][1]
        low, high = surface["bounds"]
        sizes = sorted((b - a for a, b in zip(low, high)), reverse=True)
        return sizes[0] * sizes[1]

    selected, omitted = [], []
    for target in targets:
        owned = sorted(
            (s for s in surfaces if s["owner"] == target),
            key=lambda s: (-area(s), s["id"]),
        )
        selected.extend(owned)
    if lighting:
        selected = sorted(selected, key=lambda s: -area(s))[:24]
    return selected, omitted


class AppearanceEditEvidence:
    """Own the fixed cameras, target inventory and render caches for a sequence of proposals."""

    def __init__(self, args, inputs, inventory, selected, verified_targets, record):
        self.args = args
        self.inputs = inputs
        self.inventory = inventory
        self.surfaces = inventory["surfaces"]
        self.selected = selected
        self.verified_targets = verified_targets
        self.record = record

        self.stage = Path(inputs["stage"])
        self.root = self.stage / record["root"]
        self.instance_keys = identify_instance_surfaces(
            self.surfaces, inventory.get("geometry", {})
        )
        self.evidence_checkpoint = None
        self.cached_views = {}
        self.cached_inspections = {}
        self.object_selections = {}
        self.object_pool = {
            v["frame_id"]: v for v in inputs.get("object_view_pool", inputs["views"])
        }
        workspace = Path(inputs["reference_root"])
        by_paths = {(Path(v["image"]), Path(v["depth"])): v for v in self.object_pool.values()}
        for node in inputs["nodes"]:
            refs = (node.get("references") or {}).get("views", [])
            if refs:
                rows = []
                for ref in refs[:4]:
                    view = by_paths.get((workspace / ref["rgb"], workspace / ref["depth"]))
                    if view:
                        rows.append(
                            {
                                "frame_id": view["frame_id"],
                                "image": ref["rgb"],
                                "depth": ref["depth"],
                            }
                        )
                self.object_selections[node["id"]] = {
                    "views": rows,
                    "reference_count": len(refs[:4]),
                }

    def prepare(self, working, task_index, task, job, single_material, current, fit_views):
        """Prepare evidence at this room revision, reusing renders across independent proposals."""
        checkpoint = self.record.get("working_sha256") or str(working)
        if checkpoint != self.evidence_checkpoint:
            self.cached_views.clear()
            self.cached_inspections.clear()
            self.evidence_checkpoint = checkpoint
        job.mkdir(parents=True, exist_ok=True)
        local_before = {}
        lighting_phase = task["phase"] in (
            "initial_lighting",
            "calibrate_lighting",
            "global_lighting",
        )
        task["unverified_targets"] = [
            target for target in task["targets"] if target not in self.verified_targets
        ]
        editable_targets = [target for target in task["targets"] if target in self.verified_targets]
        evidence_frames = set()
        part = task.get("part")
        scoped_surfaces = self.surfaces
        if part and part not in task["targets"] and (part != "__scene__"):
            scoped_surfaces = [
                s
                for s in self.surfaces
                if (s["id"] == part or s.get("mesh") == part) and s["owner"] in editable_targets
            ]
        if task.get("dimension") == "texture":
            scoped_surfaces = [
                s
                for s in scoped_surfaces
                if s["owner"] in editable_targets and s.get("texture_policy") == "photo_content"
            ]
            if not scoped_surfaces:
                return {"reason": "No projectable content face in the proposed part."}
        if lighting_phase:
            images = []
            from PIL import Image, ImageDraw

            for view in fit_views:
                rendered = next(
                    (
                        row["render"]
                        for row in current["views"]
                        if row["frame_id"] == view["frame_id"]
                    )
                )
                sheet = Image.new("RGB", (960, 360), "white")
                for column, path in enumerate((view["image"], rendered)):
                    with Image.open(path) as image:
                        image = image.convert("RGB")
                        image.thumbnail((480, 330))
                        sheet.paste(image, (column * 480, 25))
                ImageDraw.Draw(sheet).text(
                    (5, 5),
                    f"frame {view['frame_id']} | ORIGINAL / CURRENT",
                    fill="black",
                )
                path = job / f"lighting_{view['frame_id']}.jpg"
                sheet.save(path, quality=90)
                images.append(str(path))
                evidence_frames.add(view["frame_id"])
            images.extend(self.record.get("light_fixture_evidence", {}).get("images", []))
        else:
            trial_views = fit_views
            evidence_metrics = read(self.root / "current/metrics.json")
            evidence_render = current
            if single_material and editable_targets:
                owner = editable_targets[0]
                scoped_surfaces = [s for s in scoped_surfaces if s["owner"] == owner]
                local_views = object_evidence_views(
                    owner, self.object_selections, self.object_pool, []
                )
                ranked_frames = [v["frame_id"] for v in local_views]
                has_reference = bool(
                    self.object_selections.get(owner, {}).get("views")
                    or self.object_selections.get(owner, {}).get("reference_count")
                )
                if not has_reference:
                    observed = evidence_metrics["targets"].get(owner, {})
                    cited = task.get("proposal", {}).get("frames", [])
                    visible = [v for v in fit_views if str(v["frame_id"]) in observed]
                    local_views = sorted(
                        visible,
                        key=lambda v: (
                            v["frame_id"] not in cited,
                            -observed[str(v["frame_id"])]["pixels"],
                        ),
                    )[:4]
                trial_views = local_views
                retained = (
                    read(working.parent / "result.json")
                    if self.record.get("shared_render_pending")
                    else current
                )
                self.cached_views.update({row["frame_id"]: row for row in retained["views"]})
                rendered = self.cached_views
                missing = [v for v in trial_views if v["frame_id"] not in rendered]
                if missing:
                    extra = run_blender(
                        {
                            "blend": str(working),
                            "geometry": self.inventory["geometry"],
                            "views": missing,
                            "render_dir": str(job / "object_views"),
                            "samples": self.args.appearance_samples,
                            "max_size": self.args.appearance_max_size,
                        },
                        job / "object_views",
                        self.args.blender,
                        render_device=self.args.appearance_render_device,
                    )
                    rendered.update({row["frame_id"]: row for row in extra["views"]})
                local_before = {"views": [rendered[v["frame_id"]] for v in trial_views]}
                evidence_render = local_before
                evidence_metrics = measure_appearance(
                    trial_views,
                    local_before["views"],
                    scoped_surfaces,
                    job / "object_views",
                )
            images = compose_evidence(
                scoped_surfaces,
                trial_views,
                evidence_render["views"],
                editable_targets,
                job / "evidence",
                metrics=evidence_metrics,
                evidence_frames=evidence_frames,
                reference_order=single_material,
            )
            if single_material and editable_targets:
                local_views = [v for v in trial_views if v["frame_id"] in evidence_frames]
                write(
                    job / "evidence_sources.json",
                    {
                        "fit_frames": self.selected["fit_frames"],
                        "ranked_object_views": ranked_frames,
                        "target": owner,
                        "source": "reference_grid" if has_reference else "visible_scene_views",
                        "presented_frames": [v["frame_id"] for v in local_views],
                    },
                )
        if not images or not editable_targets:
            return {"reason": "Insufficient visible fit evidence; material retained for review."}
        if single_material and task.get("dimension") == "material" and (not task.get("retry_of")):
            shared_metrics = read(self.root / "current/metrics.json")
            discovery_frames = task["proposal"].get("frames", [])
            shared_current = not self.record.get("shared_render_pending")
            if shared_current and material_matches_after_lighting(
                self.record["tasks"][:task_index],
                task,
                evidence_metrics,
                [v["frame_id"] for v in local_views],
                shared_metrics,
                discovery_frames,
            ):
                return dict(
                    reason="Photographic color and edges match after relighting.",
                    visual_review={
                        "action": "matched",
                        "frames": sorted(evidence_frames),
                        "observation": "The paired local and discovery views agree after the lighting update.",
                        "expected_change": "Retain the current material.",
                    },
                )
        edit_views = local_views if single_material else fit_views
        edit_frames = [v["frame_id"] for v in edit_views]
        diagnostic_views = (
            select_material_channel_views(
                edit_views, evidence_metrics, editable_targets, edit_frames
            )
            if not lighting_phase
            else []
        )
        diagnostic_frames = tuple(view["frame_id"] for view in diagnostic_views)
        if diagnostic_frames not in self.cached_inspections:
            self.cached_inspections[diagnostic_frames] = run_blender(
                {
                    "blend": str(working),
                    "geometry": self.inventory["geometry"],
                    "surfaces_file": str(self.root / "inventory.json"),
                    "summarize": True,
                    "material_channel_views": diagnostic_views,
                    "material_channel_render_dir": str(job / "material_channels"),
                    "max_size": self.args.appearance_max_size,
                },
                job / "inspect",
                self.args.blender,
                render_device=self.args.appearance_render_device,
            )
        current_inventory = self.cached_inspections[diagnostic_frames]
        material_channels = current_inventory.get("material_channels")
        if material_channels:
            images.extend((row["render"] for row in material_channels["views"]))
        current_by_id = {surface["id"]: surface for surface in current_inventory["surfaces"]}
        surface_ids = set(task.get("surface_ids", []))
        pool = [
            surface
            for surface in scoped_surfaces
            if not surface_ids or surface["id"] in surface_ids
        ]
        visible_surfaces, omitted = select_context_surfaces(pool, editable_targets, lighting_phase)
        visible_surfaces = [dict(s) for s in visible_surfaces]
        for surface in visible_surfaces:
            if surface["id"] in current_by_id:
                surface["material"] = current_by_id[surface["id"]]["material"]
            if surface["id"] in self.record.get("material_recipes", {}):
                surface["material"] = {
                    **surface["material"],
                    "applied_recipe": self.record["material_recipes"][surface["id"]],
                }
        context_surfaces = [compact_surface(s) for s in visible_surfaces]
        review_targets = ["__scene__"] if lighting_phase else editable_targets
        current_metrics = (
            evidence_metrics if single_material else read(self.root / "current/metrics.json")
        )
        context = {
            "targets": review_targets,
            "surfaces": context_surfaces,
            "lighting": current_inventory["lighting"],
            "appearance_policy": {
                "texture_scope": "all",
                "geometry_and_poses": "fixed",
                "content_surfaces": "photo_first",
                "content_texture_sources": "fit_rgbd_only",
            },
            "material_channel_diagnostics": material_channels,
            "light_fixture_measurements": self.inputs.get("light_fixture_measurements")
            if lighting_phase
            else None,
            "light_fixture_state_evidence": {
                key: self.record["light_fixture_evidence"][key]
                for key in ("fixtures", "unobserved")
            }
            if lighting_phase and self.record.get("light_fixture_evidence")
            else None,
            "fit_frames": edit_frames,
            "holdout_frames": self.selected["holdout_frames"],
            "originals": [
                {key: view[key] for key in ("frame_id", "image", "depth")} for view in edit_views
            ],
            "unresolved": self.record["unresolved"],
            "omitted_surfaces": omitted,
            "refinement_feedback": task.get("feedback"),
            "objective": {
                "name": "visual_similarity",
                "direction": "Match the real photographs across views",
                "fit_scene": summarize_psnr(current_metrics, edit_frames),
                "fit_targets": {
                    target: {
                        str(frame): value
                        for frame in edit_frames
                        if (value := current_metrics["targets"].get(target, {}).get(str(frame)))
                    }
                    for target in editable_targets
                    if not lighting_phase
                },
            },
        }
        context["current_round_trials"] = relevant_trial_history(
            review_history(self.record["tasks"], self.stage), task
        )
        if lighting_phase:
            context["window_light_anchors"] = window_light_anchors(self.surfaces, fit_views)
        if single_material:
            context["view_instruction"] = (
                "Use the supplied object views for this edit. Frames in the scene proposal document discovery only. Cite frames from evidence_frames."
            )
        context["ranked_object_frames"] = ranked_frames if single_material else []
        if single_material and task.get("dimension") == "material":
            context["instance_surface_keys"] = {
                s["id"]: self.instance_keys[s["id"]]
                for s in visible_surfaces
                if s["id"] in self.instance_keys
            }
            context["shared_parameter_options"] = shared_parameter_options(
                visible_surfaces,
                self.instance_keys,
                self.record.get("material_recipes", {}),
            )
        context.update(
            visual_review_required=True,
            evidence_frames=sorted(evidence_frames),
            dimension=task["dimension"],
            scene_proposal=task["proposal"],
        )
        return PreparedAppearanceEdit(
            context,
            images,
            scoped_surfaces,
            visible_surfaces,
            omitted,
            editable_targets,
            review_targets,
            evidence_frames,
            edit_views,
            local_before,
            current_metrics,
            current_inventory,
        )


def array(items, *, size=None):
    schema = {"type": "array", "items": items}
    if size is not None:
        schema.update(minItems=size, maxItems=size)
    return schema


def choice(values):
    values = list(dict.fromkeys(values))
    return {"type": "string", "enum": values} if values else {"type": "string"}


def frames(values):
    item = {"type": "integer"}
    if values:
        item["enum"] = sorted(set(values))
    return item


def optional(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def number(low, high):
    return {"type": "number", "minimum": low, "maximum": high}


TEXT = {"type": "string"}
RGB = array(number(0, 1), size=3)
XYZ = array({"type": "number"}, size=3)
LIGHTING_PHASES = ("initial_lighting", "calibrate_lighting", "global_lighting")


def edit_response_schema(phase, context):
    ids = context.get("targets", [])
    frame = frames(context.get("evidence_frames") or context.get("fit_frames"))
    lighting_phase = phase in LIGHTING_PHASES
    fields = {
        "reviewed_targets": array(object_schema({"id": choice(ids), "reason": TEXT}), size=len(ids))
    }
    if lighting_phase:
        lamp = {
            "id": TEXT,
            "type": choice(["AREA", "POINT", "SPOT", "SUN"]),
            "evidence": TEXT,
        }
        controls = {
            "existing_name": TEXT,
            "position": XYZ,
            "rotation": XYZ,
            "energy": number(0, 10000),
            "color": RGB,
            "size": number(0.001, 100),
            "size_y": number(0.001, 100),
            "angle": number(0.001, 3.141592653589793),
            "spot_size": number(0.001, 3.141592653589793),
            "spot_blend": number(0, 1),
            "uplight_fraction": number(0, 1),
        }
        lamp.update({k: optional(v) for k, v in controls.items()})
        fields["materials"] = array(TEXT, size=0)
        rooms = {
            "world_strength": number(0, 10),
            "world_color": RGB,
            "exposure": number(-4, 4),
            "view_transform": choice(["AgX", "Standard"]),
            "lights": array(object_schema(lamp)),
        }
        fields["lighting"] = object_schema({k: optional(v) for k, v in rooms.items()})
    else:
        surfaces = context.get("surfaces", [])
        surface_ids = [s["id"] for s in surfaces]
        # Validate surface IDs against the inventory instead of embedding very large enums.
        surface = (
            choice(surface_ids)
            if len(surface_ids) <= 200 and sum(map(len, surface_ids)) <= 7000
            else TEXT
        )
        kinds = (
            ["parameters", "photo"]
            if context.get("visual_review_required")
            and any(s.get("texture_policy") for s in surfaces)
            else ["parameters", "photo", "pbr", "procedural"]
        )
        if (
            context.get("visual_review_required")
            and surfaces
            and all(s.get("texture_policy") == "preserve_maps" for s in surfaces)
        ):
            kinds = ["parameters"]
        op = {"surface_id": surface, "kind": choice(kinds), "reason": TEXT}
        controls = {
            k: number(0, 1) for k in ("roughness", "metallic", "transmission", "specular_ior_level")
        }
        controls.update(
            {
                k: number(0.25, 4)
                for k in (
                    "base_color_scale",
                    "roughness_scale",
                    "metallic_scale",
                    "transmission_scale",
                    "specular_ior_level_scale",
                )
            }
        )
        controls.update(color=RGB, ior=number(1, 3))
        if not context.get("visual_review_required"):
            controls.update(emission_color=RGB, emission_strength=number(0, 1000))
        if "photo" in kinds:
            controls.update(
                photo_frames=array(frame),
                photo_contrast=number(0.5, 2),
                photo_gain=array(number(0.5, 2), size=3),
            )
        if "procedural" in kinds:
            controls.update(
                category=choice(
                    [
                        "carpet",
                        "fabric",
                        "plaster",
                        "tile",
                        "brick",
                        "wood_planks",
                        "linoleum",
                    ]
                ),
                query=TEXT,
                tile_size_m=array(number(0.001, 100), size=2),
                pattern_strength=number(0, 1),
                normal_strength=number(0, 2),
                roughness_map_weight=number(0, 1),
            )
        op.update({k: optional(v) for k, v in controls.items()})
        fields["materials"] = array(object_schema(op))
        fields["lighting"] = object_schema({})
    if context.get("visual_review_required"):
        fields["visual_review"] = object_schema(
            {
                "action": choice(["trial", "matched", "insufficient_evidence"]),
                "frames": array(frame),
                "observation": TEXT,
                "expected_change": TEXT,
            }
        )
    fields["unresolved"] = array(TEXT)
    return object_schema(fields)


def fixture_response_schema(context):
    fixtures = context.get("fixtures", [])
    ids = [r["id"] for r in fixtures]
    allowed = set(context.get("fit_frames", []))
    for fixture in fixtures:
        allowed.update(fixture.get("allowed_frames", []))
    source = object_schema(
        {
            "position": XYZ,
            "energy": number(0.001, 100000),
            "color": RGB,
            "size": {"type": "number"},
            "size_y": {"type": "number"},
            "distribution": choice(["vertical", "directed", "omni"]),
            "direction": optional(XYZ),
            "uplight_fraction": optional(number(0, 1)),
        }
    )
    row = object_schema(
        {
            "id": choice(ids),
            "state": choice(["on", "off", "uncertain"]),
            "frames": array(frames(allowed)),
            "reason": TEXT,
            "source": optional(source),
            "shared_source_with": optional(choice(ids)),
        }
    )
    return object_schema({"fixtures": array(row, size=len(ids))})


def comparison_response_schema(context):
    ids = context.get("frames", [])
    fields = {"frame": frames(ids), "reason": TEXT}
    fields.update(winner=choice(["A", "B", "tie"]), severe_loss=choice(["A", "B", "none"]))
    return object_schema({"views": array(object_schema(fields), size=len(ids))})


def unpack_edit_controls(value, schema):
    if "anyOf" in schema:
        schema = schema["anyOf"][0]
    if isinstance(value, dict) and "properties" in schema:
        fields = schema["properties"]
        return {
            k: unpack_edit_controls(v, fields.get(k, {}))
            for k, v in value.items()
            if v is not None or "anyOf" not in fields.get(k, {})
        }
    if isinstance(value, list) and "items" in schema:
        return [unpack_edit_controls(v, schema["items"]) for v in value]
    return value


class AppearanceResponseError(RuntimeError):
    pass


PROMPT = """Stage 9 indoor scene appearance refinement. Task: {phase}. Read the attached original/render pairs and compact inventory. Inspect an original only if finer evidence is essential. Return one strict JSON object, with English observations and reasons. Do not run code, write files, generate images, delegate, or inspect the full scene source or earlier sessions.
Attachments in order: {images}
Geometry, identities, hierarchy, articulation, poses and cameras are fixed. The entire room contributes to occlusion and reflection. slotN covers all faces of a material slot; planeN covers a subset. Never edit overlapping faces in one decision.
Use the original photographs for colors, patterns, and writing. Preserve accurate materials. Follow each surface's texture_editable flag and texture_policy. A protected surface retains its base color, images and UVs. Preserve linked inputs with roughness_scale, metallic_scale, transmission_scale or specular_ior_level_scale (0.25..4). A preserve_maps surface accepts only parameters; preserve connected textures. For editable surfaces without these restrictions, fixed physical values can replace erroneous connections supported by channel evidence. Set unused optional controls to null.
Specular IOR Level controls the specular layer independently of the material IOR. Use specular_ior_level (0..1) for a fixed input or specular_ior_level_scale (0.25..4) to multiply the existing input, including a texture-driven one. Use one form at a time. A relative reduction to 70% is a scale of 0.7. Use the current inventory and compare actual highlights across views; do not assume their cause.
texture_scope=background protects foreground assets; all permits editing reconstructed and completed objects within each surface's policy. For texture_preference=photo_first, prioritize texture content on legible posters, signs, printed surfaces and whiteboards. Compare clarity, sampling density, scale, UV orientation, contrast, and color. Reproject only the visible front with paired RGB-D, and provide photo_frames and a reason identifying the visible content. Never invent writing, replace it with generic material, or project it onto the back, frame, or tray. Retain a correct appearance. If reliable fit photos, depth, or a projectable front are missing, keep and document the unresolved evidence.
material_channel_diagnostics shows actual Base Color, Roughness and Metallic node inputs using calibrated fit cameras. Color uses Standard at 0 EV; scalar inputs use Raw. These are diagnostic images, independent of final shading. A linked input's default is not its evaluated value. applied_recipe records accepted operations in order; declared colors are sRGB. Do not treat a rejected proposal as applied or a recipe as a full shader evaluation.
photo fuses observed RGB. It does not remove lighting, shadows or reflections. Keep unknown and officially masked pixels on the original material. For photo_content, use only documented fit frames with clearly visible print. photo_contrast (0.5..2) and photo_gain (each RGB component 0.5..2) apply a common linear-space adjustment about the median observed color. If appearance_bake_density reports density_preserved=false and writing is blurry, reproject from the originals. Do not upscale an old atlas or change lettering.
Only in the layered workflow with no texture_policy, choose photo, pbr or procedural for repeating materials. Use parameters for paint, metal and glass when possible. Use linoleum for finely mottled resilient flooring when supported. Procedural requires category; pbr requires a positive material query of at most eight English words without negative keywords. Use a matching photograph or procedural pattern if no asset fits. Photo projection requires a real plane. Replacing a shader rebuilds its physical nodes. For PBR, pattern_strength is 0..1, normal_strength is 0..2, and roughness_map_weight is 0..1 with a roughness baseline (default mix 20%). Change the material if its pattern itself is wrong.
{objective_instruction}. Compare only fit frames when choosing changes. The same color response applies to every camera. Preserve visible detail when improving a score. signed_mean_error is rendered minus observed sRGB on the same valid pixels. Reference/render standard deviations can indicate lost contrast. Account for geometry, illumination and reflections before changing the base color. Use refinement_feedback and validation_feedback to correct rejected or invalid proposals. Change only the requested mechanism. For local deviations consider texture, UVs and roughness; for consistent room-wide deviations inspect illumination.
Provide exactly one reviewed_targets entry per target with its id and photographic reason. Use the supplied stage-specific JSON Schema. For unused optional controls write null. A numeric zero is an actual edit. For a material task set lighting to {{}}. For a lighting task set materials to []; leave each unused room control, including lights, null. To keep the whole scene, set materials to [] and every available lighting control to null. {visual_review_field} global_materials targets only documented residual issues. For editable non-text materials parameters may use base_color_scale (0.25..4) on the existing linear color, preserving its connections. Use emission_color and emission_strength only for observed active emitters.
Colors in proposals are sRGB 0..1; inventory values marked linear are scene-linear. Coordinates are Z-up meters, rotations are XYZ radians, and light emission is along local -Z. light_fixture_measurements gives measured positions, dimensions and unoriented long axes. Use light_fixture_state_evidence for visible emission and on/off state. Measurement alone does not prove a lamp was on. Masked fixture crops are evidence only, not additional scoring views. Match each photographed active fixture to an actual light. If its illumination is missing, propose a source at the documented emitter oriented toward the observed illuminated surfaces. Reuse existing lights by existing_name with their actual type. Avoid duplicate energy, invented sources and changes to fixture geometry. SUN accepts angle, SPOT accepts spot_size and spot_blend. Measured fixtures allow energy and color; measured AREA lights also allow uplight_fraction (0..1) while preserving total energy, position and dimensions. Test physical causes before exposure. When allowed, view_transform may be AgX or Standard. Fit a single room-wide look/exposure from fit views only, using fixed gamma and the declared transform."""


def finite_number(value, low, high, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise ValueError(f"{label} must be finite and within {low}..{high}")


def vector(value, length, low, high, label):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} requires an array of length {length}")
    for item in value:
        finite_number(item, low, high, label)


def validate_decision(decision, surfaces, targets, phase, existing_lights=()):
    if not isinstance(decision, dict) or set(decision) != {
        "reviewed_targets",
        "materials",
        "lighting",
        "unresolved",
    }:
        raise ValueError("The appearance response has missing or unknown fields")
    reviewed = decision["reviewed_targets"]
    if not isinstance(reviewed, list) or any(
        not isinstance(item, dict)
        or set(item) != {"id", "reason"}
        or not isinstance(item["reason"], str)
        or not item["reason"].strip()
        for item in reviewed
    ):
        raise ValueError("Each reviewed target needs a photographic rationale")
    if len(reviewed) != len(targets) or {item["id"] for item in reviewed} != set(targets):
        raise ValueError("reviewed_targets must list the complete target set exactly once")
    if not isinstance(decision["unresolved"], list) or any(
        not isinstance(item, str) for item in decision["unresolved"]
    ):
        raise ValueError("unresolved must be a list of reason strings")
    lighting_phase = phase in (
        "initial_lighting",
        "calibrate_lighting",
        "global_lighting",
    )
    if not isinstance(decision["materials"], list) or not isinstance(decision["lighting"], dict):
        raise ValueError("Invalid material or lighting declaration type")
    if (lighting_phase and decision["materials"]) or (not lighting_phase and decision["lighting"]):
        raise ValueError("Do not mix lighting and material edits in one task")
    by_id, occupied = {s["id"]: s for s in surfaces}, set()
    allowed = {
        "surface_id",
        "kind",
        "reason",
        "color",
        "base_color_scale",
        "roughness",
        "metallic",
        "transmission",
        "ior",
        "specular_ior_level",
        "emission_color",
        "emission_strength",
        "category",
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
        "photo_frames",
    }
    for operation in decision["materials"]:
        if (
            not isinstance(operation, dict)
            or set(operation) - allowed
            or not {"surface_id", "kind", "reason"} <= set(operation)
        ):
            raise ValueError("Material declaration has an unknown field or lacks its reason")
        surface = by_id.get(operation["surface_id"])
        if surface is None or surface["owner"] not in targets:
            raise ValueError("Material surface is outside the current target set")
        if (
            operation["kind"] not in ("parameters", "photo", "pbr", "procedural")
            or not isinstance(operation["reason"], str)
            or not operation["reason"].strip()
        ):
            raise ValueError("Invalid material kind or reason")
        check_texture_edit(surface, operation, surface.get("material", {}).get("linked_inputs", []))
        if "photo_frames" in operation and operation["kind"] != "photo":
            raise ValueError("Only photo operations accept photo_frames")
        if surface.get("texture_policy") == "photo_content" and operation["kind"] == "photo":
            frames = operation.get("photo_frames")
            if (
                not isinstance(frames, list)
                or not frames
                or any(type(f) is not int for f in frames)
            ):
                raise ValueError(
                    "Reprojection requires photo_frames showing legible content and a specific photographic rationale"
                )
        if "base_color_scale" in operation:
            if (
                operation["kind"] != "parameters"
                or "color" in operation
                or not surface.get("texture_editable")
                or surface.get("content_sensitive")
                or surface.get("material", {}).get("appearance_source") == "photo"
            ):
                raise ValueError(
                    "Use base_color_scale only on editable non-text substrates and never with fixed color"
                )
            finite_number(operation["base_color_scale"], 0.25, 4, "base_color_scale")
        if "photo_contrast" in operation or "photo_gain" in operation:
            if operation["kind"] != "photo" or surface.get("texture_editable") is False:
                raise ValueError(
                    "Photo color calibration requires a photo projection on an editable target"
                )
            if "photo_contrast" in operation:
                finite_number(operation["photo_contrast"], 0.5, 2, "photo_contrast")
            if "photo_gain" in operation:
                vector(operation["photo_gain"], 3, 0.5, 2, "photo_gain")
        if surface.get("texture_editable") is False:
            if operation["kind"] != "parameters" or set(operation) & {
                "color",
                "tile_size_m",
                "category",
                "query",
                "pattern_strength",
                "normal_strength",
                "roughness_map_weight",
                "photo_contrast",
                "photo_gain",
            }:
                raise ValueError("Protected foreground images and base colors must be preserved")
            linked = surface.get("material", {}).get("linked_inputs", [])
            for key, socket in [
                ("roughness", "Roughness"),
                ("metallic", "Metallic"),
                ("transmission", "Transmission Weight"),
                ("specular_ior_level", "Specular IOR Level"),
                ("emission_color", "Emission Color"),
            ]:
                if key in operation and socket in linked:
                    raise ValueError(
                        "Preserve linked foreground inputs and use a physical parameter scale"
                    )
        if (
            surface.get("material", {}).get("appearance_source") == "photo"
            and operation["kind"] != "photo"
        ):
            if operation["kind"] in ("pbr", "procedural") or "color" in operation:
                raise ValueError("Preserve confirmed original photo content")
        if surface.get("content_sensitive") and operation["kind"] != "photo":
            if operation["kind"] in ("pbr", "procedural") or "color" in operation:
                raise ValueError(
                    "Preserve original lettering/artwork; only photo content or physical parameters may change"
                )
        faces = {
            (leaf["mesh"], index)
            for leaf in surface.get("members", [surface])
            for index in leaf["polygons"]
        }
        if occupied & faces:
            raise ValueError("Target polygons overlap in this decision")
        occupied |= faces
        for key in ("color", "emission_color"):
            if key in operation:
                vector(operation[key], 3, 0, 1, key)
        for key in ("roughness", "metallic", "transmission", "specular_ior_level"):
            if key in operation:
                finite_number(operation[key], 0, 1, key)
        for key in (
            "roughness_scale",
            "metallic_scale",
            "transmission_scale",
            "specular_ior_level_scale",
        ):
            if key in operation:
                finite_number(operation[key], 0.25, 4, key)
                if key.removesuffix("_scale") in operation:
                    raise ValueError(
                        "Do not specify both a fixed value and a scale for the same property"
                    )
        for key, high in [
            ("pattern_strength", 1),
            ("normal_strength", 2),
            ("roughness_map_weight", 1),
        ]:
            if key in operation:
                finite_number(operation[key], 0, high, key)
                if operation["kind"] not in ("pbr", "procedural"):
                    raise ValueError(
                        "Texture detail controls require a PBR or procedural background material"
                    )
        if "roughness_map_weight" in operation and (
            operation["kind"] != "pbr" or "roughness" not in operation
        ):
            raise ValueError("roughness_map_weight requires PBR and a roughness baseline")
        if (
            operation["kind"] == "pbr"
            and "pattern_strength" in operation
            and "color" not in operation
        ):
            raise ValueError("PBR pattern strength requires a base color")
        if "ior" in operation:
            finite_number(operation["ior"], 1, 3, "ior")
        if "emission_strength" in operation:
            finite_number(operation["emission_strength"], 0, 1000, "emission_strength")
        if "tile_size_m" in operation:
            vector(operation["tile_size_m"], 2, 0.001, 100, "tile_size_m")
        if operation["kind"] == "photo" and surface["plane"] is None:
            raise ValueError("Photo content requires a real plane")
        if operation["kind"] == "procedural" and operation.get("category") not in (
            "carpet",
            "fabric",
            "plaster",
            "tile",
            "brick",
            "wood_planks",
            "linoleum",
        ):
            raise ValueError("Unknown procedural material category")
        if operation["kind"] == "pbr" and (
            not isinstance(operation.get("query"), str) or not operation["query"].strip()
        ):
            raise ValueError("PBR requires a photo-supported asset query")
        if operation["kind"] == "pbr" and (
            len(operation["query"].split()) > 8
            or re.search(r"\b(no|not|without|avoid)\b", operation["query"], re.I)
        ):
            raise ValueError("Use a short positive material query without exclusions")
    lighting = decision["lighting"]
    if set(lighting) - {
        "exposure",
        "world_strength",
        "world_color",
        "lights",
        "view_transform",
    }:
        raise ValueError("Unknown lighting field")
    if lighting.get("view_transform", "AgX") not in ("AgX", "Standard"):
        raise ValueError("Supported view transforms are AgX and Standard")
    for key, low, high in [("exposure", -4, 4), ("world_strength", 0, 10)]:
        if key in lighting:
            finite_number(lighting[key], low, high, key)
    if "world_color" in lighting:
        vector(lighting["world_color"], 3, 0, 1, "world_color")
    seen = set()
    existing = {light["name"]: light for light in existing_lights}
    for light in lighting.get("lights", []):
        if not isinstance(light, dict) or set(light) - {
            "id",
            "type",
            "position",
            "rotation",
            "energy",
            "color",
            "size",
            "size_y",
            "evidence",
            "existing_name",
            "angle",
            "spot_size",
            "spot_blend",
            "uplight_fraction",
        }:
            raise ValueError("Unknown light declaration field")
        required = {"id", "type", "evidence"} | (
            set() if light.get("existing_name") else {"position", "energy"}
        )
        if (
            not required <= set(light)
            or not isinstance(light["evidence"], str)
            or not light["evidence"].strip()
        ):
            raise ValueError(
                "Every light needs its required fields and evidence of a real source in the photographs"
            )
        if (
            not isinstance(light["id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", light["id"])
            or light["id"] in seen
        ):
            raise ValueError("Invalid or duplicate light ID")
        seen.add(light["id"])
        if light["type"] not in ("AREA", "POINT", "SPOT", "SUN"):
            raise ValueError("Unknown light type")
        if "uplight_fraction" in light:
            if light["type"] != "AREA" or not existing.get(light.get("existing_name"), {}).get(
                "measured_fixture_id"
            ):
                raise ValueError("uplight_fraction requires a measured AREA light")
            finite_number(light["uplight_fraction"], 0, 1, "uplight_fraction")
        if "existing_name" in light:
            if (
                light["existing_name"] not in existing
                or existing[light["existing_name"]]["type"] != light["type"]
            ):
                raise ValueError("Existing light name and type must match the scene")
            if existing[light["existing_name"]].get("measured_fixture_id") and set(light) - {
                "id",
                "type",
                "existing_name",
                "evidence",
                "energy",
                "color",
                "uplight_fraction",
            }:
                raise ValueError(
                    "Measured fixtures permit only energy, color or AREA uplight fraction; preserve pose and dimensions"
                )
        if "position" in light:
            vector(light["position"], 3, -10000, 10000, "position")
        if "rotation" in light:
            vector(light["rotation"], 3, -math.tau, math.tau, "rotation")
        if "color" in light:
            vector(light["color"], 3, 0, 1, "color")
        if "energy" in light:
            finite_number(light["energy"], 0, 10000 if light["type"] != "SUN" else 20, "energy")
        for key in ("size", "size_y"):
            if key in light:
                finite_number(light[key], 0.001, 100, key)
        for key in ("angle", "spot_size"):
            if key in light:
                finite_number(light[key], 0.001, math.pi, key)
        if "spot_blend" in light:
            finite_number(light["spot_blend"], 0, 1, "spot_blend")
    return decision


def validate_visual_review(decision, surfaces, targets, phase, lights, fit_frames, feedback=None):
    if not isinstance(decision, dict):
        raise ValueError("Visual review requires a JSON object")
    review = decision.get("visual_review")
    validate_decision(
        {k: v for k, v in decision.items() if k != "visual_review"},
        surfaces,
        targets,
        phase,
        lights,
    )
    if not isinstance(review, dict):
        raise ValueError(
            "visual_review must be one JSON object with frames, observation, expected_change and action"
        )
    fields = {"frames", "observation", "expected_change", "action"}
    if set(review) != fields:
        raise ValueError(
            f"visual_review: missing keys {sorted(fields - review.keys())}; unexpected keys {sorted(review.keys() - fields)}"
        )
    frames = review["frames"]
    if (
        not isinstance(frames, list)
        or not frames
        or not all(type(f) is int and f in fit_frames for f in frames)
    ):
        raise ValueError("Use only supplied fit frames for the review")
    if not all(
        isinstance(review[k], str) and review[k].strip() for k in ("observation", "expected_change")
    ):
        raise ValueError(
            "Describe the photographic difference and expected effect or missing evidence"
        )
    changed = bool(decision["materials"] or decision["lighting"])
    if review["action"] not in (("trial",) if changed else ("matched", "insufficient_evidence")):
        raise ValueError("Review action must match the actual edits")
    scales = {
        "roughness_scale",
        "metallic_scale",
        "transmission_scale",
        "specular_ior_level_scale",
        "base_color_scale",
    }
    physical = {
        "color",
        "roughness",
        "metallic",
        "transmission",
        "ior",
        "specular_ior_level",
        "emission_color",
        "emission_strength",
    }
    for op in decision["materials"]:
        if {"emission_strength", "emission_color"}.intersection(op):
            raise ValueError("Keep emitter output fixed during a local material trial.")
        if any(f not in frames for f in op.get("photo_frames", [])):
            raise ValueError("Use only fit frames cited in the review for photo projection")
        if (
            op["kind"] == "parameters"
            and not physical.intersection(op)
            and not any(op[k] != 1 for k in scales.intersection(op))
        ):
            raise ValueError(
                "A material trial needs a concrete parameter change; a scale of one has no effect"
            )
    lighting = decision["lighting"]
    if lighting == {"lights": []} or any(
        light.get("existing_name") and not set(light) - {"id", "existing_name", "type", "evidence"}
        for light in lighting.get("lights", [])
    ):
        raise ValueError("A lighting trial needs actual light parameters")
    if feedback and feedback.get("previous_outcome") in ("rejected", "kept"):

        def edits(row):
            materials = [{k: v for k, v in op.items() if k != "reason"} for op in row["materials"]]
            lighting = dict(row["lighting"])
            if "lights" in lighting:
                physical_lights = [
                    {k: v for k, v in source.items() if k != "evidence"}
                    for source in lighting["lights"]
                ]
                lighting["lights"] = sorted(
                    physical_lights,
                    key=lambda light: light.get("existing_name", light["id"]),
                )
            return sorted(materials, key=lambda op: op["surface_id"]), lighting

        if changed and edits(feedback["previous_decision"]) == edits(decision):
            raise ValueError(
                "Change the parameters or hypothesis from the previous unsuccessful trial"
            )
    return decision


def scope_edit_prompt_context(context, lighting_task):
    common = (
        "targets",
        "dimension",
        "scene_proposal",
        "current_round_trials",
        "fit_frames",
        "originals",
        "evidence_frames",
        "objective",
        "refinement_feedback",
        "validation_feedback",
    )
    specific = (
        (
            "lighting",
            "light_fixture_measurements",
            "light_fixture_state_evidence",
            "window_light_anchors",
        )
        if lighting_task
        else ("appearance_policy", "view_instruction", "ranked_object_frames")
    )
    data = {key: context[key] for key in (*common, *specific) if context.get(key) is not None}
    target_ids = set(context.get("targets", []))
    relevant = [
        row
        for row in context.get("unresolved", [])
        if isinstance(row, dict)
        and (
            row.get("id") in target_ids
            or row.get("component") in target_ids
            or target_ids.intersection(row.get("targets") or [])
            or (
                lighting_task
                and (
                    row.get("dimension") == "lighting"
                    or row.get("phase") == "fixture_initialization"
                )
            )
        )
    ]
    if relevant:
        data["unresolved"] = relevant
    if lighting_task:
        return data
    data["lighting_summary"] = {
        k: v
        for k, v in context.get("lighting", {}).items()
        if k in ("view_transform", "exposure", "look", "gamma", "world")
    }
    profiles, identifiers, surfaces = {}, {}, []
    for surface in context.get("surfaces", []):
        row = {k: v for k, v in surface.items() if k != "material"}
        if "material" in surface:
            key = json.dumps(surface["material"], sort_keys=True)
            if key not in identifiers:
                identifier = f"m{len(profiles)}"
                identifiers[key] = identifier
                profiles[identifier] = surface["material"]
            row["material_profile"] = identifiers[key]
        surfaces.append(row)
    data.update(surfaces=surfaces, material_profiles=profiles)
    diagnostics = context.get("material_channel_diagnostics")
    if diagnostics:
        data["material_channel_diagnostics"] = {
            "views": [
                {k: r[k] for k in ("frame_id", "render", "channel", "display") if k in r}
                for r in diagnostics["views"]
            ],
            "unsupported_materials": diagnostics.get("unsupported_materials", []),
        }
    return data


async def request_decision(directory, context, images, args, phase):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    context_path = directory / "context.json"
    write(context_path, context)
    edit_phase = phase not in (
        "fixture_initialization",
        "visual_comparison",
        "multiview_review",
    )
    if phase == "fixture_initialization":
        from .calibrate_multiview_appearance import FIXTURE_PROMPT

        schema = fixture_response_schema(context)
        prompt = (
            FIXTURE_PROMPT
            + " Use null for shared_source_with unless sharing a verified source, and null for unused distribution controls."
        )
        if context.get("photo_region_frames"):
            prompt += (
                "\nFinal labeled sheets show previously unlisted RGB-D bright regions. Each blue box marks the same "
                "world region in independent photographs. Identify actual operating indoor fixtures, including "
                "suspended luminous strips. Mark reflections, daylight windows, screens and brightly lit surfaces "
                "off or uncertain. Confirm on only if the same emitting aperture is visually evident in at least "
                "two of its own marked frames; cite both. Some regions can belong to one long fixture: share one "
                "source when their emitting footprints overlap. These bounds and axes are scan estimates, not "
                "semantic labels. Place a source just outside the emitting surface to avoid self-occlusion."
            )
    elif phase == "visual_comparison":
        from .check_scene_appearance import comparison_prompt

        schema = comparison_response_schema(context)
        prompt = comparison_prompt(bool(context.get("focus")))
    elif phase == "multiview_review":
        from .review_scene_appearance import SCENE_REVIEW_PROMPT, scene_review_schema

        schema = scene_review_schema(context)
        fields = ", ".join(schema["$defs"]["proposal"]["required"])
        prompt = (
            SCENE_REVIEW_PROMPT
            + "\nExact top-level keys: "
            + ", ".join(schema["required"])
            + ". Exact fields inside each proposals[] item: "
            + fields
            + "."
        )
        if "priority_surfaces" in context:
            from .check_scene_appearance import PRIORITY_PROMPT

            prompt += PRIORITY_PROMPT
        if "appearance_todos" in context:
            from .review_scene_appearance import TODO_PROMPT

            prompt += TODO_PROMPT
            if context["appearance_todos"]:
                prompt += (
                    " For a new or pending local issue set reopen to null. For a previously assessed local issue, "
                    "cite the current visible residual in the proposal frames, a different executable mechanism, "
                    "or newly changed illumination and its observed effect. Otherwise leave reopen null."
                )
    else:
        visual = context.get("objective", {}).get("name") == "visual_similarity"
        objective = (
            "Prioritize visual similarity to the photographs across views; PSNR is diagnostic"
            if visual
            else "Prioritize PSNR against the original photographs"
        )
        schema = edit_response_schema(phase, context)
        review_field = ""
        if context.get("visual_review_required"):
            review_field = 'For the visual review use this shape with actual evidence: "visual_review":{"action":"trial","frames":[123],"observation":"visible difference","expected_change":"visible effect"}.'
        prompt = PROMPT.format(
            phase=phase,
            images=", ".join(map(str, images)),
            objective_instruction=objective,
            visual_review_field=review_field,
        )
    prompt_data = context
    group_members = {}
    if edit_phase and context.get("visual_review_required") and visual:
        lighting_task = phase in (
            "initial_lighting",
            "calibrate_lighting",
            "global_lighting",
        )
        scoped_context = context
        if (
            not lighting_task
            and context.get("dimension") == "material"
            and context.get("instance_surface_keys")
        ):
            representatives, group_members = group_instance_surfaces(context)
            scoped_context = {**context, "surfaces": representatives}
            schema = edit_response_schema(phase, scoped_context)
        prompt_data = scope_edit_prompt_context(scoped_context, lighting_task)
        if group_members:
            write(directory / "material_group_members.json", group_members)
            for surface in prompt_data["surfaces"]:
                if surface["id"] in group_members:
                    surface["instance_count"] = len(group_members[surface["id"]])
        options = context.get("shared_parameter_options", {})
        if options:
            prompt_data["shared_parameters"] = {
                s["id"]: options[s["id"]] for s in scoped_context["surfaces"] if s["id"] in options
            }
        prompt = (
            "Inspect the attached real photographs and same-camera renders. Prioritize visual similarity. "
            "Return the stage-specific JSON with one reviewed_targets entry per target. "
            "Preserve geometry, placement and cameras. Use the provided evidence directly without tools. "
            "Unused optional controls are null; zero is a real edit. "
        )
        prompt += review_field + " "
        if lighting_task:
            prompt += (
                "Confirm the proposed room-wide lighting issue on modeled receiving surfaces before editing. "
                "If only a local material discrepancy is visible, return empty edits. Use Z-up metres, XYZ radians, and local -Z for emission. "
                "Reuse measured lights by exact name. Respect fixture state, direction, total power and locked color response. "
                "For measured AREA lights the uplight fraction shares the same power. Keep materials empty."
            )
        else:
            prompt += (
                "Only edit the requested target and part. Use surface IDs from surfaces, and look up their current "
                "shader inputs in material_profiles. Profile keys are not surface IDs. Colors in proposals are sRGB; "
                "inventory colors marked linear are scene-linear. Do not edit overlapping slots and planes. Preserve "
                "UVs, protected surfaces and connected maps. Use supported scalar multipliers on linked inputs. "
                "Specular IOR Level is independent of IOR. Use either a fixed value or a scale. Keep emitter output, "
                "scene lights, world illumination and exposure fixed. In channel diagnostics linked defaults are not evaluated values. "
                "Keep lighting empty. "
            )
            if group_members or options:
                prompt += (
                    "Each representative with instance_count applies one parameter edit to equivalent members. "
                    "When choosing a channel with shared_parameters, use the listed verified instance value. "
                )
            if any(s.get("texture_policy") == "photo_content" for s in context.get("surfaces", [])):
                prompt += (
                    "Only project observed printed fronts using their paired original RGB-D and allowed photo_frames. "
                    "Preserve text, borders and masked texels. photo_gain and photo_contrast adjust existing photographic content."
                )
    if phase in (
        "initial_lighting",
        "calibrate_lighting",
        "global_lighting",
    ) and context.get("window_light_anchors"):
        prompt += (
            "\nwindow_light_anchors are calibrated AREA poses facing into the room. Verify actual daylight in the "
            "listed fit frames and distinguish exterior windows, interior glass and blinds. Copy id, type, position, "
            "rotation, size and size_y, then specify energy, color and photographic evidence. Reuse the same pane ID."
        )
    if context.get("visual_review_required"):
        prompt += (
            "\nCompare the photographs with the retained scene. For architecture, verify the targeted face, edge or curved side against adjacent surfaces. Preserve unrelated faces. Compare the latest retained render after any accepted lighting or material changes. If the photographed discrepancy has already been resolved, return matched with empty edits. Otherwise test only the mechanism in dimension and scene_proposal. "
            "Separate geometry and lighting discrepancies from material changes. "
            "Return visual_review as one JSON object with exactly four keys: frames, observation, expected_change, action. Cite target IDs in reviewed_targets[].id and material surface IDs in materials[].surface_id. Use actual IDs from evidence_frames in the frames array. "
            "For trial provide an executable change. Inspect prior feedback before retrying. For matched or "
            "insufficient_evidence return empty edits with a concrete reason."
        )
    if phase != "visual_comparison":  # A/B prompts and their cache keys already include this rule.
        prompt += "\n" + MISSING_BACKGROUND_RULE
        if phase == "multiview_review":
            prompt += (
                " Note the missing scenery in the observation. Omit proposals and recurring todos "
                "for that cause. Continue checking every required component for other issues."
            )
        elif edit_phase:
            prompt += (
                " Use independent evidence on modeled surfaces to justify material, texture, lighting "
                "or exposure edits. If missing scenery is the sole cause, keep the current settings "
                "and return empty edits with the reason."
            )
    prompt += "\nWrite all explanatory text in English. Preserve exact identifiers and literal image content.\nTask data:\n"
    prompt += json.dumps(prompt_data, ensure_ascii=False, separators=(",", ":"))
    output_schema = directory / "response_schema.json"
    write(output_schema, schema)
    (directory / "prompt.md").write_text(prompt)
    spec = ReviewSessionSpec(
        prompt=prompt,
        cwd=directory,
        model=args.model,
        reasoning_effort=getattr(args, "appearance_reasoning_effort", "xhigh"),
        input_images=tuple(Path(image) for image in images),
        output_schema=output_schema,
        step_budget=args.appearance_step_budget,
        timeout_seconds=args.appearance_timeout_seconds,
    )
    terminal = await args.review_sessions.run(spec, phase)
    if terminal is None or terminal.is_error or terminal.stopped:
        raise AppearanceResponseError(
            "The appearance review session ended without a complete response. See the session log."
        )
    (directory / "response.txt").write_text(terminal.result)
    decision = json.loads(terminal.result)
    if edit_phase:
        decision = unpack_edit_controls(decision, schema)
        if group_members or context.get("shared_parameter_options"):
            decision = expand_instance_parameters(
                decision, group_members, context.get("shared_parameter_options", {})
            )
    # Keep the raw response. Unwrap only a single result whose identity matches the sole target.
    if context.get("visual_review_required") and isinstance(decision, dict):
        review = decision.get("visual_review")
        if isinstance(review, list) and len(review) == 1 and isinstance(review[0], dict):
            review = review[0]
            decision["visual_review"] = review
        if (
            isinstance(review, dict)
            and "target" in review
            and context.get("targets") == [review["target"]]
        ):
            del review["target"]
    write(directory / "decision.json", decision)
    return decision


def prepare_photo_calibration(color_path, contrast, gain, directory):
    import numpy as np
    from PIL import Image

    from utils.store_artifacts import file_sha256 as digest

    finite_number(contrast, 0.5, 2, "photo_contrast")
    vector(gain, 3, 0.5, 2, "photo_gain")
    with Image.open(color_path) as image:
        if image.mode != "RGBA":
            raise ValueError(
                "Photo calibration requires an RGBA projection with a validity alpha channel"
            )
        values = np.asarray(image)
    valid = values[..., 3] > 250
    if not valid.any():
        raise ValueError("Photo calibration found no reliably observed source pixels")
    rgb = values[valid, :3].astype(np.float64) / 255
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    median = np.median(linear, axis=0)
    pivot = np.maximum(median, (1 / 255) / 12.92)
    effective = np.asarray(gain) * pivot ** (1 - contrast)
    mapped = linear**contrast * effective
    record = {
        "contrast": contrast,
        "gain_rgb": gain,
        "pivot_linear_rgb": pivot.tolist(),
        "pivot_floor_applied": (pivot > median).tolist(),
        "effective_gain_rgb": effective.tolist(),
        "valid_pixels": int(valid.sum()),
        "clipped_pixel_fraction": float(np.any(mapped > 1, axis=1).mean()),
        "color_sha256": digest(Path(color_path)),
        "space": "scene-linear RGB",
        "formula": "clip(pivot * (source / pivot) ** contrast * gain, 0, 1)",
        "lighting_removed": False,
        "scope": "Fixed color response on valid photo pixels only. Preserve geometry and unobserved areas.",
    }
    write(Path(directory) / "photo_calibration.json", record)
    return record


def prepare_material_files(decision, surfaces, views, directory):
    directory = Path(directory)
    result, deferred = [], []
    by_id = {surface["id"]: surface for surface in surfaces}
    for index, operation in enumerate(decision["materials"]):
        operation = dict(operation)
        out = directory / f"material_{index:03d}"
        if operation["kind"] == "photo":
            try:
                selected_views = views
                if "photo_frames" in operation:
                    selected_views = [
                        v for v in views if v["frame_id"] in operation["photo_frames"]
                    ]
                    if {v["frame_id"] for v in selected_views} != set(operation["photo_frames"]):
                        raise ValueError(
                            "The requested texture frames are outside this trial's observed views"
                        )
                record = extract_surface_texture(
                    by_id[operation["surface_id"]]["plane"], selected_views, out
                )
            except SurfaceObservationError as exc:
                deferred.append(
                    {
                        "surface_id": operation["surface_id"],
                        "reason": str(exc),
                        "status": "needs_review",
                    }
                )
                continue
            if "photo_contrast" in operation or "photo_gain" in operation:
                calibration = prepare_photo_calibration(
                    record["color"],
                    operation.get("photo_contrast", 1),
                    operation.get("photo_gain", [1, 1, 1]),
                    out,
                )
                operation["photo_calibration"] = calibration
                record["photo_calibration"] = calibration
                write(out / "source.json", record)
            operation["files"] = {"color": record["color"]}
            if record.get("redaction"):
                operation["files"]["redaction"] = record["redaction"]
            operation["source_record"] = str(out / "source.json")
        elif operation["kind"] == "pbr":
            hits = search_assets(operation["query"])
            if not hits:
                deferred.append(
                    {
                        "surface_id": operation["surface_id"],
                        "status": "needs_review",
                        "reason": f"No matching PBR asset: {operation['query']}. Retained the current material. A later trial can use a photo or procedural material.",
                    }
                )
                continue
            asset = hits[0][0]
            recipe = {
                "color.jpg": {
                    "from": "polyhaven",
                    "id": asset,
                    "map": "Diffuse",
                    "res": "1k",
                },
                "roughness.jpg": {
                    "from": "polyhaven",
                    "id": asset,
                    "map": "Rough",
                    "res": "1k",
                },
                "normal.jpg": {
                    "from": "polyhaven",
                    "id": asset,
                    "map": "nor_gl",
                    "res": "1k",
                },
            }
            if "color" in operation:
                recipe["color.jpg"] = {
                    "from": "recolor",
                    "base": asset,
                    "map": "Diffuse",
                    "res": "1k",
                    "rgb": [round(v * 255) for v in operation["color"]],
                    "pattern_strength": operation.get("pattern_strength", 1),
                }
            materialize(recipe, out)
            write(out / "textures.json", recipe)
            operation["files"] = {
                key: str(out / f"{key}.jpg") for key in ("color", "roughness", "normal")
            }
            operation["source_record"] = str(out / "textures.json")
        result.append(operation)
    if deferred:
        directory.mkdir(parents=True, exist_ok=True)
        write(directory / "unobserved_surfaces.json", deferred)
    return {"operations": result, "unresolved": deferred}


def prepare_masked_photo_restoration(current, baseline, views, initial_blend, directory):
    import cv2

    by_id = {surface["id"]: surface for surface in current}
    operations, occupied, skipped = [], set(), []
    for surface in baseline:
        actual = by_id.get(surface["id"], {}).get("material", {})
        if (
            surface.get("texture_policy") == "preserve_maps"
            or not surface.get("texture_editable")
            or surface.get("plane") is None
            or actual.get("appearance_source") != "photo"
        ):
            continue
        if actual.get("masked_surface_restoration"):
            skipped.append(
                {
                    "surface_id": surface["id"],
                    "reason": "Masked restoration is already recorded on this surface",
                }
            )
            continue
        faces = {(surface["mesh"], index) for index in surface["polygons"]}
        if occupied & faces:
            continue
        occupied |= faces
        operations.append(
            {
                "surface_id": surface["id"],
                "kind": "photo",
                "reason": "Restore the initial substrate only under the official privacy mask and retain valid photo pixels",
            }
        )
    if not operations:
        return {"operations": [], "unresolved": [], "skipped": skipped}
    prepared = prepare_material_files(
        {"materials": operations}, baseline, views, Path(directory) / "materials"
    )
    restored = []
    for operation in prepared["operations"]:
        redaction = operation.get("files", {}).get("redaction")
        if not redaction:
            skipped.append(
                {
                    "surface_id": operation["surface_id"],
                    "reason": "No official privacy mask in this source",
                }
            )
            continue
        mask = cv2.imread(redaction, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("Masked restoration requires a valid projected mask")
        if not (mask > 0).any():
            skipped.append(
                {
                    "surface_id": operation["surface_id"],
                    "reason": "No unobserved masked pixels to restore",
                }
            )
            continue
        source = read(operation["source_record"])
        restored.append(
            {
                "surface_id": operation["surface_id"],
                "kind": "restore_masked_photo",
                "reason": operation["reason"],
                "files": {"redaction": redaction},
                "initial_blend": str(initial_blend),
                "source_record": operation["source_record"],
                "redaction_sha256": source["redaction_sha256"],
            }
        )
    return {
        "operations": restored,
        "unresolved": prepared["unresolved"],
        "skipped": skipped,
    }

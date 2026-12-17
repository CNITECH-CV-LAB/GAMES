"""Fit room lighting and surface response to registered multiview observations."""

from __future__ import annotations

import math
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from utils.store_artifacts import file_sha256 as digest
from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_json as write

from .check_scene_appearance import (
    compare_appearance,
    measure_appearance,
    reconstruct_observed_world,
    summarize_psnr,
)
from .prepare_appearance_inputs import prepare_fit_color_inputs, run_blender
from .review_scene_appearance import window_light_anchors


def observe_fit_lighting(view, render):
    image = cv2.imread(view["image"])
    depth = cv2.imread(view["depth"], cv2.IMREAD_UNCHANGED)
    rgba = cv2.imread(render, cv2.IMREAD_UNCHANGED)
    if (
        image is None
        or depth is None
        or depth.dtype != np.uint16
        or image.shape[:2] != depth.shape
        or rgba is None
        or rgba.ndim != 3
        or rgba.shape[2] != 4
    ):
        raise ValueError(
            "Lighting initialization requires paired RGB-D observations and RGBA renders"
        )
    h, w = depth.shape
    ratio = min(1.0, 420 / max(h, w))
    size = max(1, round(w * ratio)), max(1, round(h * ratio))
    photo = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    rgba = cv2.resize(rgba, size, interpolation=cv2.INTER_AREA)
    z = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
    valid = (z > 0) & (rgba[..., 3] > 250)
    if view.get("mask"):
        mask = cv2.imread(view["mask"], 0)
        if mask is None or mask.shape != depth.shape:
            raise ValueError(
                "The lighting initialization mask is missing or has different dimensions"
            )
        valid &= cv2.resize(mask.astype("f4"), size, interpolation=cv2.INTER_AREA) >= 255 - 1e-4
    if not valid.any():
        raise ValueError("Lighting initialization found no mutually valid pixels")
    error = photo[valid].astype("f4") - rgba[..., :3][valid].astype("f4")
    return {
        "rgb_squared_error": float(np.square(error).sum(dtype="f8")),
        "rgb_samples": error.size,
        "frame": view["frame_id"],
        "camera": np.asarray(view["camera_to_world_cv_source_z_up"])[:3, 3],
        "world": reconstruct_observed_world(z, view)[valid],
        "photo": photo[valid],
        "reference_luma": cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)[valid],
        "render_luma": cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2GRAY)[valid],
    }


def lighting_errors(observations):
    levels = [10, 50, 90]
    errors = [
        np.abs(
            np.percentile(o["reference_luma"], levels) - np.percentile(o["render_luma"], levels)
        ).mean()
        for o in observations
    ]
    return float(np.mean(errors))


def source_kind(surface):
    owner = str(surface.get("owner") or "")
    label = re.sub(
        r"[\s-]+", "_", (owner + " " + str(surface.get("appearance_category", ""))).lower()
    )
    if any(
        k in label
        for k in (
            "overhead_light",
            "ceiling_light",
            "ceiling_lamp",
            "recessed_light",
            "pendant_light",
            "light_panel",
            "chandelier",
            "顶灯",
            "吊灯",
            "筒灯",
        )
    ):
        return "ceiling"
    name = (surface.get("mesh", "") + " " + str(surface.get("material", {}).get("name"))).lower()
    if "interior" in label or "internal" in label or "内窗" in label:
        return None
    if ("window" in label or "窗" in label) and any(
        k in name for k in ("glass", "glazing", "玻璃")
    ):
        return "window"
    return None


def emissive_kind(surface):
    if source_kind(surface) == "ceiling":
        return "downward"
    owner = str(surface.get("owner") or "").lower()
    semantic = owner + " " + str(surface.get("appearance_category") or "").lower()
    part = (
        surface.get("mesh", "") + " " + str(surface.get("material", {}).get("name") or "")
    ).lower()
    if any(s in part for s in ("frame", "stand", "backplate", "housing", "bracket")):
        return None
    if any(s in semantic for s in ("lamp", "light", "灯", "luminaire", "illuminated_sign", "neon")):
        return "lamp"
    if any(s in part for s in ("emitter", "emissive", "diffuser", "led_strip", "发光")):
        return "lamp"
    if any(
        s in semantic
        for s in ("monitor", "television", "display", "screen", "laptop", "屏幕", "显示器")
    ) or re.fullmatch(r"tv\d+", owner):
        if any(s in part for s in ("screen", "display", "panel", "pixels", "显示面")):
            return "display"
    return None


def propose_emissive_surfaces(surfaces, observations, lights, initialized):
    owners = {}
    reasons = {}
    for s in surfaces:
        kind = emissive_kind(s)
        if not kind or not s.get("id") or not s.get("owner"):
            continue
        owners.setdefault(s["owner"], []).append((s, kind))
    result = []
    for owner, candidates in sorted(owners.items()):
        kind = candidates[0][1]
        slots = [s for s, k in candidates if "::plane" not in s["id"]] or [s for s, k in candidates]
        editable_slots = [s for s in slots if not s.get("material", {}).get("has_native_emission")]
        existing_surface = owner in initialized or not editable_slots
        slots = editable_slots or slots
        xyz_per_view, colors_per_view, centers = [], [], []
        radius = 0.10 if kind == "downward" else 0.045
        for obs in observations:
            xyz, rgb = obs["world"], obs["photo"]
            near = np.zeros(len(xyz), bool)
            for s in slots:
                low, high = np.asarray(s["bounds"])
                near |= np.all((xyz >= low - radius) & (xyz <= high + radius), axis=1)
            if not near.any():
                continue
            bright = obs["reference_luma"] >= 218
            if kind == "display":
                bright &= obs["reference_luma"] >= np.percentile(obs["reference_luma"], 60) + 35
                if np.mean(bright[near]) < 0.12:
                    continue
            if kind == "downward":
                bright &= rgb.min(axis=1) >= 198
            mask = bright & near
            if mask.sum() >= 10:
                xyz_per_view.append(xyz[mask])
                colors_per_view.append(rgb[mask, ::-1])
                centers.append(obs["camera"])
        supported, colors, seen = [], [], []
        trees = [cKDTree(v) for v in xyz_per_view]
        for i, xyz in enumerate(xyz_per_view):
            match = np.zeros(len(xyz), bool)
            for j, tree in enumerate(trees):
                if np.linalg.norm(centers[i] - centers[j]) > 0.05:
                    match |= tree.query(xyz)[0] < radius
            if match.sum() >= 5:
                supported.append(xyz[match])
                colors.append(colors_per_view[i][match])
                seen.append(centers[i])
        if len(seen) < 2:
            reasons[owner] = "insufficient_consistent_bright_surface"
            continue
        xyz = np.concatenate(supported)
        center = np.median(xyz, axis=0)
        direction = (
            np.array([0.0, 0.0, -1.0]) if kind == "downward" else np.mean(seen, axis=0) - center
        )
        direction /= max(np.linalg.norm(direction), 1e-6)
        tint = np.median(np.concatenate(colors), axis=0).astype(float)
        tint = (tint / max(tint.max(), 1)) ** 2.2
        _, unique = np.unique(np.round(xyz / (radius / 3)), axis=0, return_index=True)
        paired = any(
            r.get("energy", 0) > 0
            and (
                r.get("measured_fixture_id") == owner
                or r.get("name", "") == "AppearanceLight_Bootstrap_" + owner
                or r.get("id") == "Bootstrap_" + owner
                or (
                    r.get("type") in ("AREA", "POINT", "SPOT")
                    and np.linalg.norm(
                        np.asarray(
                            r["position"]
                            if "position" in r
                            else np.asarray(r["matrix_world"])[:3, 3]
                        )
                        - center
                    )
                    <= 0.25
                )
            )
            for r in lights
            if "position" in r or "matrix_world" in r or "id" in r
        )
        result.append(
            {
                "owner": owner,
                "kind": kind,
                "surfaces": [s["id"] for s in slots],
                "points": xyz[unique].tolist(),
                "radius": radius,
                "direction": direction.tolist(),
                "color_linear": tint.tolist(),
                "strength": 6.0 if kind != "display" else 1.5,
                "paired_light": paired,
            }
        )
        reasons[owner] = "existing_emission" if existing_surface else "supported"
    # Overlapping labels can describe one emitter. Prefer its measured owner and merge only when
    # most emitting points overlap.
    named = {r.get("name", "").removeprefix("AppearanceLight_Bootstrap_") for r in lights}
    named.update(r.get("id", "").removeprefix("Bootstrap_") for r in lights)
    kept = []
    for candidate in sorted(
        result,
        key=lambda r: (
            reasons[r["owner"]] != "existing_emission",
            r["owner"] not in named,
            r["owner"],
        ),
    ):
        xyz = np.asarray(candidate["points"])
        for other in kept:
            a, b = sorted((xyz, np.asarray(other["points"])), key=len)
            distance = 0.8 * min(candidate["radius"], other["radius"])
            if np.mean(cKDTree(b).query(a)[0] < distance) >= 0.65:
                reasons[candidate["owner"]] = "same_observed_surface_as:" + other["owner"]
                break
        else:
            kept.append(candidate)
    return [s for s in kept if reasons[s["owner"]] != "existing_emission"], reasons


def propose_area_lights(surfaces, observations):
    owners = {}
    for surface in surfaces:
        kind = source_kind(surface)
        if kind and surface.get("owner"):
            owners.setdefault((surface["owner"], kind), []).append(surface["bounds"])
    proposed, evidence = [], {}
    for (owner, kind), bounds in sorted(owners.items()):
        box = np.asarray(bounds)
        lo, hi = box[:, 0].min(0), box[:, 1].max(0)
        points, cameras, counts = [], [], {}
        for obs in observations:
            # Require nearly white observations for lamp tubes but allow tinted sky through glazing.
            bright = (
                obs["photo"].min(1) >= 204 if kind == "ceiling" else obs["reference_luma"] >= 180
            )
            xyz = obs["world"][bright]
            inside = np.all((xyz >= lo - 0.12) & (xyz <= hi + 0.12), axis=1)
            visible = xyz[inside]
            if len(visible) >= 10:
                points.append(visible)
                cameras.append(obs["camera"])
                counts[obs["frame"]] = len(visible)
        rec = evidence[owner] = {"kind": kind, "visible_bright_pixels": counts}
        if len(cameras) < 2 or not any(np.linalg.norm(c - cameras[0]) > 0.05 for c in cameras[1:]):
            rec["status"] = "insufficient_independent_bright_rgbd_support"
            continue
        xyz = np.concatenate(points)
        center = np.median(xyz, axis=0)
        cov = np.cov(xyz[:, :2].T)
        axis = np.linalg.eigh(cov)[1][:, -1]
        yaw = math.atan2(axis[1], axis[0])
        spread = np.ptp(
            np.percentile(
                xyz[:, :2] @ np.column_stack((axis, [-axis[1], axis[0]])), [5, 95], axis=0
            ),
            axis=0,
        )
        if kind == "ceiling":
            length, width = np.clip(spread, [0.12, 0.07], [2.5, 1.5])
            center[2] = min(center[2], lo[2]) - 0.04
            rotation = [0.0, 0.0, yaw]
            energy = 180.0 * max(0.45, float(length))
        else:
            size = hi - lo
            if size[2] < 0.3 or np.max(size[:2]) < 0.3:
                rec["status"] = "too_small_for_window"
                continue
            normal = np.array([-axis[1], axis[0]])
            if normal @ (np.mean(cameras, axis=0)[:2] - center[:2]) < 0:
                normal *= -1
            center = (lo + hi) / 2
            center[:2] += normal * (0.12 + min(size[:2]) / 2)
            rotation = [math.pi / 2, 0.0, math.atan2(normal[1], normal[0]) - math.pi / 2]
            length, width = min(4.0, max(size[:2])), min(3.0, size[2])
            energy = 100.0 * length * width
        if any(np.linalg.norm(center - np.asarray(r["position"])) < 0.30 for r in proposed):
            rec["status"] = "overlapping_emitter"
            continue
        rec["status"] = "proposed"
        proposed.append(
            {
                "id": "Bootstrap_" + owner,
                "type": "AREA",
                "position": center.tolist(),
                "rotation": rotation,
                "size": float(length),
                "size_y": float(width),
                "energy": float(energy),
                "color": [1.0, 1.0, 1.0],
            }
        )
    return proposed, evidence


FIXTURE_PROMPT = """Audit indoor light fixtures before exposure or material fitting. Work directly from the attached images and supplied fixture data. Do not call tools, run commands, or reopen the attachments. First images show ORIGINAL and CURRENT for each fit camera; subsequent labeled crops show individual fixtures. Use the photos to decide whether each fixture was on. Read the lampshade, aperture, nearby wall/ceiling pools, direction and color falloff together. A measured box or a white lampshade alone is insufficient. Windows are handled separately. An emissive material is not proof of a corresponding direct light. For every confirmed on fixture missing a physical light, propose an executable source. Reuse a matched existing light; do not create duplicate energy. Do not invent or move visible geometry.
Return {"fixtures":[{"id":"exact ID","state":"on|off|uncertain","frames":[integer camera IDs],"reason":"photo evidence","source":null,"shared_source_with":null}]} covering every listed ID once. A measured assembly and its separately labeled emitting head may describe the same physical light. If two IDs share one aperture, put the source on one owner and give the other ON row source=null and shared_source_with="owner ID". Verify their locations and photos; proximity alone is insufficient. Use source=null for off, uncertain or already matched fixtures. For an ON fixture with no match, source must give position (XYZ world metres within the fixture bounds or up to 0.12 m outside its emitting head), energy (positive Blender watts), color (sRGB triple 0..1), size and size_y (positive metres, emitting head dimensions), and distribution. Use distribution="vertical" plus uplight_fraction (0..1 of total power) for upward, downward or mixed vertical light, "directed" plus direction (unit XYZ vector) for a tilted beam, or "omni" for diffuse point emission. For vertical light, position the downward primary just below the emitting head so the upward element 0.05 m above clears it. Include a plausible first trial even when the exact wattage is unknown. For each individual fixture, frames must be a subset of its allowed_frames. For an unlisted bright region judged on, include at least two of its own boxed_frame_ids. Never use another fixture's crop frame as evidence for this lamp. For uncertain fixtures describe the missing evidence. Return JSON only, all explanations in English."""


def fixture_matches(fixture, lights):
    owner = fixture["id"]
    lo, hi = np.asarray(fixture["bounds_z_up_m"])
    matches = []
    for light in lights:
        if light["type"] not in ("AREA", "POINT", "SPOT") or light["energy"] <= 0:
            continue
        identity = light.get("measured_fixture_id")
        position = np.asarray(light["matrix_world"])[:3, 3]
        if identity == owner or (
            not identity and np.all(position >= lo - 0.08) and np.all(position <= hi + 0.08)
        ):
            matches.append(light["name"])
    return matches


def fixture_light_operations(decision, fixtures, fit_frames, evidence):
    from .review_appearance_edit import finite_number, vector

    rows = decision.get("fixtures") if isinstance(decision, dict) else None
    by_id = {f["id"]: f for f in fixtures}
    if (
        not isinstance(rows, list)
        or len(rows) != len(by_id)
        or {row.get("id") for row in rows if isinstance(row, dict)} != set(by_id)
    ):
        raise ValueError("Return one fixture assessment for every measured fixture ID")
    result = []
    shared = {}
    for row in rows:
        owner = row["id"]
        fixture = by_id[owner]
        allowed = set(fit_frames) | {r["frame_id"] for r in evidence if r["id"] == owner}
        frames = row.get("frames")
        if isinstance(frames, list) and any(type(f) is not int or f not in allowed for f in frames):
            raise ValueError(
                f"{owner}.frames: invalid entries {[f for f in frames if type(f) is not int or f not in allowed]}; allowed {sorted(allowed)}"
            )
        if (
            row.get("state") not in ("on", "off", "uncertain")
            or not isinstance(row.get("reason"), str)
            or not row["reason"].strip()
            or not isinstance(frames, list)
            or (row["state"] != "uncertain" and not frames)
        ):
            raise ValueError(
                f"{owner}: cite supplied photographic evidence and a valid on/off/uncertain state"
            )
        if fixture.get("category") == "unlisted_bright_region" and row["state"] == "on":
            observed = {r["frame_id"] for r in evidence if r["id"] == owner}
            if len(set(frames) & observed) < 2:
                raise ValueError(
                    f"{owner}: confirm the emitting fixture in at least two of its boxed crop frames"
                )
        source = row.get("source")
        parent = row.get("shared_source_with")
        if parent is not None:
            if (
                not isinstance(parent, str)
                or parent not in by_id
                or parent == owner
                or row["state"] != "on"
                or fixture["matched_lights"]
                or source is not None
            ):
                raise ValueError(
                    f"{owner}: reference one other active fixture serving the same aperture"
                )
            shared[owner] = parent
            continue
        if row["state"] != "on" or fixture["matched_lights"]:
            if source is not None:
                raise ValueError(f"{owner}: keep existing, off and uncertain fixtures unchanged")
            continue
        if not isinstance(source, dict):
            raise ValueError(f"{owner}: confirmed active fixture needs a direct-light trial")
        pos = source.get("position")
        vector(pos, 3, -10000, 10000, "position")
        lo, hi = np.asarray(fixture["bounds_z_up_m"])
        if np.any(pos < lo - 0.12) or np.any(pos > hi + 0.12):
            raise ValueError(
                f"{owner}: place the source at the emitting head inside the documented bounds"
            )
        vector(source.get("color"), 3, 0, 1, "color")
        finite_number(source.get("energy"), 0.001, 100000, "energy")
        for key in ("size", "size_y"):
            finite_number(source.get(key), 0.005, max(hi - lo) + 0.24, key)
        lamp = {k: source[k] for k in ("color", "energy", "size", "position")}
        lamp.update(id="Fixture_" + owner, measured_fixture_id=owner, type="AREA")
        distribution = source.get("distribution")
        if distribution == "omni":
            lamp["type"] = "POINT"
        else:
            axis = fixture["long_axis_z_up_unsigned"]
            lamp.update(size_y=source["size_y"], rotation=[0.0, 0.0, math.atan2(axis[1], axis[0])])
            if distribution == "vertical":
                fraction = source.get("uplight_fraction")
                finite_number(fraction, 0, 1, "uplight_fraction")
                lamp["uplight_fraction"] = fraction
            elif distribution == "directed":
                direction = source.get("direction")
                vector(direction, 3, -1, 1, "direction")
                if not 0.98 <= np.linalg.norm(direction) <= 1.02:
                    raise ValueError("Specify a unit emission direction")
                x, y, z = np.asarray(direction) / np.linalg.norm(direction)
                lamp["rotation"] = [math.acos(-z), 0.0, math.atan2(-x, y)]
            else:
                raise ValueError("Specify vertical, directed or omni distribution")
        result.append(lamp)
    proposed = {lamp["measured_fixture_id"]: lamp for lamp in result}
    states = {row["id"]: row["state"] for row in rows}
    for owner, parent in shared.items():
        if parent in shared or states[parent] != "on":
            raise ValueError(
                f"{owner}: shared_source_with must reference the primary active fixture"
            )
        lo, hi = np.asarray(by_id[owner]["bounds_z_up_m"])
        positions = (
            [proposed[parent]["position"]]
            if parent in proposed
            else by_id[parent].get("matched_positions", [])
        )
        if not any(
            np.all(np.asarray(p) >= lo - 0.12) and np.all(np.asarray(p) <= hi + 0.12)
            for p in positions
        ):
            raise ValueError(f"{owner}: shared source is outside its documented aperture")
    for i, lamp in enumerate(result):
        for other in result[:i]:
            if np.linalg.norm(np.subtract(lamp["position"], other["position"])) < 0.05:
                raise ValueError(
                    "Two sources occupy the same aperture. For one physical fixture use shared_source_with."
                )
    return result


async def review_initial_fixtures(
    directory, measurements, evidence, fit, current, args, check_budget
):
    from utils.store_artifacts import read_json as read

    from .review_appearance_edit import AppearanceResponseError, request_decision
    from .review_scene_appearance import compose_scene_review

    regions = evidence.get("unlisted", {})
    candidates = (measurements or {}).get("fixtures", []) + regions.get("fixtures", [])
    if not candidates:
        return None
    fixtures = [
        {
            **{
                k: f[k]
                for k in ("id", "category", "bounds_z_up_m", "size_m", "long_axis_z_up_unsigned")
            },
            "matched_lights": fixture_matches(f, current["lighting"]["lights"]),
        }
        for f in candidates
    ]
    positions = {
        lamp["name"]: np.asarray(lamp["matrix_world"])[:3, 3].tolist()
        for lamp in current["lighting"]["lights"]
        if lamp["type"] in ("POINT", "AREA", "SPOT")
    }
    for fixture in fixtures:
        fixture["matched_positions"] = [positions[name] for name in fixture["matched_lights"]]
    photos = [{k: r[k] for k in ("id", "frame_id")} for r in evidence["fixtures"]]
    frames = [v["frame_id"] for v in fit]
    images = compose_scene_review(fit, current["views"], directory) + evidence["images"]
    context = {
        "fit_frames": frames,
        "subsequent_crops_in_order": list(photos),
        "fixtures": fixtures,
    }
    if regions.get("fixtures"):
        photos.extend(regions["observations"])
        images.extend(regions["images"])
        context["photo_region_frames"] = regions["observations"]
    for fixture in fixtures:
        own_frames = {r["frame_id"] for r in photos if r["id"] == fixture["id"]}
        fixture["allowed_frames"] = sorted(set(frames) | own_frames)
        if fixture["category"] == "unlisted_bright_region":
            fixture["boxed_frame_ids"] = sorted(own_frames)
    for attempt in range(3):
        job = directory if attempt == 0 else directory / f"correction_{attempt}"
        decision = None
        try:
            if (job / "decision.json").is_file():
                decision = read(job / "decision.json")
            else:
                check_budget()
                decision = await request_decision(
                    job, context, images, args, "fixture_initialization"
                )
            lights = fixture_light_operations(decision, fixtures, frames, photos)
        except (ValueError, TypeError, AppearanceResponseError) as exc:
            write(job / "validation_error.json", {"error": str(exc)})
            if attempt == 2:
                # Keep unverified fixtures available for review without creating lights from a
                # failed inventory.
                audit = {
                    "fixtures": [
                        {"id": f["id"], "state": "uncertain", "frames": [], "reason": str(exc)}
                        for f in fixtures
                    ],
                    "new_lights": [],
                    "fit_frames": frames,
                    "review_error": str(exc),
                }
                write(directory / "fixture_initialization.json", audit)
                return audit
            context.update(previous_decision=decision, validation_error=str(exc))
        else:
            audit = {"fixtures": decision["fixtures"], "new_lights": lights, "fit_frames": frames}
            write(directory / "fixture_initialization.json", audit)
            return audit


def initialize_scene_lighting(fit, current, surfaces, directory, pilot, fixture_audit=None):
    directory = Path(directory)
    paths = {r["frame_id"]: r["render"] for r in current["views"]}
    observations = [observe_fit_lighting(v, paths[v["frame_id"]]) for v in fit]
    dark = [float(np.mean(o["render_luma"] < 20)) for o in observations]
    photo = [float(np.median(o["reference_luma"])) for o in observations]
    report = {
        "fit_frames": [v["frame_id"] for v in fit],
        "underexposed_fraction": dark,
        "photo_median": photo,
    }
    reviewed = {f["id"] for f in (fixture_audit or {}).get("fixtures", [])}
    additions = (fixture_audit or {}).get("new_lights", [])
    report["fixture_audit"] = fixture_audit

    def finish(status, settings):
        # Track visible emission separately from overall exposure through trials and readback.
        lighting = current["lighting"]
        sources = lighting.get("lights", []) + settings.get("lights", [])
        emitters, diagnostics = propose_emissive_surfaces(
            surfaces, observations, sources, lighting.get("emissive_owners", [])
        )
        illumination_status = status
        if emitters:
            settings = {**settings, "emissive_surfaces": emitters}
            if status != "initialized":
                status = "initialized_emission"
        write(
            directory / "initialization.json",
            {
                **report,
                "status": status,
                "illumination_status": illumination_status,
                "settings": settings,
                "emissive_surface_evidence": diagnostics,
            },
        )
        return settings

    if sum(a >= 0.75 and b >= 55 for a, b in zip(dark, photo)) <= len(fit) / 2:
        return (
            finish("initialized_missing_fixtures", {"lights": additions})
            if additions
            else finish("already_visible", {})
        )
    existing = [r for r in current["lighting"].get("lights", []) if r["energy"] > 0]
    if existing:
        lights = [
            {"existing_name": r["name"], "type": r["type"], "energy": r["energy"]} for r in existing
        ]
        scales = (2.0, 4.0, 8.0)
    else:
        lights, report["source_evidence"] = propose_area_lights(
            [s for s in surfaces if s.get("owner") not in reviewed], observations
        )
        scales = (0.25, 1.0, 4.0)
    # One photo-localized lamp may also match modeled geometry. Count its power once.
    if additions and not existing:
        lights = [
            lamp
            for lamp in lights
            if all(
                np.linalg.norm(np.subtract(lamp["position"], added["position"])) > 0.30
                for added in additions
            )
        ]
    lights = lights + additions
    if not lights:
        return finish("no_observed_emitter", {})
    indices = np.linspace(0, len(fit) - 1, min(3, len(fit))).round().astype(int)
    trial_views = [fit[i] for i in indices]
    report["trials"] = []
    best = {}
    for scale in (0.0, *scales):
        settings = (
            {"lights": [{**r, "energy": r["energy"] * scale} for r in lights]} if scale else {}
        )
        trial = pilot("initialize_lighting/fit_" + str(scale), views=trial_views, lighting=settings)
        by_frame = {r["frame_id"]: r["render"] for r in trial["views"]}
        obs = [observe_fit_lighting(v, by_frame[v["frame_id"]]) for v in trial_views]
        tone = lighting_errors(obs)
        mse = sum(o["rgb_squared_error"] for o in obs) / (
            255**2 * sum(o["rgb_samples"] for o in obs)
        )
        report["trials"].append({"scale": scale, "tone_error": tone, "mse": mse})
        if not scale:
            base_mse, best_tone = mse, tone
        elif mse < base_mse and tone < best_tone - 0.25:
            best, best_tone = settings, tone
    if not best and additions:
        # An image-wide quantile can hide a missing local glow. Compare verified fixture edits
        # across the full view set.
        return finish("trial_confirmed_missing_fixtures", {"lights": additions})
    return finish("initialized" if best else "no_fit_gain", best)


def can_fit_daylight(surfaces, views, lighting):
    world = lighting.get("world") or {}
    if not (
        world.get("constant_background")
        and world["strength"] > 0
        and max(world["color_linear"][:3]) > 0
        and any(light["energy"] > 0 for light in lighting["lights"])
    ):
        return False
    exterior = {s["mesh"] for s in surfaces if source_kind(s) == "window"}
    return any(
        a["mesh"] in exterior and len(a["frames"]) >= 2
        for a in window_light_anchors(surfaces, views)
    )


def balance_lights(initial, current, stops):
    world = current["world"]
    linear = np.array(world["color_linear"][:3])
    peak = linear.max()
    rgb = linear / peak
    srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    definitions = {
        light.get("existing_name") or "AppearanceLight_" + light["id"]: light
        for light in initial.get("lights", [])
    }
    lights = []
    for lamp in current["lights"]:
        declaration = definitions.get(
            lamp["name"], {"existing_name": lamp["name"], "type": lamp["type"]}
        )
        energy = lamp["energy"]
        if not declaration.get("measured_fixture_id"):
            energy *= 2 ** (-stops / 2)
        lights.append({**declaration, "energy": energy})
    return {
        **initial,
        "lights": lights,
        "world_color": srgb.clip(0, 1).tolist(),
        "world_strength": float(np.clip(world["strength"] * peak * 2**stops, 0, 10)),
    }


def fit_structure_parameters(surfaces, observations):
    operations, evidence = [], {}
    for surface in surfaces:
        plane = surface.get("plane")
        material = surface["material"]
        if (
            not plane
            or np.prod(plane["size_m"]) < 0.45
            or not surface.get("texture_editable")
            or surface.get("texture_policy") != "preserve_maps"
            or surface.get("content_sensitive")
            or surface.get("appearance_category")
            not in ("floor", "wall", "ceiling", "structural_beam")
            or not material.get("direct_principled")
            or material.get("appearance_source") == "photo"
            or any(
                material.get(k, 0) > 0.1 or k in material.get("linked_inputs", [])
                for k in ("Transmission Weight", "Metallic", "Emission Strength")
            )
        ):
            continue
        u, v = np.array(plane["u_axis"]), np.array(plane["v_axis"])
        n = np.cross(u, v)
        w, h = plane["size_m"]
        ratios = {}
        cameras = []
        for obs in observations:
            if any(np.linalg.norm(obs["camera"] - cam) < 0.05 for cam in cameras):
                continue
            # Estimate medians from sparse in-plane samples after excluding highlights and nearly
            # black pixels.
            delta = obs["world"][::4] - plane["center"]
            valid = (
                (np.abs(np.einsum("ij,j->i", delta, n)) < 0.075)
                & (np.abs(np.einsum("ij,j->i", delta, u)) < w / 2)
                & (np.abs(np.einsum("ij,j->i", delta, v)) < h / 2)
            )
            a, b = obs["reference_luma"][::4], obs["render_luma"][::4]
            valid &= (a > 12) & (a < 238) & (b > 12) & (b < 238)
            if valid.sum() >= 32:
                ratios[obs["frame"]] = float(np.median((a[valid] + 2.0) / (b[valid] + 2.0)))
                cameras.append(obs["camera"])
        if len(ratios) < 2:
            continue
        logs = np.log(list(ratios.values()))
        median = np.median(logs)
        if np.mean(np.sign(logs) == np.sign(median)) < 0.75 or abs(median) < 0.05:
            continue
        cap = 4.0
        if "Base Color" not in material.get("linked_inputs", []):
            cap = min(cap, 1 / max(0.001, max(material.get("Base Color", [1])[:3])))
        scale = float(np.clip(np.exp(median * 2.2), 0.25, max(1.0, cap)))
        if abs(scale - 1) < 0.05:
            continue
        operations.append(
            {"kind": "parameters", "surface_id": surface["id"], "base_color_scale": scale}
        )
        evidence[surface["id"]] = ratios
    return operations, evidence


def fit_delta_e(rendered, fit_inputs):
    paths = {v["frame_id"]: v["render"] for v in rendered["views"]}
    scores = []
    for frame in fit_inputs["frames"]:
        rgba = cv2.imread(paths[frame["frame_id"]], cv2.IMREAD_UNCHANGED)
        with np.load(frame["data"], allow_pickle=False) as pair:
            valid = pair["valid"] & (rgba[..., 3] > 250)
            if not valid.any():
                raise ValueError("The structural lighting trial found no mutually valid pixels")
            reference = cv2.cvtColor(pair["rgb"].astype("f4") / 255, cv2.COLOR_RGB2Lab)
        image = cv2.cvtColor(rgba[..., :3].astype("f4") / 255, cv2.COLOR_BGR2Lab)
        scores.append(float(np.linalg.norm(reference - image, axis=2)[valid].mean()))
    return float(np.mean(scores))


def fit_room_balance(fit, surfaces, base, initial, options, pilot, directory):
    settings = base["lighting"]
    fit_inputs = options["color_response_inputs"]
    best = (fit_delta_e(base, fit_inputs), base, initial, [])
    trials = [{"trial": "baseline", "fit_delta_e": best[0], "exposure": settings["exposure"]}]
    search = {
        **options,
        "search_looks": False,
        "tone_priority": False,
        "exposure_values": [x / 2 for x in range(-8, 9)],
    }

    def evaluate(name, lighting, materials):
        nonlocal best
        result = pilot(
            "room_balance/" + name, **{**search, "lighting": lighting, "materials": materials}
        )
        score = fit_delta_e(result, fit_inputs)
        exposure = result["color_response_selection"]["exposure"]
        trials.append({"trial": name, "fit_delta_e": score, "exposure": exposure})
        if score < best[0]:
            best = (score, result, {**lighting, "exposure": exposure}, materials)

    if can_fit_daylight(surfaces, fit, settings):
        evaluate("balance_0", initial, [])
        neutral = trials[-1]["fit_delta_e"]
        evaluate("balance_3", balance_lights(initial, settings, 3), [])
        stops = 7 if trials[-1]["fit_delta_e"] < neutral else -2
        evaluate(f"balance_{stops}", balance_lights(initial, settings, stops), [])
    by_frame = {r["frame_id"]: r["render"] for r in best[1]["views"]}
    ops, evidence = fit_structure_parameters(
        surfaces, [observe_fit_lighting(v, by_frame[v["frame_id"]]) for v in fit]
    )
    frozen_lighting = best[2]
    if ops:
        lighting_score = best[0]
        for fraction in (1.0, 0.5):
            evaluate(
                f"structure_{fraction:g}",
                frozen_lighting,
                [{**op, "base_color_scale": op["base_color_scale"] ** fraction} for op in ops],
            )
            if best[0] < lighting_score:
                break
    write(
        directory / "room_balance.json",
        {
            "trials": trials,
            "structure_evidence": evidence,
            "selected": min(trials, key=lambda row: row["fit_delta_e"])["trial"],
            "fit_frames": [v["frame_id"] for v in fit],
            "lighting": best[2],
            "materials": best[3],
        },
    )
    return best[1], best[2], best[3]


def editable_color_surface(surface):
    material = surface.get("material", {})
    return bool(
        surface.get("texture_editable")
        and not surface.get("content_sensitive")
        and surface.get("texture_policy") == "preserve_maps"
        and surface.get("plane")
        and material.get("Base Color")
        and not material.get("has_native_emission")
        and material.get("appearance_source") != "photo"
        and "Base Color" not in material.get("linked_inputs", ())
    )


def surface_color_samples(views, surfaces, probe):
    samples = []
    cameras = []
    transmissive = np.array([s["material"].get("Transmission Weight", 0) > 0.3 for s in surfaces])
    for v in views:
        pose = np.array(v["camera_to_world_cv_source_z_up"])
        if any(np.linalg.norm(pose[:3, 3] - cam) < 0.05 for cam in cameras):
            continue
        cameras.append(pose[:3, 3])
        with np.load(probe / f"hits_{v['frame_id']}.npz", allow_pickle=False) as hit:
            tags, z = hit["tags"], hit["depth"]
        size = tags.shape[::-1]
        photo = cv2.resize(cv2.imread(v["image"]), size, interpolation=cv2.INTER_AREA)[..., ::-1]
        depth = (
            cv2.resize(cv2.imread(v["depth"], -1), size, interpolation=cv2.INTER_NEAREST).astype(
                "f4"
            )
            / 1000
        )
        valid = (
            (tags >= 0)
            & (depth > 0)
            & ((np.abs(depth - z) <= 0.10) | (transmissive[tags.clip(0)] & (depth >= z - 0.10)))
        )
        if v.get("mask"):
            valid &= (
                cv2.resize(
                    cv2.imread(v["mask"], 0).astype("f4"), size, interpolation=cv2.INTER_AREA
                )
                >= 255 - 1e-4
            )
        # Erode the label boundary so adjacent dark objects do not bias narrow frames.
        kernel = np.ones((3, 3), np.uint8)
        labels = tags.astype("f4")
        valid &= (cv2.erode(labels, kernel) == labels) & (cv2.dilate(labels, kernel) == labels)
        by_surface = {}
        for idx in np.unique(tags[valid]):
            pixels = np.flatnonzero(valid & (tags == idx))
            if len(pixels) >= 12:
                by_surface[int(idx)] = pixels
        samples.append({"frame": v["frame_id"], "photo": photo, "pixels": by_surface})
    return samples


def measure_surface_colors(samples, rendered):
    paths = {v["frame_id"]: v["render"] for v in rendered["views"]}
    rows = {}
    for sample in samples:
        frame, photo = sample["frame"], sample["photo"]
        image = cv2.resize(
            cv2.imread(paths[frame], -1), photo.shape[:2][::-1], interpolation=cv2.INTER_AREA
        )
        rgb = image[..., 2::-1]
        lab = [
            cv2.cvtColor(im.astype("f4") / 255, cv2.COLOR_RGB2Lab).reshape(-1, 3)
            for im in (photo, rgb)
        ]
        for idx, pixels in sample["pixels"].items():
            pixels = pixels[image[..., 3].ravel()[pixels] > 250]
            if len(pixels) < 12:
                continue
            diff = lab[0][pixels] - lab[1][pixels]
            rows.setdefault(idx, {})[frame] = {
                "pixels": len(pixels),
                "photo": np.median(photo.reshape(-1, 3)[pixels], axis=0).tolist(),
                "render": np.median(rgb.reshape(-1, 3)[pixels], axis=0).tolist(),
                "residual": np.median(diff, axis=0).tolist(),
                "delta_e": float(np.linalg.norm(diff, axis=1).mean()),
            }
    return rows


def propose_surface_colors(surfaces, rows):
    proposed = []
    for idx, evidence in rows.items():
        if len(evidence) < 2:
            continue
        material = surfaces[idx]["material"]
        values = list(evidence.values())
        residuals = np.array([v["residual"] for v in values])
        median = np.median(residuals, axis=0)
        direction = median[1:]
        chroma = np.linalg.norm(direction)
        support = np.mean((residuals[:, 1:] @ direction) / max(chroma, 0.001) > 2)
        transmission = material.get("Transmission Weight", 0)
        leak = (
            transmission > 0.3
            and "Transmission Weight" not in material.get("linked_inputs", [])
            and median[0] < -15
            and np.mean(residuals[:, 0] < -10) >= 0.75
        )
        if not leak and (chroma < 4 or support < 0.75):
            continue
        photo = np.array([v["photo"] for v in values])
        observed = np.array([v["render"] for v in values])
        ratio = np.median(np.log((photo + 5) / (observed + 5)), axis=0)
        color = np.array(material["Base Color"][:3])
        target = np.clip(
            np.maximum(color, 0.008) * np.exp(np.clip(3 * ratio, -3.7, 2.1)), 0.001, 0.97
        )
        priority = max(chroma, -median[0] if leak else 0) * np.log1p(
            min(600, np.median([v["pixels"] for v in values]))
        )
        proposed.append(
            (
                float(priority),
                idx,
                color,
                target,
                transmission * np.exp(min(0, 3 * ratio.mean())) if leak else None,
            )
        )
    counts = Counter()
    choices = {}
    for rank, idx, color, target, transmission in sorted(proposed, key=lambda r: -r[0]):
        s = surfaces[idx]
        if counts[s["owner"]] >= 6:
            continue
        counts[s["owner"]] += 1
        choices[idx] = {}
        for strength in (0.5, 1.0):
            linear = (1 - strength) * color + strength * target
            srgb = np.where(
                linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
            )
            op = {"kind": "parameters", "surface_id": s["id"], "color": srgb.clip(0, 1).tolist()}
            if transmission is not None:
                op["transmission"] = (1 - strength) * s["material"][
                    "Transmission Weight"
                ] + strength * transmission
            choices[idx][strength] = op
        if len(choices) == 32:
            break
    return choices


def supported_color_gain(original, candidate):
    if set(original) != set(candidate) or len(original) < 2:
        return 0.0
    gains = np.array([v["delta_e"] - candidate[f]["delta_e"] for f, v in original.items()])
    return (
        float(np.mean(gains)) if np.count_nonzero(gains > 0.5) >= 2 and gains.min() >= -2 else 0.0
    )


def fit_surface_colors(
    working_request,
    pilot,
    fit,
    surfaces,
    base,
    lighting,
    prior,
    fit_inputs,
    job,
    blender,
    render_device="CPU",
):

    directory = job / "surface_colors"
    directory.mkdir(parents=True, exist_ok=True)
    eligible = [s for s in surfaces if editable_color_surface(s)]
    if not eligible:
        write(
            directory / "selection.json",
            {"reason": "No planar surface supports a direct base-color edit", "selected": []},
        )
        return []
    probe = directory / "probe"
    summary = run_blender(
        {
            **working_request,
            "lighting": lighting,
            "materials": prior,
            "summarize": True,
            "multiview_probe": {
                "ids": [s["id"] for s in eligible],
                "views": fit,
                "directory": str(probe),
            },
        },
        probe,
        blender,
        render_device=render_device,
    )
    by_id = {s["id"]: s["material"] for s in summary["surfaces"]}
    eligible = [{**s, "material": by_id[s["id"]]} for s in eligible]
    samples = surface_color_samples(fit, eligible, probe)
    original = measure_surface_colors(samples, base)
    observable = {
        idx: row for idx, row in original.items() if editable_color_surface(eligible[idx])
    }
    choices = propose_surface_colors(eligible, observable)
    records = {s["id"]: observable[i] for i, s in enumerate(eligible) if i in observable}
    write(directory / "evidence.json", records)

    def render(name, ops):
        return pilot("surface_colors/" + name, lighting=lighting, materials=prior + ops)

    scores = {}
    for strength in (0.5, 1.0) if choices else ():
        trial = render(f"fit_{strength:g}", [ops[strength] for ops in choices.values()])
        scores[strength] = measure_surface_colors(samples, trial)
    selected = {}
    for idx, ops in choices.items():
        gain, strength = max(
            (supported_color_gain(original[idx], scores[k].get(idx, {})), k) for k in ops
        )
        if gain > 0.5:
            selected[idx] = ops[strength]
    start = fit_delta_e(base, fit_inputs)
    attempts = []

    def verify(name, group):
        trial = render(name, list(group.values()))
        measured = measure_surface_colors(samples, trial)
        gains = {i: supported_color_gain(original[i], measured.get(i, {})) for i in group}
        score = fit_delta_e(trial, fit_inputs)
        attempts.append(
            {
                "trial": name,
                "fit_delta_e": score,
                "local_gains": {eligible[i]["id"]: g for i, g in gains.items()},
            }
        )
        return score, gains

    retained = {}
    gains = {}
    # Remove regressing surfaces before retesting the group, since each edit can change reflections
    # elsewhere.
    for attempt in range(2):
        if not selected:
            break
        end, gains = verify(f"combined_{attempt}", selected)
        kept = {i: op for i, op in selected.items() if gains[i] > 0.5}
        if len(kept) == len(selected):
            if end <= start + 0.10:
                retained = kept
            break
        selected = kept
    if selected and not retained:
        # If the combined trial fails, test transmission, base color and the strongest multiview
        # subset separately. Adopt only a rendered group.
        opaque = {i: op for i, op in selected.items() if "transmission" not in op}
        peak = max((gains[i] for i in opaque), default=0)
        groups = {
            "strong_color": {i: op for i, op in opaque.items() if gains[i] >= 0.5 * peak},
            "transmission": {i: op for i, op in selected.items() if i not in opaque},
            "ordinary": opaque,
        }
        seen = {frozenset(row["local_gains"]) for row in attempts}
        best = float("inf")
        qualified = {}
        for name, group in groups.items():
            key = frozenset(eligible[i]["id"] for i in group)
            if not key or key in seen:
                continue
            seen.add(key)
            end, local = verify("split_" + name, group)
            if end <= start + 0.10 and min(local.values()) > 0.5:
                qualified.update(group)
                if end < best:
                    best, retained = end, group
        key = frozenset(eligible[i]["id"] for i in qualified)
        if len(qualified) > len(retained) and key not in seen:
            end, local = verify("split_combined", qualified)
            if end <= min(best, start) + 0.10 and min(local.values()) > 0.5:
                retained = qualified
    result = list(retained.values())
    write(
        directory / "selection.json",
        {
            "fit_frames": [v["frame_id"] for v in fit],
            "fit_delta_e_before": start,
            "proposed": [eligible[idx]["id"] for idx in choices],
            "combined_checks": attempts,
            "selected": result,
        },
    )
    return result


def locate_bright_regions(view):
    photo = cv2.imread(view["image"])
    depth = cv2.imread(view["depth"], cv2.IMREAD_UNCHANGED)
    w, h = view["image_size"]
    if (
        photo is None
        or depth is None
        or photo.shape[:2] != (h, w)
        or depth.shape != (h, w)
        or depth.dtype != np.uint16
    ):
        raise ValueError(
            "Fixture localization requires matched photographs and millimetre depth maps"
        )
    valid = depth > 0
    if view.get("mask"):
        mask = cv2.imread(view["mask"], cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != depth.shape:
            raise ValueError("The fixture privacy mask and depth map have different dimensions")
        valid &= mask == 255
    ratio = min(1.0, 600 / max(w, h))
    size = (round(w * ratio), round(h * ratio))
    gray = cv2.resize(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
    allowed = cv2.resize(valid.astype("f4"), size, interpolation=cv2.INTER_AREA) > 0.9999
    pose = np.asarray(view["camera_to_world_cv_source_z_up"])
    Kinv = np.linalg.inv(view["K"])
    output = []
    for level in (245, 214):
        n, labels, boxes, _ = cv2.connectedComponentsWithStats(
            ((gray >= level) & allowed).astype("uint8")
        )
        for i in range(1, n):
            x, y, bw, bh, area = boxes[i]
            if area < 12 or area > gray.size * 0.10 or max(bw, bh) < 6 or min(bw, bh) < 2:
                continue
            ys, xs = np.where(labels[y : y + bh, x : x + bw] == i)
            step = max(1, len(xs) // 640)
            u = ((xs[::step] + x + 0.5) * w / size[0]).astype(int).clip(0, w - 1)
            v = ((ys[::step] + y + 0.5) * h / size[1]).astype(int).clip(0, h - 1)
            z = depth[v, u] * 0.001
            world = (np.column_stack((u, v, np.ones(len(u)))) @ Kinv.T * z[:, None]) @ pose[
                :3, :3
            ].T + pose[:3, 3]
            lo, hi = np.percentile(world, [5, 95], axis=0)
            center = np.median(world, axis=0)
            if (
                center[2] < pose[2, 3] - 0.35
                or max(hi - lo) < 0.035
                or max(hi - lo) > 3.5
                or hi[2] - lo[2] > 0.85
                or any(np.linalg.norm(r["center"] - center) < 0.12 for r in output)
            ):
                continue
            axis = np.linalg.eigh(np.cov(world[:, :2].T))[1][:, -1]
            xy = world[:, :2] @ np.array([axis, [-axis[1], axis[0]]]).T
            dims = np.ptp(np.percentile(xy, [5, 95], axis=0), axis=0)
            output.append(
                dict(
                    center=center,
                    lo=lo,
                    hi=hi,
                    axis=[*axis, 0.0],
                    size=[*dims, hi[2] - lo[2]],
                    box=[
                        x * w / size[0],
                        y * h / size[1],
                        (x + bw) * w / size[0],
                        (y + bh) * h / size[1],
                    ],
                    score=float(np.sqrt(area) * np.mean(gray[ys + y, xs + x]) / 255),
                    view=view,
                )
            )
    return output


def locate_unlisted_fixtures(views, measured, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    groups = []
    inputs = {}
    for view in views:
        for key in ("image", "depth", "mask"):
            if view.get(key):
                inputs[view[key]] = digest(Path(view[key]))
        for row in locate_bright_regions(view):
            center = row["center"]
            if any(
                np.all(center >= np.array(f["bounds_z_up_m"][0]) - 0.15)
                and np.all(center <= np.array(f["bounds_z_up_m"][1]) + 0.15)
                for f in measured
            ):
                continue
            distances = [np.linalg.norm(g[0]["center"] - center) for g in groups]
            if distances and min(distances) <= 0.25:
                groups[int(np.argmin(distances))].append(row)
            else:
                groups.append([row])
    candidates = []
    for group in groups:
        selected = []
        for row in sorted(group, key=lambda r: -r["score"]):
            camera = np.asarray(row["view"]["camera_to_world_cv_source_z_up"])[:3, 3]
            if all(
                np.linalg.norm(
                    camera - np.asarray(r["view"]["camera_to_world_cv_source_z_up"])[:3, 3]
                )
                >= 0.12
                for r in selected
            ):
                selected.append(row)
            if len(selected) == 3:
                break
        if len(selected) >= 2:
            candidates.append((selected[1]["score"] * np.sqrt(len(selected)), selected))
    fixtures, crops, images = [], [], []
    ranked = sorted(candidates, key=lambda c: -c[0])[:24]
    for number, (_, selected) in enumerate(ranked):
        owner = f"PhotoRegion{number:02d}"
        best = selected[0]
        lo = np.min([r["lo"] for r in selected], axis=0)
        hi = np.max([r["hi"] for r in selected], axis=0)
        fixtures.append(
            dict(
                id=owner,
                category="unlisted_bright_region",
                bounds_z_up_m=[lo.tolist(), hi.tolist()],
                size_m=best["size"],
                long_axis_z_up_unsigned=best["axis"],
            )
        )
        sheet = Image.new("RGB", (320 * len(selected), 244), "white")
        for i, r in enumerate(selected):
            v = r["view"]
            with Image.open(v["image"]) as im:
                im = im.convert("RGB")
                if v.get("mask"):
                    with Image.open(v["mask"]) as mask:
                        im.paste(
                            (96, 96, 96),
                            mask=mask.convert("L").point(lambda x: 255 if x < 255 else 0),
                        )
                x, y, X, Y = r["box"]
                center = np.array([(x + X) / 2, (y + Y) / 2])
                radius = max(100.0, max(X - x, Y - y) * 1.10)
                bounds = [
                    max(0, int(center[0] - radius)),
                    max(0, int(center[1] - radius)),
                    min(im.width, int(center[0] + radius)),
                    min(im.height, int(center[1] + radius)),
                ]
                crop = im.crop(bounds)
                ImageDraw.Draw(crop).rectangle(
                    [x - bounds[0], y - bounds[1], X - bounds[0], Y - bounds[1]],
                    outline="#37ccff",
                    width=2,
                )
                crop.thumbnail((320, 220))
            sheet.paste(crop, (320 * i, 24))
            ImageDraw.Draw(sheet).text(
                (320 * i + 3, 3), f"{owner} | frame {v['frame_id']}", fill="black"
            )
            crops.append({"id": owner, "frame_id": v["frame_id"]})
        if number % 4 == 0:
            page = Image.new("RGB", (960, 244 * min(4, len(ranked) - number)), "white")
        page.paste(sheet, (0, 244 * (number % 4)))
        if number % 4 == 3 or number + 1 == len(ranked):
            file = directory / f"candidates_{number // 4 + 1:02d}.jpg"
            page.save(file, quality=91)
            inputs[str(file)] = digest(file)
            images.append(str(file))
    report = {
        "fixtures": fixtures,
        "observations": crops,
        "images": images,
        "matched_region_count": len(candidates),
        "searched_frames": [v["frame_id"] for v in views],
    }
    write(directory / "regions.json", report)
    inputs[str(directory / "regions.json")] = digest(directory / "regions.json")
    return report, inputs


def surface_mode(surface):
    material = surface["material"]
    if (
        surface.get("texture_policy") is not None
        or not surface.get("texture_editable")
        or not surface.get("plane")
        or surface.get("content_sensitive")
        or material.get("appearance_source") in ("photo", "multiview")
        or not material.get("direct_principled")
        or any(
            material.get(k, 0) > 0.1 or k in material.get("linked_inputs", [])
            for k in ("Metallic", "Transmission Weight", "Emission Strength")
        )
    ):
        return None
    label = " ".join(
        str(x or "").lower()
        for x in (
            surface["owner"],
            surface["mesh"],
            surface.get("appearance_category"),
            material.get("name"),
        )
    )
    if any(
        word in label
        for word in (
            "glass",
            "mirror",
            "display",
            "screen",
            "glazing",
            "fixture",
            "lamp",
            "light",
            "玻璃",
            "屏幕",
        )
    ):
        return None
    if any(
        word in label
        for word in ("ceiling", "beam", "blind", "curtain", "顶面", "天花", "横梁", "窗帘")
    ):
        return "static"
    return "gain"


def sample_fit_plane(index, mode, size, hits, reference, rendered, valid):
    selected = cv2.erode(
        ((hits["tags"] == index) & valid).astype("uint8"), np.ones((3, 3), "uint8")
    ).astype(bool)
    if selected.sum() < 16:
        return None
    width, height = size
    uv = hits["uv"][selected]
    xy = np.clip(np.floor(uv * size).astype(int), 0, np.array(size) - 1)
    cells = xy[:, 1] * width + xy[:, 0]
    photo = reference[selected].astype("f4")
    signal = (
        photo
        if mode == "static"
        else np.clip(np.log((photo + 6) / (rendered[selected] + 6.0)), -0.8, 0.52)
    )
    count = np.bincount(cells, minlength=width * height)
    sums = np.stack(
        [np.bincount(cells, weights=channel, minlength=len(count)) for channel in signal.T], axis=-1
    )
    return np.where(count[:, None] > 0, sums / np.maximum(1, count[:, None]), np.nan).reshape(
        height, width, 3
    )


def fuse_surface_samples(samples, mode, response):
    if len(samples) < 2:
        return None, 0.0
    stack = np.stack(samples)
    supported = np.isfinite(stack[..., 0]).sum(axis=0) >= 2
    coverage = float(supported.mean())
    if coverage < 0.05 or supported.sum() < 8:
        return None, coverage
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        median = np.nanmedian(stack, axis=0)
    sigma = max(1.0, max(supported.shape) * (0.06 if mode == "static" else 0.035))
    density = gaussian_filter(supported.astype("f4"), sigma)
    values = gaussian_filter(np.where(supported[..., None], median, 0), (sigma, sigma, 0))
    values /= np.maximum(density[..., None], 1e-6)
    if mode == "gain":
        values = np.exp(np.clip(1.7 * values, -1.1, 0.56))
    else:
        tree, linear = response
        distances, indices = tree.query(values, k=4)
        weights = (1 + distances) ** -3
        values = (linear[indices] * weights[..., None]).sum(axis=-2) / weights.sum(axis=-1)[
            ..., None
        ]
    return np.dstack((values, supported * np.minimum(1, density * 2))).astype("f4"), coverage


def fit_surface_maps(surfaces, views, renders, probe):
    display = cv2.imread(str(probe / "response.png"))
    tree = cKDTree(display[::-1, :, ::-1].reshape(-1, 3))
    response = tree, np.load(probe / "linear.npy", allow_pickle=False)
    entries = []
    for surface in surfaces:
        sizes = np.array(surface["plane"]["size_m"])
        size = np.maximum(4, np.rint(sizes * min(24, 64 / sizes.max())).astype(int))
        entries.append({"size": size, "mode": surface_mode(surface), "samples": [], "frames": []})
    poses = []
    for view in views:
        frame = view["frame_id"]
        pose = np.array(view["camera_to_world_cv_source_z_up"])
        if any(np.allclose(pose, other, atol=1e-5) for other in poses):
            continue
        poses.append(pose)
        with np.load(probe / f"hits_{frame}.npz", allow_pickle=False) as data:
            hits = dict(data)
        size = hits["tags"].shape[::-1]
        original = cv2.imread(view["image"])
        depth = cv2.imread(view["depth"], cv2.IMREAD_UNCHANGED)
        rendered = cv2.imread(renders[frame], cv2.IMREAD_UNCHANGED)
        if (
            original is None
            or original.shape[:2][::-1] != tuple(view["image_size"])
            or depth is None
            or depth.dtype != np.uint16
            or depth.shape != original.shape[:2]
            or not depth.any()
            or rendered is None
            or rendered.ndim != 3
            or rendered.shape[2] != 4
        ):
            raise ValueError(f"Invalid RGB-D or paired RGBA render for fit frame {frame}")
        photo = cv2.resize(original, size, interpolation=cv2.INTER_AREA)[..., ::-1]
        rendered = cv2.resize(rendered, size, interpolation=cv2.INTER_AREA)
        rgb = rendered[..., 2::-1]
        z = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST).astype("f4") * 0.001
        valid = (
            (z > 0)
            & (np.abs(z - hits["depth"]) <= 0.1)
            & (rendered[..., 3] > 250)
            & (photo.min(2) > 8)
            & (photo.max(2) < 250)
            & (rgb.min(2) > 6)
        )
        if view.get("mask"):
            mask = cv2.imread(view["mask"], cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != depth.shape:
                raise ValueError(f"Invalid privacy mask for fit frame {frame}")
            valid &= cv2.resize(mask.astype("f4"), size, interpolation=cv2.INTER_AREA) >= 255 - 1e-4
        for i in np.unique(hits["tags"][valid]):
            if i < 0:
                continue
            entry = entries[i]
            sample = sample_fit_plane(i, entry["mode"], entry["size"], hits, photo, rgb, valid)
            if sample is not None:
                entry["samples"].append(sample)
                entry["frames"].append(frame)
    operations, coverage = [], {}
    for i, (surface, entry) in enumerate(zip(surfaces, entries)):
        atlas, fraction = fuse_surface_samples(entry["samples"], entry["mode"], response)
        coverage[surface["id"]] = {
            "frames": entry["frames"],
            "coverage": fraction,
            "result": "fitted" if atlas is not None else "insufficient_multiview_support",
        }
        if atlas is not None:
            path = probe / f"surface_{i:04d}.npy"
            np.save(path, atlas)
            operations.append(
                {
                    "kind": "multiview",
                    "surface_id": surface["id"],
                    "mode": entry["mode"],
                    "map": str(path),
                    "map_sha256": digest(path),
                }
            )
    return operations, coverage


def score_fit_surfaces(surfaces, views, trials, probe):
    renders = {w: {r["frame_id"]: r["render"] for r in rows} for w, rows in trials.items()}
    sums = {s["id"]: {w: 0.0 for w in trials} for s in surfaces}
    counts = {s["id"]: 0 for s in surfaces}
    for view in views:
        frame = view["frame_id"]
        with np.load(probe / f"hits_{frame}.npz", allow_pickle=False) as hit:
            tags, depth = hit["tags"], hit["depth"]
        size = tags.shape[::-1]
        photo = (
            cv2.resize(cv2.imread(view["image"]), size, interpolation=cv2.INTER_AREA).astype("f4")
            / 255
        )
        z = (
            cv2.resize(cv2.imread(view["depth"], -1), size, interpolation=cv2.INTER_NEAREST).astype(
                "f4"
            )
            / 1000
        )
        valid = (z > 0) & (np.abs(z - depth) <= 0.1)
        if view.get("mask"):
            valid &= (
                cv2.resize(
                    cv2.imread(view["mask"], 0).astype("f4"), size, interpolation=cv2.INTER_AREA
                )
                >= 255 - 1e-4
            )
        errors = {}
        for weight, paths in renders.items():
            image = cv2.resize(cv2.imread(paths[frame], -1), size, interpolation=cv2.INTER_AREA)
            valid &= image[..., 3] > 250
            errors[weight] = np.square(photo - image[..., :3].astype("f4") / 255).mean(axis=2)
        for idx in np.unique(tags[valid]):
            if idx < 0:
                continue
            mask = cv2.erode(
                ((tags == idx) & valid).astype("uint8"), np.ones((3, 3), "uint8")
            ).astype(bool)
            pixels = int(mask.sum())
            if pixels < 16:
                continue
            sid = surfaces[idx]["id"]
            counts[sid] += pixels
            for w, err in errors.items():
                sums[sid][w] += float(err[mask].sum(dtype="f8"))
    return {
        sid: {"pixels": counts[sid], "mse": {w: score / counts[sid] for w, score in values.items()}}
        for sid, values in sums.items()
        if counts[sid]
    }


def target_mse(metrics, owner, frames):
    rows = [metrics["targets"].get(owner, {}).get(str(f)) for f in frames]
    rows = [row for row in rows if row and row["pixels"]]
    count = sum(row["pixels"] for row in rows)
    total = sum(row["pixels"] * row["mse"] for row in rows)
    return (total / count, total) if count else (None, 0.0)


def rank_residuals(metrics, targets, frames, limit):
    scored = [(target_mse(metrics, owner, frames), owner) for owner in targets]
    return [
        owner
        for (mse, mass), owner in sorted(scored, key=lambda x: (-x[0][1], x[1]))
        if mse is not None and mse > (6 / 255) ** 2
    ][:limit]


def write_holdout_comparisons(views, held, baseline, candidate, job, *, shared_views=False):
    import html

    from PIL import Image, ImageDraw

    sources = [
        {r["frame_id"]: r["render"] for r in report["views"]} for report in (baseline, candidate)
    ]
    items = []
    for view in views:
        frame = view["frame_id"]
        if frame not in held:
            continue
        board = Image.new("RGB", (1080, 386), "white")
        draw = ImageDraw.Draw(board)
        for col, path in enumerate((view["image"], sources[0][frame], sources[1][frame])):
            with Image.open(path) as original:
                thumb = original.convert("RGB")
            if not col and view.get("mask"):
                with Image.open(view["mask"]) as mask:
                    thumb.paste(
                        (96, 96, 96), mask=mask.convert("L").point(lambda v: 255 if v < 255 else 0)
                    )
            thumb.thumbnail((360, 360), Image.Resampling.LANCZOS)
            board.paste(thumb, (col * 360, 24))
            draw.text((col * 360 + 4, 4), ("Photo", "Before", "Candidate")[col], fill="black")
        name = f"view_{frame}.jpg" if shared_views else f"holdout_{frame}.jpg"
        label = "Comparison frame" if shared_views else "Holdout frame"
        board.save(job / name, quality=90)
        items.append(
            f'<p>{label} {html.escape(str(frame))}</p><img style="max-width:100%" src="{name}">'
        )
    (job / "comparison.html").write_text(
        '<meta charset="utf-8"><h1>Observation / Baseline / Frozen candidate</h1>' + "".join(items)
    )


def run_multiview_calibration(
    working, root, job, inventory, selected, targets, args, fixture_audit=None
):
    """Fit one calibration candidate for the subsequent independent visual comparison."""
    started = time.monotonic()
    frames, held = selected["fit_frames"], selected["holdout_frames"]
    shared = selected.get("shared_views", False)
    if shared and (held or len(frames) < 2 or frames != [v["frame_id"] for v in selected["views"]]):
        raise ValueError("Shared comparison cameras must cover every selected view")
    if not shared and (not frames or not held or set(frames) & set(held)):
        raise ValueError("Multiview calibration requires disjoint fit and holdout frames")
    views = selected["views"]
    fit = [v for v in views if v["frame_id"] in frames]
    if any(
        np.allclose(
            a["camera_to_world_cv_source_z_up"], b["camera_to_world_cv_source_z_up"], atol=1e-5
        )
        for a in fit
        for b in views
        if b["frame_id"] in held
    ):
        raise ValueError(
            "Fit and holdout frames share a pose and cannot provide independent validation"
        )
    surfaces = inventory["surfaces"]
    common = {
        "blend": str(working),
        "geometry": inventory["geometry"],
        "surfaces_file": str(root / "inventory.json"),
    }
    quality = {
        "samples": min(12, args.appearance_samples),
        "max_size": min(420, args.appearance_max_size),
    }

    def pilot(name, **request):
        directory = job / name
        return run_blender(
            {**common, **quality, "views": fit, "render_dir": str(directory), **request},
            directory,
            args.blender,
            render_device=args.appearance_render_device,
        )

    initial_lighting = initialize_scene_lighting(
        fit,
        read(root / "current/result.json"),
        surfaces,
        job / "initialize_lighting",
        pilot,
        fixture_audit,
    )
    options = {"lighting": initial_lighting} if initial_lighting else {}
    if args.appearance_auto_color_response or args.appearance_auto_exposure:
        original_ev = read(root / "current/result.json")["lighting"]["exposure"]
        options = {
            **options,
            "color_response_inputs": prepare_fit_color_inputs(
                fit, frames, quality["max_size"], job / "color_inputs"
            ),
            "search_looks": args.appearance_auto_color_response,
            "tone_priority": True,
        }
        if args.appearance_auto_exposure:
            options["exposure_values"] = sorted(
                {min(4.0, max(-4.0, original_ev + x)) for x in (-1.0, -0.5, 0.0, 0.5, 1.0)}
            )
    if not options and quality == {
        "samples": args.appearance_samples,
        "max_size": args.appearance_max_size,
    }:
        base = read(root / "current/result.json")
    else:
        base = pilot("fit_baseline", **options)
    selection = base.get("color_response_selection", {})
    lighting = dict(initial_lighting)
    if selection and (selection["look"], selection["exposure"]) != (
        selection["reference_look"],
        selection["reference_exposure"],
    ):
        lighting.update({k: selection[k] for k in ("look", "exposure")})
    structural = []
    if args.appearance_auto_exposure and len(fit) >= 2:
        base, lighting, structural = fit_room_balance(
            fit, [s for s in surfaces if s["owner"] in targets], base, lighting, options, pilot, job
        )
    local_colors = []
    if len(fit) >= 2:
        color_inputs = options.get("color_response_inputs") or prepare_fit_color_inputs(
            fit, frames, quality["max_size"], job / "color_inputs"
        )
        local_colors = fit_surface_colors(
            common,
            pilot,
            fit,
            surfaces,
            base,
            lighting,
            structural,
            color_inputs,
            job,
            args.blender,
            render_device=args.appearance_render_device,
        )
    parameters = structural + local_colors
    provisional = [s for s in surfaces if s["owner"] in targets and surface_mode(s)]
    ops, coverage = [], {}
    if provisional and len(fit) >= 2:
        probe = job / "probe"
        run_blender(
            {
                **common,
                "lighting": lighting,
                "materials": parameters,
                "multiview_probe": {
                    "ids": [s["id"] for s in provisional],
                    "views": fit,
                    "directory": str(probe),
                },
            },
            probe,
            args.blender,
            render_device=args.appearance_render_device,
        )
        ops, coverage = fit_surface_maps(
            provisional, fit, {r["frame_id"]: r["render"] for r in base["views"]}, probe
        )
    owners = {s["id"]: s["owner"] for s in provisional}
    trials = {0.0: base["views"]}
    stats = {0.0: measure_appearance(fit, base["views"], [], job / "fit_baseline")}
    for weight in (0.5, 1.0) if ops else ():
        name = f"fit_{weight:g}"
        trial = pilot(
            name, lighting=lighting, materials=parameters + [dict(op, weight=weight) for op in ops]
        )
        trials[weight] = trial["views"]
        stats[weight] = measure_appearance(fit, trial["views"], [], job / name)
    scores = score_fit_surfaces(provisional, fit, trials, probe) if ops else {}
    weights = {}
    for op in ops:
        sid = op["surface_id"]
        if sid in scores:
            mse = scores[sid]["mse"]
            weights[sid] = min(mse, key=lambda w: (mse[w], w))
    chosen = [
        dict(op, weight=weights[op["surface_id"]]) for op in ops if weights.get(op["surface_id"])
    ]
    combined_gain = None
    if chosen:
        if len(chosen) == len(ops) and len(set(op["weight"] for op in chosen)) == 1:
            metrics = stats[chosen[0]["weight"]]
        else:
            mixed = pilot("fit_combined", lighting=lighting, materials=parameters + chosen)
            metrics = measure_appearance(fit, mixed["views"], [], job / "fit_combined")
        combined_gain = (
            summarize_psnr(metrics, frames)["psnr_db"]
            - summarize_psnr(stats[0.0], frames)["psnr_db"]
        )
        if combined_gain <= 1e-4:
            chosen = []
    write(
        job / "selection.json",
        {
            "fit_frames": frames,
            "holdout_frames": held,
            "shared_views": shared,
            "lighting": lighting,
            "surface_support": coverage,
            "unobserved_or_ineligible": sorted(
                set(targets) - {owners[op["surface_id"]] for op in ops}
            ),
            "fit_seconds": round(time.monotonic() - started, 2),
            "eligible_planes": len(provisional),
            "weights_by_surface": weights,
            "fit_surface_scores": scores,
            "combined_fit_gain_db": combined_gain,
            "operations": chosen,
            "structural_parameters": structural,
            "local_color_parameters": local_colors,
            "pilot_quality": quality,
        },
    )
    before = read(root / "current/metrics.json")

    def residuals(metrics):
        return rank_residuals(metrics, targets, frames, args.appearance_residual_targets)

    if not chosen and not lighting and not parameters:
        reason = "The fit selected no effective edit"
        write(job / "gate.json", {"changed": False, "reason": reason})
        return {"task": {"status": "kept", "reason": reason}, "residual_targets": residuals(before)}
    directory = job / "candidate"
    candidate = directory / "candidate.blend"
    after = run_blender(
        {
            **common,
            "lighting": lighting,
            "materials": parameters + chosen,
            "views": views,
            "save_blend": str(candidate),
            "samples": args.appearance_samples,
            "max_size": args.appearance_max_size,
            "render_dir": str(directory),
        },
        directory,
        args.blender,
        render_device=args.appearance_render_device,
    )
    reopened = run_blender(
        {**common, "blend": str(candidate), "verify_multiview_maps": chosen},
        job / "readback",
        args.blender,
        render_device=args.appearance_render_device,
    )
    if any(
        reopened["render_settings"][k] != after["render_settings"][k] for k in ("look", "exposure")
    ):
        raise ValueError("The reopened candidate color response differs from the frozen settings")
    if initial_lighting.get("emissive_surfaces"):
        if reopened["lighting"].get("emissive_owners") != after["lighting"].get("emissive_owners"):
            raise ValueError("The reopened fixture emission differs from the calibrated material")
        write(
            job / "initialize_lighting/emission_faces.json",
            after.get("initialized_emission_faces", {}),
        )
    if lighting and any(
        reopened["lighting"].get(key) != after["lighting"].get(key) for key in ("lights", "world")
    ):
        raise ValueError(
            "The saved environment lighting, fixture position or energy differs from calibration"
        )
    metrics = measure_appearance(views, after["views"], surfaces, directory)
    gate = compare_appearance(
        before, metrics, targets, frames, held, require_improvement=True, shared_views=shared
    )
    write_holdout_comparisons(
        views,
        frames if shared else held,
        read(root / "current/result.json"),
        after,
        job,
        shared_views=shared,
    )
    gate.update(
        holdout_frames=held, seconds_including_validation=round(time.monotonic() - started, 2)
    )
    write(job / "gate.json", gate)
    # The shared-view judge evaluates the calibration candidate after numerical scoring.
    task = {
        "status": "accepted" if gate["accepted"] else "provisional",
        "candidate_selected": True,
        "quality_accepted": gate["accepted"],
        "selection_policy": args.appearance_search_policy,
        "candidate_blend": str(candidate.relative_to(root)),
        "candidate_sha256": digest(candidate),
    }
    return {
        "task": task,
        "after": after,
        "candidate": candidate,
        "metrics": metrics,
        "residual_targets": residuals(metrics),
    }

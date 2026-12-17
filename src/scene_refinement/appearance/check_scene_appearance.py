"""Score whole-room appearance and individual visible surfaces at matched camera poses."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image, ImageDraw

from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_json as write

from .prepare_appearance_inputs import project_visible_bounds


def target_rectangle(surfaces, view):
    bounds = np.array([s["bounds"] for s in surfaces])
    low, high = bounds[:, 0].min(0), bounds[:, 1].max(0)
    return project_visible_bounds([low, high], view)


def psnr_from_mse(mse):
    return min(120.0, -10 * math.log10(max(float(mse), 1e-12)))


def summarize_psnr(metrics, frames):
    rows = [metrics.get("frames", {}).get(str(frame)) for frame in frames]
    rows = [row for row in rows if row and "mse" in row and row["pixels"] > 0]
    if not rows:
        return None
    pixels = sum(row["pixels"] for row in rows)
    mse = sum(row["mse"] * row["pixels"] for row in rows) / pixels
    return {"mse": mse, "psnr_db": psnr_from_mse(mse), "pixels": pixels, "frames": len(rows)}


def reconstruct_observed_world(depth, view):
    height, width = depth.shape
    source_width, source_height = view["image_size"]
    columns, rows = np.meshgrid(
        (np.arange(width) + 0.5) * source_width / width - 0.5,
        (np.arange(height) + 0.5) * source_height / height - 0.5,
    )
    rays = (
        np.stack((columns, rows, np.ones_like(columns)), axis=-1)
        @ np.linalg.inv(np.asarray(view["K"])).T
    )
    camera = rays * (depth.astype(np.float32) / 1000)[..., None]
    pose = np.asarray(view["camera_to_world_cv_source_z_up"])
    return camera @ pose[:3, :3].T + pose[:3, 3]


def locate_comparison_region(surfaces, view):
    projected = target_rectangle(surfaces, view)
    if projected is None or not view.get("depth"):
        return projected, "projected_bounds" if projected else "outside_frame"
    depth = cv2.imread(view["depth"], cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError("Object comparison requires valid uint16 depth for the same frame")
    scale = min(1.0, 360 / max(depth.shape))
    h, w = [max(1, round(size * scale)) for size in depth.shape]
    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    x0, y0, x1, y1 = [round(value * size) for value, size in zip(projected, (w, h, w, h))]
    points = reconstruct_observed_world(depth, view)[y0:y1, x0:x1]
    valid = depth[y0:y1, x0:x1] > 0
    if view.get("mask"):
        mask = cv2.imread(view["mask"], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("Missing privacy mask for the object comparison frame")
        valid &= cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)[y0:y1, x0:x1] == 255
    bounds = np.asarray([s["bounds"] for s in surfaces])
    low, high = bounds[:, 0].min(0) - 0.1, bounds[:, 1].max(0) + 0.1
    ys, xs = np.nonzero(valid & (points >= low).all(axis=2) & (points <= high).all(axis=2))
    if len(xs) < 16:
        return projected, "projected_bounds"
    left, right = np.quantile(xs, [0.01, 0.99])
    top, bottom = np.quantile(ys, [0.01, 0.99])
    pad_x, pad_y = max(2.0, (right - left) * 0.05), max(2.0, (bottom - top) * 0.05)
    return [
        max(projected[0], (x0 + left - pad_x) / w),
        max(projected[1], (y0 + top - pad_y) / h),
        min(projected[2], (x0 + right + 1 + pad_x) / w),
        min(projected[3], (y0 + bottom + 1 + pad_y) / h),
    ], "observed_depth"


def measure_appearance(views, rendered, surfaces, directory):
    by_frame = {row["frame_id"]: row for row in rendered}
    result = {
        "metric_version": 5,
        "psnr_convention": "sRGB RGB, MAX=1, same calibrated view, valid depth and render alpha; identical capped at 120dB",
        "frames": {},
        "targets": {},
        "limitations": "RGB and edge errors inside projected bounds measure image regression only.",
    }
    for view in views:
        frame = view["frame_id"]
        rendered_image = cv2.imread(by_frame[frame]["render"], cv2.IMREAD_UNCHANGED)
        original = cv2.imread(view["image"], cv2.IMREAD_COLOR)
        depth = cv2.imread(view["depth"], cv2.IMREAD_UNCHANGED)
        if (
            rendered_image is None
            or rendered_image.ndim != 3
            or rendered_image.shape[2] != 4
            or original is None
            or depth is None
        ):
            raise ValueError("Appearance comparison requires matching RGB-D and RGBA frames")
        h, w = rendered_image.shape[:2]
        original = cv2.resize(original, (w, h), interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = (rendered_image[..., 3] > 250) & (depth > 0)
        if view.get("mask"):
            official = cv2.imread(view["mask"], cv2.IMREAD_GRAYSCALE)
            if (
                official is None
                or official.dtype != np.uint8
                or official.shape != cv2.imread(view["image"]).shape[:2]
            ):
                raise ValueError("PSNR requires an official privacy mask of matching dimensions")
            mask &= (
                cv2.resize(official.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
                >= 1 - 1e-6
            )
        render = rendered_image[..., :3].astype(float) / 255
        reference = original.astype(float) / 255
        color = np.abs(render - reference).mean(2)
        squared = np.square(render - reference).mean(2)
        gray_a = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        gray_b = cv2.cvtColor(rendered_image[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        edge_error = (
            sum(
                np.abs(
                    cv2.Sobel(gray_a, cv2.CV_32F, dx, dy) - cv2.Sobel(gray_b, cv2.CV_32F, dx, dy)
                )
                for dx, dy in [(1, 0), (0, 1)]
            )
            / 2
        )
        difference = 0.8 * color + 0.2 * np.minimum(edge_error, 1)

        # Compute Lab and edges once per image and compare only valid pixels.
        render_lab = cv2.cvtColor(render.astype(np.float32), cv2.COLOR_BGR2Lab)
        photo_lab = cv2.cvtColor(reference.astype(np.float32), cv2.COLOR_BGR2Lab)
        delta_e = np.linalg.norm(render_lab - photo_lab, axis=2)
        edge_difference = np.minimum(edge_error, 1)
        close_pixels = (delta_e <= 3.0) & (edge_difference <= 0.035)

        def score(selected):
            if not selected.any():
                return None
            mse = float(squared[selected].mean())
            reference_rgb, render_rgb = reference[selected, ::-1], render[selected, ::-1]
            return {
                "error": float(difference[selected].mean()),
                "mse": mse,
                "psnr_db": psnr_from_mse(mse),
                "pixels": int(selected.sum()),
                "delta_e76": float(delta_e[selected].mean()),
                "edge_error": float(edge_difference[selected].mean()),
                "close_pixel_fraction": float(close_pixels[selected].mean()),
                "color_diagnostics": {
                    "space": "sRGB RGB 0..1",
                    "reference_mean": reference_rgb.mean(0).tolist(),
                    "render_mean": render_rgb.mean(0).tolist(),
                    "signed_mean_error": (render_rgb - reference_rgb).mean(0).tolist(),
                    "reference_std": reference_rgb.std(0).tolist(),
                    "render_std": render_rgb.std(0).tolist(),
                },
            }

        result["frames"][str(frame)] = score(mask)
        observed_world = reconstruct_observed_world(depth, view) if surfaces else None
        for owner in sorted({s["owner"] for s in surfaces if s["owner"] is not None}):
            rectangle = target_rectangle([s for s in surfaces if s["owner"] == owner], view)
            if rectangle is None:
                continue
            x0, y0, x1, y1 = [
                round(value * (w if index % 2 == 0 else h)) for index, value in enumerate(rectangle)
            ]
            selected = np.zeros_like(mask)
            owned = [s for s in surfaces if s["owner"] == owner]
            bounds = np.asarray([s["bounds"] for s in owned])
            low, high = bounds[:, 0].min(0) - 0.1, bounds[:, 1].max(0) + 0.1
            observed = observed_world[y0:y1, x0:x1]
            selected[y0:y1, x0:x1] = (
                mask[y0:y1, x0:x1]
                & np.all(observed >= low, axis=-1)
                & np.all(observed <= high, axis=-1)
            )
            value = score(selected)
            if value and value["pixels"] >= 16:
                result["targets"].setdefault(owner, {})[str(frame)] = value
    write(Path(directory) / "metrics.json", result)
    return result


def select_exposure_candidate(views, rendered, fit_frames, directory, reference_exposure):
    fit = [view for view in views if view["frame_id"] in fit_frames]
    if not fit or len(fit) != len(fit_frames):
        raise ValueError("Exposure selection requires the complete set of fit frames")
    by_frame = {row["frame_id"]: row for row in rendered}
    if set(by_frame) != {view["frame_id"] for view in views}:
        raise ValueError("An exposure candidate is missing observation frames")
    exposures = None
    for row in rendered:
        values = {round(value["exposure"], 7) for value in row.get("exposure_candidates", [])}
        if not values or exposures is not None and values != exposures:
            raise ValueError("The candidate exposure settings differ across observation frames")
        exposures = values
    trials = []
    for index, exposure in enumerate(sorted(exposures)):
        selected = [
            {
                "frame_id": row["frame_id"],
                **next(
                    value
                    for value in row["exposure_candidates"]
                    if round(value["exposure"], 7) == exposure
                ),
            }
            for row in rendered
        ]
        metrics = measure_appearance(fit, selected, [], Path(directory) / f"trial_{index:03d}")
        score = summarize_psnr(metrics, fit_frames)
        if score is None:
            raise ValueError("No valid fit pixels for exposure selection")
        trials.append({"exposure": exposure, "fit": score, "views": selected})
    best = max(
        trials,
        key=lambda trial: (trial["fit"]["psnr_db"], -abs(trial["exposure"] - reference_exposure)),
    )
    # Break near ties in favor of the current exposure to avoid reacting to quantization noise.
    tied = [trial for trial in trials if trial["fit"]["psnr_db"] >= best["fit"]["psnr_db"] - 1e-4]
    best = min(tied, key=lambda trial: abs(trial["exposure"] - reference_exposure))
    result = {
        "exposure": best["exposure"],
        "fit": best["fit"],
        "views": best["views"],
        "reference_exposure": reference_exposure,
        "trials": [
            {key: value for key, value in trial.items() if key != "views"} for trial in trials
        ],
        "policy": "One exposure is applied to all frames. Fit pixels select it in rendered color space.",
    }
    write(Path(directory) / "selection.json", result)
    return result


def compare_appearance(
    before,
    after,
    targets,
    fit_frames,
    holdout_frames,
    *,
    require_improvement=False,
    shared_views=False,
):
    if shared_views and holdout_frames:
        raise ValueError("Shared comparison views cannot include separate holdout frames")
    partitions = [("fit", fit_frames)]
    if not shared_views:
        partitions.append(("holdout", holdout_frames))
    regressions, checked = [], []
    for target in targets:
        a, b = before["targets"].get(target, {}), after["targets"].get(target, {})
        for partition, frames in partitions:
            for frame in frames:
                if str(frame) in a and str(frame) not in b:
                    regressions.append(
                        f"{target}/{partition}/{frame}: candidate lost previously comparable pixels"
                    )
            values = [
                (frame, a[str(frame)]["error"], b[str(frame)]["error"])
                for frame in frames
                if str(frame) in a and str(frame) in b
            ]
            if not values:
                regressions.append(f"{target}/{partition}: no reliable comparison pixels")
                continue
            for frame, old, new in values:
                checked.append(
                    {
                        "target": target,
                        "partition": partition,
                        "frame_id": frame,
                        "before": old,
                        "after": new,
                    }
                )
                if new > old * 1.03 + 0.006:
                    regressions.append(f"{target}/{partition}/{frame}: {old:.5f} -> {new:.5f}")
    psnr = {}
    for partition, frames in partitions:
        old, new = summarize_psnr(before, frames), summarize_psnr(after, frames)
        if old and new:
            gain = new["psnr_db"] - old["psnr_db"]
            psnr[partition] = {"before": old, "after": new, "gain_db": gain}
            if gain < -0.1:
                regressions.append(f"Full frame/{partition}: PSNR change {gain:.4f} dB")
            if require_improvement and partition == "fit" and gain <= 1e-4:
                regressions.append("Fit PSNR did not improve. Retained the previous candidate.")
    for target in targets:
        for partition, frames in partitions:
            for frame in frames:
                old = before["targets"].get(target, {}).get(str(frame))
                new = after["targets"].get(target, {}).get(str(frame))
                if (
                    old
                    and new
                    and "psnr_db" in old
                    and "psnr_db" in new
                    and new["psnr_db"] < old["psnr_db"] - 0.1
                ):
                    regressions.append(f"{target}/{partition}/{frame}: PSNR loss exceeds 0.1 dB")
                if old and new and new.get("pixels", 0) < old.get("pixels", 0):
                    regressions.append(
                        f"{target}/{partition}/{frame}: fewer valid comparison pixels"
                    )
    return {
        "accepted": bool(checked) and not regressions,
        "checks": checked,
        "regressions": regressions,
        "psnr": psnr,
        "shared_views": shared_views,
        "visual_acceptance": "needs_review",
        "threshold": "Per target and frame, error must be <= baseline * 1.03 + 0.006 and PSNR loss <= 0.1 dB. Edits must improve full-frame fit PSNR.",
    }


def compose_evidence(
    surfaces,
    views,
    rendered,
    targets,
    directory,
    *,
    metrics=None,
    evidence_frames=None,
    label=None,
    reference_order=False,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    by_frame = {row["frame_id"]: row for row in rendered}
    rows = []
    for target in targets:
        selected = [s for s in surfaces if s["owner"] == target]
        candidates = []
        for view in views:
            if metrics is not None and str(view["frame_id"]) not in metrics["targets"].get(
                target, {}
            ):
                continue
            rectangle = target_rectangle(selected, view)
            if rectangle:
                area = (rectangle[2] - rectangle[0]) * (rectangle[3] - rectangle[1])
                visibility = (
                    metrics["targets"][target][str(view["frame_id"])]["pixels"] if metrics else area
                )
                candidates.append((visibility, view, rectangle))
        ranked = (
            candidates[:4] if reference_order else sorted(candidates, key=lambda item: -item[0])[:3]
        )
        for _, view, rectangle in ranked:
            row = Image.new("RGB", (960, 280), (235, 235, 235))
            pair = []
            for path in (view["image"], by_frame[view["frame_id"]]["render"]):
                with Image.open(path) as image:
                    w, h = image.size
                    box = [
                        round(value * (w if i % 2 == 0 else h)) for i, value in enumerate(rectangle)
                    ]
                    box[2], box[3] = max(box[0] + 1, box[2]), max(box[1] + 1, box[3])
                    tile = image.convert("RGB")
                    if view.get("mask"):
                        with Image.open(view["mask"]) as valid:
                            hidden = (
                                valid.convert("L")
                                .resize(tile.size, Image.Resampling.BOX)
                                .point(lambda x: 255 if x < 255 else 0)
                            )
                        tile.paste((96, 96, 96), mask=hidden)
                    pair.append(tile.crop(box))
            # Use one display scale so a low-resolution candidate retains its visible sampling
            # limits.
            pair[0].thumbnail((470, 245))
            pair[1] = pair[1].resize(pair[0].size, Image.Resampling.LANCZOS)
            for column, crop in enumerate(pair):
                row.paste(
                    crop, (column * 480 + (480 - crop.width) // 2, 30 + (245 - crop.height) // 2)
                )
            ImageDraw.Draw(row).text(
                (8, 5),
                f"{label or target} | frame {view['frame_id']} | ORIGINAL / CURRENT",
                fill=(0, 0, 0),
            )
            rows.append(row)
            if evidence_frames is not None:
                evidence_frames.add(view["frame_id"])
    paths = []
    for offset in range(0, len(rows), 4):
        page = Image.new("RGB", (960, 280 * len(rows[offset : offset + 4])), "white")
        for index, row in enumerate(rows[offset : offset + 4]):
            page.paste(row, (0, index * 280))
        path = directory / f"evidence_{offset // 4:03d}.jpg"
        page.save(path, quality=90)
        paths.append(str(path))
    return paths


MISSING_BACKGROUND_RULE = (
    "When the evidence shows that scenery visible through an opening or transparent surface is absent "
    "from the modeled scene, exclude only the discrepancy caused by that missing background. "
    "Check other views if the cause is ambiguous. Keep assessing supported evidence on the same surface "
    "and its surroundings, including glass tint and reflections, transmission against modeled objects, "
    "blinds, frames, and daylight or shadows on indoor surfaces."
)

PRIORITY_PROMPT = """
Prioritize photographic similarity. Check the main illumination, room structure and large objects, and inspect the visible photo-content candidates even when their pixel coverage is small. After independently supported room lighting, prioritize evidenced content restoration over routine material changes. Use the labeled local crops and full-view pairs. priority_surfaces estimates visible coverage. Add priority_checks keyed by every listed owner ID with {"state":"matched|actionable|insufficient_evidence","frames":[123],"reason":"specific observed tone, shadow, reflection or material evidence"}. Prioritize actionable surfaces or directly test a common lighting cause. Record all observed structural discrepancies, including those outside the priority list. Apply the local slot limit only when scheduling edits. Avoid compensating for opposite floor and wall errors with one exposure change. Consult actual historical parameters and outcomes. If an evidenced mechanism barely won one view with ties elsewhere, an isolated larger trial is appropriate; give its direction and magnitude and judge the rendered result."""


def comparison_prompt(local):
    instructions = (
        "Use the target ID and part in the heading. A thin cyan rectangle locates the target in each panel. "
        "Compare the unmarked detail crops below first, then inspect the full view for collateral changes. "
        "The rectangle is approximate. If the target cannot be identified in a frame, use tie."
        if local
        else "Examine tonal separation, shadows, reflections and surface appearance across the entire room."
    )
    return (
        "Compare same-camera renders with the real photograph. Columns are ORIGINAL, A, B. "
        + instructions
        + " "
        + MISSING_BACKGROUND_RULE
        + " If the missing background is the only visible difference, return tie and severe_loss=none. "
        "Prefer a visible photographic match. Use tie for indistinguishable versions. "
        'Return one entry per supplied frame: {"views":[{"frame":123,"winner":"A|B|tie",'
        '"severe_loss":"A|B|none","reason":"locatable photographic evidence"}]}. '
        "severe_loss identifies serious visible regression elsewhere. Use the attached images directly, "
        "return strict JSON and do not call tools."
    )


def priority_surfaces(surfaces, available, metrics, frames):
    roles = {}
    planes = set()
    for s in surfaces:
        roles[s["owner"]] = str(s.get("appearance_category") or "").lower()
        if s.get("plane"):
            planes.add(s["owner"])
    photo_owners = {s["owner"] for s in surfaces if s.get("texture_policy") == "photo_content"}
    ranked = []
    for owner, visible in available.items():
        role = roles.get(owner)
        if not visible or (owner not in planes and role not in ("floor", "wall", "ceiling")):
            continue
        ratios = {
            f: metrics["targets"][owner][str(f)]["pixels"]
            / max(1, metrics["frames"][str(f)]["pixels"])
            for f in visible
        }
        ranked.append(
            {
                "target": owner,
                "category": role,
                "frames": sorted(ratios, key=ratios.get, reverse=True),
                "mean_visible_fraction": round(sum(ratios.values()) / len(frames), 4),
            }
        )
    ranked.sort(key=lambda r: -r["mean_visible_fraction"])
    chosen = [
        r
        for role in ("floor", "wall", "ceiling")
        for r in [next((x for x in ranked if x["category"] == role), None)]
        if r
    ]
    large_surfaces = (chosen + [r for r in ranked if r not in chosen])[:8]
    return large_surfaces + [
        r for r in ranked if r["target"] in photo_owners and r not in large_surfaces
    ]


def validate_priority_checks(checks, priority, trials):
    entries = {p["target"]: p for p in priority}
    if not isinstance(checks, dict) or set(checks) != set(entries):
        raise ValueError("priority_checks must cover all priority surfaces")
    actionable = set()
    for owner, row in checks.items():
        if (
            not isinstance(row, dict)
            or row.get("state") not in ("matched", "actionable", "insufficient_evidence")
            or not isinstance(row.get("reason"), str)
            or not row["reason"].strip()
            or not isinstance(row.get("frames"), list)
            or not row["frames"]
            or not all(type(f) is int and f in entries[owner]["frames"] for f in row["frames"])
        ):
            raise ValueError(f"{owner} needs a visible fit frame and photographic evidence")
        if row["state"] == "actionable":
            actionable.add(owner)
    local = {t["targets"][0] for t in trials if t["phase"] != "global_lighting"}
    if actionable and (local - actionable or not trials) and not actionable.intersection(local):
        raise ValueError(
            "Prioritize an actionable large surface or test its room-wide lighting cause"
        )


async def compare_visual_candidates(
    directory,
    views,
    before,
    after,
    targets,
    args,
    target_surfaces=None,
    *,
    before_session=None,
    target_part=None,
):
    from .review_appearance_edit import request_decision

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    maps = [{v["frame_id"]: Path(v["render"]) for v in r["views"]} for r in (before, after)]
    fingerprint = hashlib.sha256()
    for m in maps:
        for v in views:
            fingerprint.update(m[v["frame_id"]].read_bytes())
    candidate = "AB"[fingerprint.digest()[0] % 2]
    images = []
    identical_views = []
    focus = (
        {
            "targets": targets,
            "part": target_part,
            "regions_xyxy_normalized": {},
            "region_source": {},
        }
        if target_surfaces
        else None
    )
    for v in views:
        f = v["frame_id"]
        paths = [Path(v["image"]), *(m[f] for m in (maps[::-1] if candidate == "A" else maps))]
        with Image.open(paths[0]) as photo:
            photo.thumbnail((740, 680), Image.Resampling.LANCZOS)
            w, h = photo.size
        rectangle = None
        if target_surfaces:
            rectangle, source = locate_comparison_region(target_surfaces, v)
            focus["region_source"][str(f)] = source
        header = 44 if focus else 24
        sheet = Image.new("RGB", (3 * w, h + header + (240 if rectangle else 0)), "white")
        draw = ImageDraw.Draw(sheet)
        if focus:
            focus["regions_xyxy_normalized"][str(f)] = rectangle
            label = ", ".join(targets)
            if target_part and target_part not in targets:
                label += " / " + target_part
            draw.text((4, 2), "Target: " + label, fill="black")
        for i, path in enumerate(paths):
            with Image.open(path) as im:
                tile = im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            if v.get("mask"):
                with Image.open(v["mask"]) as mask:
                    tile.paste(
                        (96, 96, 96),
                        mask=mask.convert("L")
                        .resize((w, h), Image.Resampling.BOX)
                        .point(lambda x: 255 if x < 255 else 0),
                    )
            if i == 1:
                first_render = tile.tobytes()
            elif i == 2 and first_render == tile.tobytes():
                identical_views.append(f)
            sheet.paste(tile, (i * w, header))
            if rectangle:
                x0, y0, x1, y1 = rectangle
                left, top = min(w - 1, int(x0 * w)), min(h - 1, int(y0 * h))
                right, bottom = (
                    min(w, max(left + 1, round(x1 * w))),
                    min(h, max(top + 1, round(y1 * h))),
                )
                crop = tile.crop((left, top, right, bottom))
                scale = min(w / crop.width, 235 / crop.height)
                crop = crop.resize(
                    (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                    Image.Resampling.LANCZOS,
                )
                sheet.paste(crop, (i * w + (w - crop.width) // 2, h + header))
                draw.rectangle(
                    (i * w + left, header + top, i * w + right - 1, header + bottom - 1),
                    outline=(0, 199, 210),
                    width=1 if w < 360 else 2,
                )
            draw.text(
                (i * w + 5, header - 20), f"frame {f}   {('ORIGINAL', 'A', 'B')[i]}", fill="black"
            )
        path = directory / f"frame_{f}.jpg"
        sheet.save(path, quality=94)
        images.append(str(path))
    # When resuming after a fit vote, reuse only reviews of the same images, A/B mapping and target.
    evidence = hashlib.sha256(
        json.dumps([candidate, targets, focus, comparison_prompt(bool(focus))]).encode()
    )
    for path in images:
        evidence.update(Path(path).read_bytes())
    checksum = evidence.hexdigest()
    saved = directory / "comparison.json"
    if views and len(identical_views) == len(views):
        rows = [
            {
                "frame": f,
                "winner": "tie",
                "severe_loss": "none",
                "reason": "Displayed render pixels are identical.",
            }
            for f in identical_views
        ]
        result = {
            "evidence_sha256": checksum,
            "candidate_label": candidate,
            "wins": 0,
            "losses": 0,
            "views": rows,
            "selected": False,
            "method": "identical_display_pixels",
        }
        if focus:
            result["focus"] = focus
        write(saved, result)
        return result
    if before_session is not None:
        if saved.is_file():
            cached = read(saved)
            if cached.get("evidence_sha256") == checksum:
                return cached
        before_session()
    context = {"targets": targets, "frames": [v["frame_id"] for v in views]}
    if focus:
        context["focus"] = focus
    decision = await request_decision(directory, context, images, args, "visual_comparison")
    rows = decision.get("views") if isinstance(decision, dict) else None
    if (
        not isinstance(rows, list)
        or len(rows) != len(views)
        or not all(
            isinstance(r, dict)
            and type(r.get("frame")) is int
            and r.get("winner") in ("A", "B", "tie")
            and r.get("severe_loss") in ("A", "B", "none")
            and isinstance(r.get("reason"), str)
            and r["reason"].strip()
            for r in rows
        )
        or {r["frame"] for r in rows} != {v["frame_id"] for v in views}
    ):
        from .review_appearance_edit import AppearanceResponseError

        raise AppearanceResponseError(
            "Provide a valid A/B comparison and reason for every supplied frame"
        )
    wins = sum(r["winner"] == candidate for r in rows)
    losses = sum(r["winner"] not in (candidate, "tie") for r in rows)
    result = {
        "evidence_sha256": checksum,
        "candidate_label": candidate,
        "wins": wins,
        "losses": losses,
        "views": rows,
        "selected": wins > losses and not any(r["severe_loss"] == candidate for r in rows),
    }
    if focus:
        result["focus"] = focus
    write(directory / "comparison.json", result)
    return result


def check_validation_regression(before, after, frames):
    if not frames or len(set(frames)) != len(frames):
        raise ValueError("Validation requires distinct frame IDs")
    changes = {}
    missing = []
    appearance_losses = []
    for frame in frames:
        pair = [m["frames"].get(str(frame)) for m in (before, after)]
        if any(
            not row or not row.get("pixels") or not math.isfinite(row["psnr_db"]) for row in pair
        ):
            missing.append(frame)
            continue
        changes[str(frame)] = pair[1]["psnr_db"] - pair[0]["psnr_db"]
        if all("delta_e76" in row and "edge_error" in row for row in pair):
            if (
                pair[1]["delta_e76"] - pair[0]["delta_e76"] >= 1.0
                and pair[1]["edge_error"] - pair[0]["edge_error"] >= 0.01
            ):
                appearance_losses.append(frame)
    drops = sum(delta <= -0.5 for delta in changes.values())
    return {
        "delta_db": changes,
        "missing_frames": missing,
        "threshold_db": 0.5,
        "color_and_edge_losses": appearance_losses,
        "review_required": bool(missing) or 2 * max(drops, len(appearance_losses)) > len(frames),
    }


async def verify_visual_candidate(
    job, fit_verdict, views, before, after, metrics_before, metrics_after, compare
):
    guard = check_validation_regression(
        metrics_before, metrics_after, [v["frame_id"] for v in views]
    )
    selected = fit_verdict["selected"]
    if selected and guard["review_required"]:
        if guard["missing_frames"]:
            selected = False
        else:
            comparison = await compare(
                job / "validation_comparison", views, before, after, ["__scene__"]
            )
            guard["comparison"] = comparison
            selected = comparison["selected"]
    guard["selected"] = selected
    return guard


def reduce_trial_step(decision, lighting):
    materials = []
    for op in decision["materials"]:
        controls = set(op) - {"kind", "surface_id", "reason"}
        if (
            op["kind"] != "parameters"
            or not controls
            or not controls
            <= {
                "base_color_scale",
                "roughness_scale",
                "metallic_scale",
                "transmission_scale",
                "specular_ior_level_scale",
            }
        ):
            return None
        materials.append({**op, **{k: 1 + 0.25 * (op[k] - 1) for k in controls}})
    proposal = decision["lighting"]
    if set(proposal) - {"lights", "exposure", "world_strength"}:
        return None
    reduced = {}
    for key in ("exposure", "world_strength"):
        if key in proposal:
            start = lighting["exposure"] if key == "exposure" else lighting["world"]["strength"]
            reduced[key] = start + 0.25 * (proposal[key] - start)
    known = {light["name"]: light for light in lighting.get("lights", [])}
    for light in proposal.get("lights", []):
        current = known.get(light.get("existing_name") or "AppearanceLight_" + light["id"])
        if light.get("existing_name") and current is None:
            return None
        if "energy" not in light or (
            current and set(light) - {"id", "existing_name", "type", "energy", "evidence"}
        ):
            return None
        start = current["energy"] if current else 0
        reduced.setdefault("lights", []).append(
            {**light, "energy": start + 0.25 * (light["energy"] - start)}
        )
    return {
        **decision,
        "materials": materials,
        "lighting": reduced,
        "visual_review": {
            **decision["visual_review"],
            "expected_change": "Test one quarter of the previous change from the retained scene.",
        },
    }


def ranked_appearance_scenes(root, stage, record, frames):
    """Rank eligible scenes on the fixed delivery frames; earlier trials win exact ties."""
    baseline = root / "baseline"
    seed = Path(read(baseline / "request.json")["blend"])
    candidates = [(seed, baseline, -1, record["inputs"][str(seed)])]
    for index, task in enumerate(record["tasks"]):
        if task.get("candidate_selected") and task.get("candidate_blend"):
            scene = stage / task["candidate_blend"]
            directory = scene.parent
            if task.get("local_trial_frames"):
                directory = directory / "shared_scene"
                if not (directory / "metrics.json").is_file():
                    continue
            candidates.append((scene, directory, index, task["candidate_sha256"]))
    ranked = []
    for scene, directory, index, checksum in candidates:
        metrics = read(directory / "metrics.json")["frames"]
        rows = [metrics.get(str(frame)) for frame in frames]
        if rows and all(row and row["pixels"] and math.isfinite(row["psnr_db"]) for row in rows):
            score = mean(row["psnr_db"] for row in rows)
            ranked.append(
                dict(
                    blend=str(scene),
                    sha256=checksum,
                    directory=str(directory),
                    index=index,
                    score_db=score,
                )
            )
    return sorted(ranked, key=lambda row: -row["score_db"])


def shortlist_previous_scene(root, stage, record, frames):
    working = stage / record["working"]
    return next(
        (
            row
            for row in ranked_appearance_scenes(root, stage, record, frames)
            if row["sha256"] != record.get("working_sha256") and Path(row["blend"]) != working
        ),
        None,
    )


def release_trial_blends(root, stage, record, frames):
    """After a committed trial keep the working blend and the selectable historical alternatives."""
    keep = {stage / record["working"]}
    checksums = set()
    # Delivery excludes one digest (the then-current scene). The best two distinct
    # digests cover every possible exclusion, including a future return to an old digest.
    for row in ranked_appearance_scenes(root, stage, record, frames):
        if row["sha256"] not in checksums:
            checksums.add(row["sha256"])
            keep.add(Path(row["blend"]))
            if len(checksums) == 2:
                break
    for task in record["tasks"]:
        name = task.get("candidate_blend")
        if not name or task["status"] not in {"accepted", "provisional", "rejected"}:
            continue
        blend = stage / name
        expected = stage / task["directory"] / "candidate/candidate.blend"
        if blend != expected or not blend.resolve().is_relative_to((root / "passes").resolve()):
            raise ValueError(f"Invalid appearance candidate path: {blend}")
        if blend not in keep:
            blend.unlink(missing_ok=True)


def repeated_visual_edit(task, decision, history):
    import json

    def parameters(row):
        ops = []
        for op in row.get("materials", []):
            value = {k: v for k, v in op.items() if k != "reason"}
            ops.append(json.dumps(value, sort_keys=True))
        lighting = dict(row.get("lighting", {}))
        if "lights" in lighting:
            lighting["lights"] = sorted(
                (
                    json.dumps({k: v for k, v in light.items() if k != "evidence"}, sort_keys=True)
                    for light in lighting["lights"]
                )
            )
        return sorted(ops), lighting

    target = task["proposal"]["changes"][0]["target"]
    for r in reversed(history):
        old_target = r["proposal"]["changes"][0]["target"]
        if not r["rendered"]:
            continue
        if old_target != target:
            if (target == "__scene__" or old_target == "__scene__") and r["status"] in (
                "accepted",
                "provisional",
            ):
                break
            continue
        if parameters(r) == parameters(decision):
            relative = any(any(k.endswith("_scale") for k in op) for op in decision["materials"])
            return not relative or r["status"] == "rejected"
        if any(any(k.endswith("_scale") for k in op) for op in r.get("materials", [])) and r[
            "status"
        ] in ("accepted", "provisional"):
            break
    return False


def object_evidence_views(owner, selections, pool, excluded):
    import numpy as np

    chosen = []
    for row in selections.get(owner, {}).get("views", []):
        frame = row["frame_id"]
        view = pool.get(frame)
        if view is None:
            continue
        if not all(
            Path(view[k]) == Path(row[k])
            or (not Path(row[k]).is_absolute() and Path(view[k]).as_posix().endswith("/" + row[k]))
            for k in ("image", "depth")
        ):
            raise ValueError(f"{owner}: view selection differs from the source frame table")
        if any(
            v["frame_id"] == frame
            or np.allclose(
                v["camera_to_world_cv_source_z_up"],
                view["camera_to_world_cv_source_z_up"],
                atol=1e-5,
            )
            for v in excluded
        ):
            continue
        if any(previous["frame_id"] == frame for previous in chosen):
            continue
        chosen.append(view)
        if len(chosen) == 4:
            break
    return chosen

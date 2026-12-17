"""Select complementary observations, review each instance and generate supported object references."""

import argparse
import io
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from games_boxer.utils.label_names import simple_label
from PIL import Image
from plyfile import PlyData

from agent.run_visual_session import IMAGE_TYPES, generated_blobs, response, run_codex
from utils import object_name
from utils.store_artifacts import file_sha256
from utils.store_artifacts import lock_directory as _lock_run

from .prepare_observations import CalibratedView, ScanNetPPScene


def _surface_in_box(surface: np.ndarray, box: dict) -> tuple[np.ndarray, np.ndarray]:
    """Crop metric scene vertices inside an upright Boxer box, keeping boundary vertices."""
    axes = np.asarray(box["normalizedAxes"]).reshape(3, 3)
    half = np.asarray(box["axesLengths"]) / 2
    center = np.asarray(box["centroid"])
    if (
        not np.isfinite(center).all()
        or not np.isfinite(half).all()
        or np.any(half <= 0)
        or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-4)
        or not np.allclose(axes[2], [0, 0, 1], atol=1e-5)
    ):
        raise ValueError("Expected a finite, upright metric Boxer OBB")
    # The original capture pipeline stores the local half-extents as USD point3f.
    half = half.astype(np.float32).astype(str).astype(float)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = (signs * half) @ axes + center
    local = (surface - center) @ axes.T
    return surface[np.all(np.abs(local) <= half, axis=1)], corners


def _visible_candidate(points, corners, view, world_to_camera, depth):
    """Find a visible pixel box and its quality factors on the native RGB grid."""

    def project(xyz):
        camera = xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        front = camera[:, 2] > 1e-6
        uv = camera[front, :2] * view.intrinsics.diagonal()[:2] / camera[front, 2:3]
        uv += view.intrinsics[:2, 2]
        return uv, camera[front, 2]

    width, height = view.image_size
    uv, z = project(points)
    inside = np.all((uv > 0) & (uv < [width - 1, height - 1]), axis=1)
    uv, z = uv[inside], z[inside]
    x, y = np.rint(uv).astype(int).T
    measured = depth[y, x]
    visible = uv[(measured > 0) & (np.abs(measured / 1000 - z) <= 0.1)]
    if not len(visible):
        return None
    # Depth lookup uses nearest pixel; the visible bounding box truncates coordinates.
    low, high = visible.min(0).astype(int), visible.max(0).astype(int)
    if np.any(high <= low):
        return None
    box_uv, _ = project(corners)
    coverage = 0.0
    if len(box_uv) == len(corners):
        lo, hi = box_uv.min(0), box_uv.max(0)
        clipped = np.maximum(np.minimum(hi, [width, height]) - np.maximum(lo, 0), 0)
        coverage = float(np.clip(clipped.prod() / max((hi - lo).prod(), 1e-9), 0, 1))
    offset = view.camera_to_scene[:3, 3] - corners.mean(0)
    distance = np.linalg.norm(offset)
    if distance <= 1e-6:
        return None
    fraction = float(np.prod(high - low)) / (width * height)
    size = min(1.0, fraction**0.5 / 0.35)
    midpoint = (low + high) / (2 * np.array([width, height])) * 100
    centered = max(0.0, 1 - np.linalg.norm(midpoint - 50) / 70.71)
    return dict(
        frame_id=view.frame_id,
        bbox=np.r_[low, high].tolist(),
        num_vis=len(visible),
        direction=offset / distance,
        quality=size * (0.85 + 0.15 * centered),
        coverage=coverage,
    )


def _rank_views(candidates):
    """Rank by quality, then maximize minimum angle within each 95% quality band."""
    if not candidates:
        return []
    max_visible = max(item["num_vis"] for item in candidates)
    for item in candidates:
        visibility = min(1.0, item["num_vis"] / max_visible / 0.60)
        item["score"] = item["quality"] * visibility * (0.25 + 0.75 * item["coverage"])
    remaining = sorted(candidates, key=lambda item: (-item["score"], item["frame_id"]))
    selected = [remaining.pop(0)]
    while remaining and len(selected) < 4:
        threshold = remaining[0]["score"] * 0.95

        def priority(item):
            separation = min(
                np.arccos(np.clip(old["direction"] @ item["direction"], -1, 1)) for old in selected
            )
            return separation, item["score"], -item["frame_id"]

        index = max(
            (i for i, item in enumerate(remaining) if item["score"] >= threshold),
            key=lambda i: priority(remaining[i]),
        )
        selected.append(remaining.pop(index))
    return [{k: item[k] for k in ("frame_id", "bbox", "num_vis", "score")} for item in selected]


def _locator_surfaces(obj, inventory, clouds):
    """Select overlapping and densely sampled neighbors for the crop legend."""
    box = obj["obb"]
    axes = np.asarray(box["normalizedAxes"]).reshape(3, 3)
    center, half = np.asarray(box["centroid"]), np.asarray(box["axesLengths"]) / 2
    target_low = center - half @ np.abs(axes)
    target_high = 2 * center - target_low
    target_volume = np.prod(target_high - target_low)
    counts, scores = {}, {}
    for row in inventory:
        oid = row["id"]
        local = (clouds[oid] - center) @ axes.T
        counts[oid] = int(np.count_nonzero(np.all(np.abs(local) <= half, axis=1)))
        if oid == obj["id"] or not counts[oid]:
            continue
        other_box = row["obb"]
        radius = (
            np.asarray(other_box["axesLengths"])
            / 2
            @ np.abs(np.asarray(other_box["normalizedAxes"]).reshape(3, 3))
        )
        other_center = np.asarray(other_box["centroid"])
        intersection = np.maximum(
            0,
            np.minimum(target_high, other_center + radius)
            - np.maximum(target_low, other_center - radius),
        ).prod()
        iou = intersection / (target_volume + np.prod(2 * radius) - intersection)
        # Coextensive proposals are more informative than a densely sampled supporting surface.
        scores[oid] = counts[oid] * iou**2
    target_count = counts[obj["id"]]
    caption = f"Cyan: {obj['label']} ({target_count})"
    neighbors = []
    if scores:
        # A thin scan can overlap both the object it duplicates and a different item underneath.
        nearest = max(scores, key=scores.get)
        densest = max(scores, key=counts.get)
        others = list(dict.fromkeys([nearest, densest]))
        names = []
        for oid in others:
            label = next(row["label"] for row in inventory if row["id"] == oid)
            names.append(f"{label} ({counts[oid]})")
            neighbors.append(clouds[oid])
        caption += "    Magenta: " + ", ".join(names)
    context = np.concatenate(neighbors) if neighbors else np.empty((0, 3))
    return (clouds[obj["id"]], context), caption


def _outline_observation(tile, archive, category, target_uv, origin, bbox, stroke):
    """Mark a same-category observation mask supported by the target's projected samples."""
    if not len(target_uv):
        return
    with np.load(archive, allow_pickle=False) as masks:
        boxes = masks["boxes"]
        candidates = [
            i for i, label in enumerate(masks["labels"]) if simple_label(label) == category
        ]
        if not candidates:
            return
        height, width = int(masks["height"]), int(masks["width"])
        x, y = (target_uv + origin).T
        indices = y * width + x
        packed = masks["masks_packed"]
        best_score, best = 0.0, None
        low, high = np.asarray(bbox).reshape(2, 2)
        for i in candidates:
            box = boxes[i].reshape(2, 2)
            overlap = np.maximum(0, np.minimum(high, box[1]) - np.maximum(low, box[0])).prod()
            area = (high - low).prod() + (box[1] - box[0]).prod() - overlap
            coverage = np.mean((packed[i, indices // 8] >> (7 - indices % 8)) & 1)
            score = overlap / max(area, 1) * coverage
            if coverage >= 0.25 and score > max(best_score, 0.12):
                best_score, best = score, i
        if best is None:
            return
        mask = np.unpackbits(packed[best], count=width * height).reshape(height, width)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(
        tile, contours, -1, (36, 184, 255), stroke, cv2.LINE_AA, offset=(-origin[0], -origin[1])
    )


def _save_grid(rows, frames, path, surfaces, depths, masks, obj):
    """Keep native RGB scale; mark the search region and visible instance samples in context."""
    clouds, caption = surfaces
    crops = []
    for item in rows:
        frame = frames[item["frame_id"]]
        pixels = cv2.imread(str(frame.rgb_path))
        if pixels is None:
            raise ValueError(f"Cannot decode {frame.rgb_path}")
        height, width = pixels.shape[:2]
        x0, y0, x1, y1 = item["bbox"]
        dx = max(24, min(96, round(width * 0.06)), round((x1 - x0) * 0.30))
        dy = max(24, min(96, round(height * 0.06)), round((y1 - y0) * 0.30))
        left, top = max(0, x0 - dx), max(0, y0 - dy)
        tile = pixels[top : min(height, y1 + dy + 1), left : min(width, x1 + dx + 1)].copy()
        stroke = max(1, round(min(tile.shape[:2]) / 240))
        # Short corner ticks leave edges and silhouettes visible.
        arm = max(1, min(round(min(x1 - x0, y1 - y0) * 0.12), 12 * stroke))
        for x, sx in ((x0, 1), (x1, -1)):
            for y, sy in ((y0, 1), (y1, -1)):
                p = (x - left, y - top)
                cv2.line(tile, p, (p[0] + sx * arm, p[1]), (36, 184, 255), stroke, cv2.LINE_AA)
                cv2.line(tile, p, (p[0], p[1] + sy * arm), (36, 184, 255), stroke, cv2.LINE_AA)

        # Leave two photographic views free of mask and point overlays for checking part boundaries.
        if len(crops) >= 2:
            crops.append(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)))
            continue
        transform = np.linalg.inv(frame.camera_to_scene)
        depth = cv2.imread(str(depths[frame.frame_id][0]), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.shape != (height, width) or depth.dtype != np.uint16:
            raise ValueError(f"Invalid aligned depth for {frame.name}")
        visible = []
        for points in clouds:
            camera = points @ transform[:3, :3].T + transform[:3, 3]
            camera = camera[camera[:, 2] > 1e-6]
            uv = np.rint(
                camera[:, :2] / camera[:, 2:] * frame.intrinsics.diagonal()[:2]
                + frame.intrinsics[:2, 2]
            ).astype(int)
            keep = np.all(
                (uv >= [left, top]) & (uv < [left + tile.shape[1], top + tile.shape[0]]), axis=1
            )
            uv = uv[keep]
            z = depth[uv[:, 1], uv[:, 0]]
            visible.append(uv[(z > 0) & (np.abs(z / 1000 - camera[keep, 2]) <= 0.1)] - [left, top])
        _outline_observation(
            tile,
            masks[frame.frame_id],
            obj["label"],
            visible[0],
            (left, top),
            (x0, y0, x1, y1),
            stroke,
        )
        # Both clouds share one sampling interval to preserve the distribution of support.
        stride = max(1, int(np.ceil(sum(map(len, visible)) / 110)))
        for uv, color in ((visible[1], (207, 65, 230)), (visible[0], (215, 238, 0))):
            for point in uv[::stride]:
                cv2.circle(tile, tuple(point), stroke + 1, color, max(1, stroke), cv2.LINE_AA)
        crops.append(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)))
    w, h = max(c.width for c in crops), max(c.height for c in crops)
    width = 2 * w + 10
    # A single shared legend keeps counts comparable without covering the original pixels.
    locations = np.array([frames[row["frame_id"]].camera_to_scene[:3, 3] for row in rows])
    directions = locations - np.asarray(obj["obb"]["centroid"], dtype=float)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip(directions @ directions[0], -1, 1)))
    legend = [
        "3D samples in region    " + caption,
        "View angle from first (deg): " + " / ".join(str(round(a)) for a in angles),
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    base_width = max(cv2.getTextSize(line, font, 1, 1)[0][0] for line in legend)
    scale = min(max(0.48, width / 1150), (width - 4) / base_width)
    size, baseline = cv2.getTextSize("Ag", font, scale, max(1, round(scale)))
    line_height = size[1] + baseline + 6
    header = len(legend) * line_height
    strip = np.full((header, width, 3), 255, dtype=np.uint8)
    for i, line in enumerate(legend):
        cv2.putText(
            strip,
            line,
            (2, i * line_height + size[1] + 3),
            font,
            scale,
            (54, 54, 54),
            max(1, round(scale)),
            cv2.LINE_AA,
        )
    grid = Image.new("RGB", (width, 2 * h + 10 + header), "white")
    grid.paste(Image.fromarray(strip), (0, 0))
    for i, crop in enumerate(crops):
        grid.paste(
            crop,
            (
                (i % 2) * (w + 10) + (w - crop.width) // 2,
                header + (i // 2) * (h + 10) + (h - crop.height) // 2,
            ),
        )
    grid.save(path, quality=85, optimize=True)


class ObjectViewSelector:
    """Bind completed depth and instance runs to the same ordered training observations."""

    def __init__(self, depth_manifest: Path, instance_manifest: Path):
        self.depth_path, self.instance_path = (
            Path(p).resolve() for p in (depth_manifest, instance_manifest)
        )
        self.source_hashes = {str(p): file_sha256(p) for p in (self.depth_path, self.instance_path)}
        depth, instances = (
            json.loads(p.read_text()) for p in (self.depth_path, self.instance_path)
        )
        for record, operation in ((depth, "project_depth"), (instances, "segment_instances")):
            if record.get("status") != "complete" or record.get("operation") != operation:
                raise ValueError(f"Expected a completed {operation} run")
        scene = ScanNetPPScene.load(Path(instances["source_scene"]))
        self.scene_root = scene.root
        self.views: dict[int, CalibratedView] = {
            v.frame_id: v for v in scene.select_views(viewnum=instances.get("viewnum"))
        }
        self.depths = {}
        self.masks = {}
        if (
            depth["scene_id"] != scene.scene_id
            or instances["scene_id"] != scene.scene_id
            or depth["inputs"].get("observation_split") != "train"
            or instances.get("observation_split") != "train"
        ):
            raise ValueError("Both runs must describe the same train-only observations")
        sources = {str(p): h for p, h in scene.source_sha256.items()}
        sources.update({str(v.rgb_path): v.rgb_sha256 for v in self.views.values()})
        for digest_map in (depth["inputs"]["source_sha256"], instances["source_sha256"]):
            if any(digest_map.get(p) != h for p, h in sources.items()):
                raise ValueError("Scene geometry, calibration, split or RGB sources differ")
        if [r["frame_index"] for r in depth["frames"]] != list(self.views) or [
            r["frame_id"] for r in instances["frames"]
        ] != list(self.views):
            raise ValueError(
                "Depth and instance manifests must use the same selected training sequence"
            )
        for row, mask, view in zip(depth["frames"], instances["frames"], self.views.values()):
            if (
                row["original_name"] != view.name
                or row["split"] != "train"
                or mask["rgb"] != str(view.rgb_path)
                or row["rgb_reference"] != str(view.rgb_path)
                or row["image_size"] != list(view.image_size)
                or not np.array_equal(row["K"], view.intrinsics)
                or not np.array_equal(row["camera_to_world_cv_source_z_up"], view.camera_to_scene)
            ):
                raise ValueError(f"Mismatched RGB-D observation for {view.name}")
            mask_path = self.instance_path.parent / mask["masks"]
            if file_sha256(mask_path) != instances["products"][mask["masks"]]:
                raise ValueError(f"Mask checksum mismatch: {mask_path}")
            self.masks[view.frame_id] = mask_path
            self.source_hashes[str(mask_path)] = instances["products"][mask["masks"]]
            self.depths[view.frame_id] = (self.depth_path.parent / row["depth"], row["sha256"])
        self.surface = self.instance_path.parent / instances["surface_mesh"]
        self.source_hashes[str(self.surface)] = file_sha256(self.surface)
        self.labels = self.instance_path.parent / instances["surface_labels"]
        self.source_hashes[str(self.labels)] = file_sha256(self.labels)
        self.objects = instances["objects"]

    def export(self, output_root: Path = Path("outputs"), *, resume: bool = False) -> Path:
        """Write one evidence grid per visible object and an ordered index into the depth manifest.

        Visibility uses camera-Z millimeters at RGB resolution, zero invalid. Return the
        manifest path after all objects are processed; record the reason for missing evidence.
        """
        run = (Path(output_root) / self.scene_root.name / "scene_parsing/evidence").resolve()
        if (
            self.scene_root == run
            or self.scene_root in run.parents
            or run in self.scene_root.parents
        ):
            raise ValueError(f"Run directory must be separate from scene inputs: {run}")
        run.mkdir(parents=True, exist_ok=True)
        with _lock_run(run):
            return self._select(run, resume)

    def _select(self, run: Path, resume: bool) -> Path:
        path = run / "views.json"
        if path.exists():
            previous = json.loads(path.read_text())
            if not resume or previous["status"] == "complete":
                raise FileExistsError(path)

        def source_path(value):
            path = Path(value)
            return os.path.relpath(path, run) if path.is_relative_to(run.parent) else str(path)

        state = dict(
            scene_id=self.scene_root.name,
            operation="select_object_views",
            status="running",
            observation_split="train",
            depth_manifest=source_path(self.depth_path),
            instance_manifest=source_path(self.instance_path),
        )

        def save():
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(state, indent=2) + "\n")
            temporary.replace(path)

        save()
        try:
            # Match the seven-decimal OBJ vertex precision of the capture pipeline.
            vertices = PlyData.read(self.surface)["vertex"].data
            surface = np.column_stack([vertices[a] for a in "xyz"]).astype(float).round(7)
            if not len(surface) or not np.isfinite(surface).all():
                raise ValueError(f"Invalid scene surface: {self.surface}")
            labels = np.load(self.labels, allow_pickle=False)
            if labels.shape != (len(surface),):
                raise ValueError("Instance labels must correspond to surface vertices")
            clouds = {obj["id"]: surface[labels == obj["id"]] for obj in self.objects}
            geometry = [_surface_in_box(surface, obj["obb"]) for obj in self.objects]
            candidates = [[] for _ in self.objects]
            for frame_id, view in self.views.items():
                depth_path, expected = self.depths[frame_id]
                if file_sha256(depth_path) != expected:
                    raise ValueError(f"Depth checksum mismatch: {depth_path}")
                depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if (
                    depth is None
                    or depth.dtype != np.uint16
                    or depth.shape != view.image_size[::-1]
                    or not depth.any()
                ):
                    raise ValueError(f"Expected native-resolution uint16 depth: {depth_path}")
                inverse = np.linalg.inv(view.camera_to_scene)
                for (points, corners), rows in zip(geometry, candidates):
                    if len(points):
                        candidate = _visible_candidate(points, corners, view, inverse, depth)
                        if candidate is not None:
                            rows.append(candidate)
            objects = []
            for obj, (points, _), options in zip(self.objects, geometry, candidates):
                selected = _rank_views(options)
                for view in selected:
                    view["rgb"] = str(self.views[view["frame_id"]].rgb_path)
                row = dict(
                    id=obj["id"],
                    label=obj["label"],
                    scan_points=len(points),
                    candidate_views=len(options),
                    status="selected"
                    if selected
                    else "no_visible_frames"
                    if len(points)
                    else "no_scan_points",
                    views=selected,
                )
                if selected:
                    directory = run / "grids"
                    directory.mkdir(exist_ok=True)
                    image = directory / (Path(obj["point_cloud"]).stem + ".jpg")
                    _save_grid(
                        selected,
                        self.views,
                        image,
                        _locator_surfaces(obj, self.objects, clouds),
                        self.depths,
                        self.masks,
                        obj,
                    )
                    row["grid"] = str(image.relative_to(run))
                objects.append(row)
            for filename, expected in self.source_hashes.items():
                if file_sha256(Path(filename)) != expected:
                    raise ValueError(f"Evidence source changed: {filename}")
            state.update(
                objects=objects,
                status="complete",
                source_sha256={source_path(k): v for k, v in self.source_hashes.items()},
            )
        except (Exception, KeyboardInterrupt) as error:
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            save()
        return path


def main() -> int:
    """Select object evidence from matching completed training runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("depth_manifest", type=Path)
    parser.add_argument("instance_manifest", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    selector = ObjectViewSelector(args.depth_manifest, args.instance_manifest)
    print(selector.export(args.output_root))
    return 0


CATEGORY_HINTS = {
    "table": "the tabletop shape (round/oval/rectangular) and thickness; the EXACT support type and count — single pedestal vs 3/4 legs vs trestle vs panel ends; apron and stretcher bars; edge profile; leg cross-section (round/square/tapered); the material and finish of the top vs the base (wood, laminate, metal); remove everything resting on the tabletop (cups, papers, laptops, decor)",
    "desk": "the worktop shape and thickness; the leg or pedestal frame and count; any drawer pedestal or modesty panel; cable grommets; whether it is a sit-stand frame; the materials of top vs frame; remove all items on the desk surface",
    "storage": "the overall cabinet/shelf body proportions; the EXACT count and layout of shelves, drawers, and doors; hinged vs sliding doors; open vs closed compartments; handle/knob style and position; plinth/base or wall-mount; the back panel; the material and color of the carcass vs the fronts; remove loose contents and clutter on top or inside",
    "cabinet": "the cabinet body proportions; the exact number and layout of doors and drawers; hinged vs sliding; handles/knobs; legs/plinth or wall-mount; material and color of carcass vs fronts; remove clutter",
    "cupboard": "the cupboard body; door count and split; handles; shelves if open; plinth or wall-mount; material and color; remove contents/clutter",
    "shelf": "the number of shelves and their spacing; open frame vs backed; uprights and brackets; any doors or drawers at the base; material; remove all shelved items",
    "bookshelf": "the number of shelves and spacing; side panels and back; any base cabinet; material; remove the books and contents, keep the empty shelf structure",
    "wardrobe": "the tall cabinet body; door count and type (hinged/sliding/mirrored); handles; plinth; material and color; remove clutter",
    "sofa": "the seat count and cushion divisions (seat + back cushions); armrest shape and height; backrest profile; the base/legs or skirted base; piping and seams; upholstery material and color; keep attached cushions, remove only loose throw pillows/blankets that are clutter",
    "chair": "the backrest shape and height; seat shape; armrests if present; the EXACT base/leg type — 4 legs vs sled vs cantilever vs 5-star caster base vs pedestal; gas-lift/swivel for an office chair; upholstered vs hard shell; material and color",
    "stool": "the seat shape; the leg type and count; any footrest ring or gas-lift base; height; material",
    "bench": "the seat slab; the leg or support type and count; a back if present; material",
    "bed": "the mattress and base proportions; headboard shape and height; footboard if present; the frame and legs; remove loose bedding clutter but keep the basic mattress and headboard form",
    "nightstand": "the small cabinet body; drawer/door count; handles; legs or plinth; material and color; remove items on top",
    "sink": "the basin shape and count (single/double bowl); the faucet/tap form and mounting (only if part of the fixture); a drainer board; the surrounding counter or cabinet only if it belongs to the unit; material (steel/ceramic) and color; remove dishes, soap, and clutter",
    "sink storage": "this is ONE connected fixture — a sink integrated INTO a base storage cabinet. Render the WHOLE unit from the countertop down to the floor, NOT just the sink: the sink basin(s) and any faucet/tap on top, AND the base cabinet directly below it — its doors and/or drawers, handles/knobs, toe-kick/plinth, and carcass sides. Keep the sink and cabinet as a single attached unit. Material of the sink (steel/ceramic) and of the cabinet fronts and color; remove dishes, soap, and loose clutter",
    "counter": "the countertop slab shape and thickness; the supporting cabinets or legs only if part of the unit; edge profile; material; remove items on the counter",
    "television": "the screen rectangle and aspect; bezel thickness; the stand/feet type or wall mount; the black/glossy panel material; remove any reflected room content on the screen and any media devices around it",
    "dishwasher": "the rectangular appliance body; the front door panel and handle or recess; the control strip and buttons; the toe-kick; integrated vs freestanding; stainless or white finish",
    "refrigerator": "the body proportions; the door split (single/double/French, freezer on top or bottom); handles; a water/ice dispenser if present; the finish and color; the toe grille",
    "oven": "the appliance body; the door with its window; control knobs and panel; the handle; built-in vs freestanding; the finish",
    "microwave": "the box body; the door with window and its handle or release button; the control panel; the finish",
    "washer": "the appliance body; the round door or top lid; the control panel and dispenser drawer; the finish",
    "lamp": "the base, the stem or arm, and the shade shapes; whether it is a floor/table/wall lamp; the material and color of each part",
    "whiteboard": "the flat board rectangle; the frame; the pen tray; wall-mount; keep the board blank and clean",
    "mirror": "the reflective rectangle/oval; the frame profile and material; do not render any reflected room content — keep the glass a plain neutral reflective surface",
    "plant": "the pot shape and material and the plant's overall silhouette and foliage; keep it natural",
}


CATEGORY_COMPANIONS = {
    "table": "chairs, stools, benches",
    "desk": "chairs, stools, monitors, desk lamps",
    "counter": "stools, chairs",
    "sink": "stools, chairs",
    "sink storage": "stools, chairs",
    "sofa": "coffee tables, side tables, floor lamps, rugs",
    "bed": "nightstands, benches, rugs, lamps",
    "chair": "tables, desks, and any other chair",
    "stool": "tables, counters, and any other stool",
    "bench": "tables, and any other bench",
    "television": "TV stands, media consoles, soundbars, shelves",
    "nightstand": "beds, lamps",
    "whiteboard": "tables, chairs",
    "mirror": "vanities, sinks, cabinets",
    "lamp": "tables, nightstands, sofas",
    "plant": "tables, shelves, plant stands",
}


def object_context(object_meta):
    dims = np.asarray(object_meta["bbox"], dtype=float).reshape(3)
    pos = np.asarray(object_meta["position"], dtype=float).reshape(3)
    if not np.isfinite(dims).all() or not np.isfinite(pos).all() or np.any(dims <= 0):
        raise ValueError("Invalid object dimensions or position")
    parts = [f"approximate scan dimensions xyz={dims[0]:.2f},{dims[1]:.2f},{dims[2]:.2f} meters"]
    if pos[1] - dims[1] / 2 > 0.18:
        parts.append("scan placement suggests this may be wall-mounted or wall-hanging")
    return "; ".join(parts)


def build_prompt(object_name: str, category: str, object_meta: dict) -> str:
    hints = CATEGORY_HINTS.get(
        category, "object silhouette, proportions, structure, material, and color"
    )
    context = object_context(object_meta)
    context_sentence = f" Scan metadata: {context}." if context else ""
    unknown_category = category in {"object", "unknown", "item"}
    render_category = "the identified scanned object" if unknown_category else f"the {category}"
    if unknown_category:
        context_sentence += (
            " The dataset label is uninformative (`object`). Infer the most specific real-world "
            "category supported by the visible evidence before rendering (for example monitor, "
            "speaker, router, appliance, container, book, paper, cable, or wall fixture). "
            "Do not call it a generic box and do not invent a category when the evidence is weak."
        )
    try:
        dims = [float(x) for x in object_meta.get("bbox", [])[:3]]
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid object dimensions") from exc
    if dims and min(dims) < 0.06:
        context_sentence += (
            " This is a small scanned item. Preserve the observed silhouette, thickness and "
            "attachments; do not hallucinate fine details that the small views cannot support."
        )
    companions = CATEGORY_COMPANIONS.get(category)
    solo = f" RENDER EXACTLY ONE OBJECT — {render_category} alone, nothing else in frame." + (
        f" The evidence almost certainly shows {companions} around it; those are separate objects "
        "that this pipeline captures and rebuilds on their own, so drawing any of them here puts "
        "a duplicate in the scene. Render none of them, not even partially or in shadow."
        if companions
        else ""
    )
    return (
        f"The input image is a visual-only evidence sheet for one scanned object: {object_name}, "
        f"dataset category {category}. The input is a four-panel 2x2 grid of independent camera views. "
        "All four panels show the same physical instance and have equal importance; there is no primary "
        "view, dominant tile, or preferred front view. Cross-check all panels to verify hidden sides and "
        "structural details. Some views may be noisy, partially occluded, or contain "
        f"nearby room content.{context_sentence} Create one clean object-only 3D-asset reference "
        f"render of the furniture/object itself.{solo} Use a front-biased three-quarter view, upright and "
        "centered, with the full object visible from top to bottom. Preserve the real object type: "
        "if it is wall-mounted or wall-hanging, keep it wall-mounted/wall-hanging and do not turn it "
        "into a freestanding cabinet; if it is freestanding, keep its base/legs/supports. Preserve "
        "structural facts exactly when visible: number of drawers, doors, shelves, handles, legs, panels, "
        "cushions, and major openings. For this category, preserve: "
        f"{hints}. Remove loose clutter and unrelated items sitting on, inside, beside, or in front of "
        "the furniture, including books, cups, bags, boxes, electronics, decor, papers, room background, "
        "floor, wall, other furniture, labels, text, borders, and the collage layout. Do not remove parts "
        "that are physically attached to the furniture. Do not invent decorative details or extra drawers, "
        "shelves, legs, handles, or objects not supported by the references. "
        "STRUCTURE FIDELITY: reproduce the object's overall construction and the EXACT COUNT of every repeated "
        "element the evidence shows (drawers, doors, shelves, legs, panels, cushions, sink bowls). Do NOT drop, "
        "merge, omit, or simplify a real feature — never turn a panelled, glazed, or multi-drawer piece into a "
        "plain box, and never reduce a 3-leg/4-leg/pedestal base to a different count. Match reality: neither add "
        f"nor remove structure. Use a solid pure black background edge-to-edge. Final check before you render: "
        f"exactly one {render_category} fills the frame and no other object appears anywhere in the image."
    )


def normalize(source, target):
    """Composite onto black and center the observed subject in a 1024 px image."""
    from PIL import ImageChops

    with Image.open(source) as opened:
        rgba = opened.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        background.alpha_composite(rgba)
        image = background.convert("RGB")
    mask = image.point(lambda x: 255 if x > 14 else 0)
    channels = mask.split()
    mask = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2])
    box = mask.getbbox()
    if box:
        x0, y0, x1, y1 = box
        pad = int(max(x1 - x0, y1 - y0) * 0.08)
        image = image.crop(
            (
                max(0, x0 - pad),
                max(0, y0 - pad),
                min(image.width, x1 + pad),
                min(image.height, y1 + pad),
            )
        )
    image.thumbnail((799, 799), Image.Resampling.LANCZOS)
    if max(image.size) < 799:
        scale = 799 / max(image.size)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    canvas = Image.new("RGB", (1024, 1024), "black")
    canvas.paste(image, ((1024 - image.width) // 2, (1024 - image.height) // 2))
    canvas.save(target)


REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["generate", "defer"]},
        "reason": {"type": "string"},
        "visible_features": {"type": "array", "items": {"type": "string"}},
        "missing_evidence": {"type": "array", "items": {"type": "string"}},
        "generated_paths": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["decision", "reason", "visible_features", "missing_evidence", "generated_paths"],
    "additionalProperties": False,
}


class ObjectEvidenceReviewer:
    """Hold the model selection and timeout for independent single-instance reviews."""

    def __init__(self, cli: str, model: str, timeout: int, *, usage=None):
        self.cli, self.model, self.timeout = cli, model, timeout
        self.usage = usage

    def review(self, observation: dict, instance: dict, evidence_dir: Path, output: Path) -> dict:
        """Return the disposition and publish one normalized image only after native generation."""
        oid, category = observation["id"], observation["label"]
        if category in {"door", "window", "floor", "ceiling", "wall"}:
            return {"status": "structure"}
        if not observation["views"] or re.fullmatch(r"object[0-9]*", category):
            return {
                "status": "deferred",
                "reason": "No identifiable object or visible observation.",
            }
        box = instance["obb"]
        x, y, z = box["centroid"]
        w, d, h = box["axesLengths"]
        meta = {"bbox": [w, h, d], "position": [x, z, -y]}
        context = {
            "object_id": str(oid),
            "category": category,
            "measured_bbox_m": meta["bbox"],
            "evidence": observation["views"],
        }
        object_prompt = build_prompt(str(oid), category, meta)
        with TemporaryDirectory(prefix="games-review-") as scratch:
            review, events = _review(
                self.cli,
                self.model,
                evidence_dir / observation["grid"],
                context,
                Path(scratch),
                self.timeout,
                object_prompt,
                self.usage,
            )
            blobs, proof = generated_blobs(events)
            result = {k: review[k] for k in ("reason", "visible_features", "missing_evidence")}
            if review["decision"] == "defer":
                if blobs or proof or review["generated_paths"]:
                    raise ValueError("Deferred review contains generation evidence")
                return {**result, "status": "deferred"}
            if not blobs or not any(
                p.get("type") in IMAGE_TYPES | {"custom_tool_call", "function_call"} for p in proof
            ):
                raise ValueError("Missing native image-generation evidence")
            refs = output / "references"
            refs.mkdir(exist_ok=True)
            path = refs / (object_name(category, oid) + ".png")
            temporary = path.with_suffix(".partial.png")
            normalize(io.BytesIO(blobs[-1]), temporary)
            temporary.replace(path)
            return {**result, "status": "ready", "reference": str(path.relative_to(output))}


def _review(cli, model, image, context, directory, timeout, object_prompt, usage=None):
    prompt = """Review the marked target for initial object reconstruction using only the attached views.
Use the photographs to identify one reconstructable physical unit. Amber corners locate the
search region. A fine amber outline, when present, is a proposed image mask. Cyan samples locate
the target in 3D; magenta samples locate other overlapping scans. The lower row has only corner
ticks so the actual photographed edges and materials remain visible. All marks can be incomplete.
First decide the role of the marked subject. Defer a fixed element of a building service to room
refinement when the observed function and installation support that role, even if its casing is
clearly bounded. An independently used asset may be mounted on a wall; mounting alone is insufficient.
If the proposed class is absent and the marked region describes unrelated scene content, defer the
unsupported detection. A corrected description is justified only when the marks consistently locate
one distinct body at the observed scale and the photos explain the label confusion. Never rescue a
misplaced box by choosing another recognizable object inside it.
If objects overlap, look for a physical
connection between their apparent main parts in a clean view. A single outline, cable, or similarly
colored surfaces touching in projection cannot establish one device. When a loose accessory resting
on another body would give the same appearance, defer unless the target has its own recoverable form.

Check ownership before choosing the nicest-looking object in the region. If cyan has only a
few scattered hits among several already marked bodies, look for an independent surface that those
other bodies cannot explain. Do not switch to a different plausible object in the crop. A flat
surface meeting an upright device can be its base. Require a distinct edge or contact separating
them before treating that surface as another asset; a proposed 2D outline does not establish it.
Start with the main body. If two candidates mark the same body, the one covering its principal
exterior can recover it, even when someone else's marks occur on that exterior. Defer the fragment.
Distinct objects resting on one another can each qualify. A rigid carrier with visible faces and
edges can be recovered under loose clutter; leave its contents and nearby objects out. Infer only
the hidden continuation of the visible exterior. Hidden feet, bases, rear sides, exact support
counts and uncertain device functions alone are not reasons to defer.

Check what a single asset would represent. Furniture and equipment may be individually supported:
if neighboring copies touch, isolate one observed unit by its own frame, footprint and boundaries.
When those independently supported copies would yield the same object reference, uncertain copy
assignment does not prevent generation. Use one real unit, retain the ambiguity in missing_evidence,
and never render the grouped span.
For a row, pile, or set of overlapping sheets, the particular member must instead be uniquely
identified. Never take a representative member of such a group. An image mask cannot turn a group
into one object. If the target fits several adjacent items, or an open spread and separate
overlapping pieces are both plausible, defer. For folded or soft goods reconstructed from a stack,
require a view that separates the body's depth and side or closure from neighboring layers.
The angle legend reports changes in viewing direction relative to the first tile. Four views of
the same exposed face do not confirm hidden depth: look for actual parallax revealing an end face,
a side continuing to the back, or a clear closure away from the adjacent layer. A fold or printed
flap near the visible face alone is insufficient. For a single rigid or otherwise unambiguous body,
limited camera motion alone does not warrant deferral.
Preserve a fitted covering on a recognizable body; do not substitute a loose wrapper for concealed
contents. Do not reinterpret papers held in a rack as the rack, or any mixed contents as their
holder. A different category must still identify the original marked physical subject, not a more
convenient neighboring asset. A bounded rigid retail carton is the carton itself, regardless of the product printed on it.

Explain whether a deferral is due to room scope, an unsupported proposal or ambiguous evidence.
Record the cue that establishes or prevents ownership, observed features and remaining uncertainty
in English. Apply the reference template only after admission and only to the recovered body and
observed features. Do not draw the markers.

Defer: do not generate an image. Return an empty generated_paths list.
Generate: call the native image-generation tool exactly once in this session using the
attached grid and the specification below. Generate one isolated object. Forward the result
with generatedImage(result). Report actual tool-supplied paths, or an empty list if unavailable.
A missing or failed tool must be reported as a failure. Do not substitute an API request,
drawing, rendered proxy, or a defer decision. Do not modify files or delegate.
Return only the requested JSON decision. Input metadata is for identification and tracing.
"""
    prompt += json.dumps(context, allow_nan=False) + "\nReference specification:\n" + object_prompt
    events = run_codex(
        cli,
        model,
        image,
        prompt,
        directory,
        timeout,
        image_generation=True,
        schema=REVIEW_SCHEMA,
        usage=usage,
    )
    review = response(events)
    if not isinstance(review, dict) or set(review) != set(REVIEW_SCHEMA["required"]):
        raise ValueError("Observation review fields do not match schema")
    if review["decision"] not in ("generate", "defer"):
        raise ValueError("Invalid observation review decision")
    if not isinstance(review["reason"], str) or not review["reason"].strip():
        raise ValueError("Observation review requires a reason")
    for key in ("visible_features", "missing_evidence", "generated_paths"):
        if not isinstance(review[key], list) or any(
            not isinstance(value, str) or not value.strip() for value in review[key]
        ):
            raise ValueError(f"Invalid observation review {key}")
    if review["decision"] == "generate" and not review["visible_features"]:
        raise ValueError("Generation requires observed features")
    return review, events

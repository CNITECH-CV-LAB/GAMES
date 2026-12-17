"""Lift SAM3 box-prompted masks into unique multi-view point instances."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial.transform import Rotation

from utils.instance_segmentation import (
    assign_instances,
    box_support_mask,
    canonical_label,
    fit_obb_with_axes,
    merge_overlapping_instances,
    project_visible_points,
    unique_frame_votes,
    upright_obb,
)
from utils.label_names import simple_label
from utils.segmentation_background import (
    estimate_structure,
    remove_structure_leakage,
    seeded_component_mask,
)


def load_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def associate_boxes(raw_path, fused_path, threshold=0.10):
    import torch

    from utils.file_io import read_obb_csv
    from utils.tw.obb import iou_exact7

    raw_rows, fused_rows = load_rows(raw_path), load_rows(fused_path)
    raw = torch.cat(list(read_obb_csv(str(raw_path)).values()), dim=0)
    fused = torch.cat(list(read_obb_csv(str(fused_path)).values()), dim=0)
    assert len(raw) == len(raw_rows) and len(fused) == len(fused_rows)
    # Disjoint bounding spheres have zero IoU for any box rotation. Compute
    # polygon intersections only where the boxes can overlap and labels agree.
    raw_family = np.array([canonical_label(row["name"]) for row in raw_rows])
    fused_family = np.array([canonical_label(row["name"]) for row in fused_rows])
    compatible = raw_family[:, None] == fused_family
    raw_radius = torch.linalg.vector_norm(raw.bb3_diagonal, dim=-1).numpy() / 2
    fused_radius = torch.linalg.vector_norm(fused.bb3_diagonal, dim=-1).numpy() / 2
    delta = raw.bb3_center_world.numpy()[:, None, :] - fused.bb3_center_world.numpy()
    distance = np.linalg.norm(delta, axis=-1)
    i, j = np.nonzero(
        compatible & (distance <= raw_radius[:, None] + fused_radius + 1e-5)
    )
    overlap = np.where(compatible, np.float32(0), np.float32(-1))
    if len(i):
        overlap[i, j] = iou_exact7(raw[i], fused[j], all_pairs=False).numpy()
    best = overlap.argmax(axis=1)
    assignments = {}
    for i, row in enumerate(raw_rows):
        if overlap[i, best[i]] >= threshold:
            assignments[(int(row["time_ns"]), int(row["instance"]))] = int(best[i])
    return assignments, fused_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-cloud", required=True, type=Path)
    parser.add_argument("--rgbd-dir", required=True, type=Path)
    parser.add_argument("--raw-boxes", required=True, type=Path)
    parser.add_argument("--fused-boxes", required=True, type=Path)
    parser.add_argument("--mask-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-views", default=3, type=int)
    parser.add_argument("--min-points", default=30, type=int)
    parser.add_argument(
        "--min-furniture-points",
        default=500,
        type=int,
        help="Reject weak furniture fragments in the 1cm working cloud; use 0 to disable",
    )
    parser.add_argument("--min-mask-quality", default=0.5, type=float)
    parser.add_argument("--min-consistency", default=0.5, type=float)
    parser.add_argument("--min-mean-evidence", default=0.08, type=float)
    parser.add_argument("--relative-margin", default=0.1, type=float)
    parser.add_argument("--mask-erode-pixels", default=1, type=int)
    parser.add_argument("--background-cleanup", action="store_true")
    parser.add_argument(
        "--bbox-orientation",
        choices=("boxer", "pca"),
        default="boxer",
        help="Retain Boxer rotation and fit instance bounds (default), or use PCA",
    )
    parser.add_argument("--wait-for-masks", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    vote_dir = args.output / "votes"
    vote_dir.mkdir(exist_ok=True)
    vertices = PlyData.read(str(args.point_cloud))["vertex"]
    points = np.column_stack([vertices[a] for a in "xyz"]).astype(np.float32)
    assert np.isfinite(points).all()
    point_count = len(points)
    assignments, anchors = associate_boxes(args.raw_boxes, args.fused_boxes)
    labels = [row["name"] for row in anchors]
    centers = np.array(
        [[float(row[f"t{a}_world_object"]) for a in "xyz"] for row in anchors],
        dtype=np.float32,
    )
    sizes = np.array(
        [[float(row[f"scale_{a}"]) for a in "xyz"] for row in anchors], dtype=np.float32
    )
    box_rotations = Rotation.from_quat(
        [
            [
                float(row["qx_world_object"]),
                float(row["qy_world_object"]),
                float(row["qz_world_object"]),
                float(row["qw_world_object"]),
            ]
            for row in anchors
        ]
    ).as_matrix()
    rotations = box_rotations.astype(np.float32)
    frames = json.loads((args.rgbd_dir / "frames.json").read_text())
    config_path = args.output / "vote_config.json"
    config = {
        "version": 4,
        "association": "3D IoU within canonical semantic family",
        "spatial_support": "Boxer anchor plus max(10cm,15% size) padding capped at 25cm",
        "point_cloud": str(args.point_cloud.resolve()),
        "point_cloud_mtime_ns": args.point_cloud.stat().st_mtime_ns,
        "point_count": point_count,
        "camera_manifest_sha256": hashlib.sha256(
            (args.rgbd_dir / "frames.json").read_bytes()
        ).hexdigest(),
        "raw_boxes_sha256": hashlib.sha256(args.raw_boxes.read_bytes()).hexdigest(),
        "fused_boxes_sha256": hashlib.sha256(args.fused_boxes.read_bytes()).hexdigest(),
        "mask_dir": str(args.mask_dir.resolve()),
        "mask_quality": args.min_mask_quality,
        "mask_erosion": args.mask_erode_pixels,
    }
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Vote settings changed; use a fresh output directory")
    elif any(vote_dir.glob("*.npz")):
        raise ValueError("Legacy vote cache lacks negative evidence; use a new output")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    scores = np.zeros((len(anchors), point_count), dtype=np.float32)
    hits = np.zeros((len(anchors), point_count), dtype=np.uint16)
    opportunities = np.zeros((len(anchors), point_count), dtype=np.uint16)
    support = np.array(
        [
            box_support_mask(points, center, size, rotation)
            for center, size, rotation in zip(centers, sizes, rotations)
        ]
    )
    started = time.monotonic()
    print(
        f"Voting: {point_count:,} points, {len(anchors)} candidates, "
        f"{len(frames)} views",
        flush=True,
    )
    for ordinal, frame in enumerate(frames):
        index = int(frame["frame_index"])
        cached = vote_dir / f"frame_{index:05d}.npz"
        if not cached.exists():
            mask_path = args.mask_dir / f"frame_{index:05d}.npz"
            wait_started = time.monotonic()
            while not mask_path.exists():
                if not args.wait_for_masks or time.monotonic() - wait_started > 1800:
                    raise FileNotFoundError(mask_path)
                time.sleep(2)
            with np.load(mask_path) as data:
                height, width = int(data["height"]), int(data["width"])
                assert frame["image_size"] == [width, height]
                masks = np.unpackbits(
                    data["masks_packed"], axis=1, count=height * width
                )
                masks = masks.reshape(-1, height, width).astype(bool)
                quality = data["scores"].copy()
                detection_scores = data["detection_scores"].copy()
                boxes = data["boxes"].copy()
            ids, u, v = project_visible_points(
                points,
                np.array(frame["camera_to_world_cv_source_z_up"], dtype=np.float32),
                np.array(frame["K"], dtype=np.float32),
                width,
                height,
            )
            all_ids, all_instances, all_weights = [], [], []
            opportunity_ids, opportunity_instances = [], []
            for prompt, mask in enumerate(masks):
                anchor = assignments.get((index * 100_000_000, prompt))
                if anchor is None or quality[prompt] < args.min_mask_quality:
                    continue
                x0, y0, x1, y1 = boxes[prompt]
                px, py = max(4, (x1 - x0) * 0.05), max(4, (y1 - y0) * 0.05)
                roi = (
                    (u >= max(0, int(x0 - px)))
                    & (u < min(width, int(x1 + px) + 1))
                    & (v >= max(0, int(y0 - py)))
                    & (v < min(height, int(y1 + py) + 1))
                )
                roi &= support[anchor, ids]
                opportunity_ids.append(ids[roi])
                opportunity_instances.append(
                    np.full(int(roi.sum()), anchor, dtype=np.int32)
                )
                if args.mask_erode_pixels:
                    size = args.mask_erode_pixels * 2 + 1
                    mask = cv2.erode(
                        mask.astype(np.uint8), np.ones((size, size), np.uint8)
                    ).astype(bool)
                selected = ids[mask[v, u] & support[anchor, ids]]
                if not len(selected):
                    continue
                # Rank mask evidence within the padded 3D association support.
                local = (points[selected] - centers[anchor]) @ rotations[anchor]
                outside = np.maximum(np.abs(local) - sizes[anchor] / 2, 0)
                distance = np.linalg.norm(outside, axis=1)
                prior = np.exp(-distance / (0.05 + 0.2 * np.linalg.norm(sizes[anchor])))
                area = max(float(mask.mean()), 1e-5)
                specificity = np.clip((0.2 / area) ** 0.15, 0.7, 1.8)
                weight = (
                    prior * quality[prompt] * detection_scores[prompt] * specificity
                )
                retain = weight >= 0.03
                selected, weight = selected[retain], weight[retain]
                all_ids.append(selected)
                all_instances.append(np.full(len(selected), anchor, dtype=np.int32))
                all_weights.append(weight)
            p, a, w = unique_frame_votes(
                np.concatenate(all_ids) if all_ids else np.empty(0, dtype=int),
                np.concatenate(all_instances)
                if all_instances
                else np.empty(0, dtype=int),
                np.concatenate(all_weights) if all_weights else np.empty(0),
                point_count,
            )
            op = (
                np.concatenate(opportunity_ids)
                if opportunity_ids
                else np.empty(0, dtype=int)
            )
            oa = (
                np.concatenate(opportunity_instances)
                if opportunity_instances
                else np.empty(0, dtype=int)
            )
            op, oa, _ = unique_frame_votes(op, oa, np.ones(len(op)), point_count)
            tmp = cached.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                point_ids=p.astype(np.uint32),
                anchor_ids=a.astype(np.uint16),
                weights=w.astype(np.float16),
                opportunity_points=op.astype(np.uint32),
                opportunity_anchors=oa.astype(np.uint16),
            )
            tmp.replace(cached)
        with np.load(cached) as data:
            p, a, w = (
                data["point_ids"],
                data["anchor_ids"],
                data["weights"].astype(np.float32),
            )
            op, oa = data["opportunity_points"], data["opportunity_anchors"]
        scores[a, p] += w
        hits[a, p] += 1
        opportunities[oa, op] += 1
        status = {
            "state": "voting",
            "completed_frames": ordinal + 1,
            "total_frames": len(frames),
            "elapsed_seconds": round(time.monotonic() - started, 1),
        }
        (args.output / "fusion_status.json").write_text(
            json.dumps(status, indent=2) + "\n"
        )
        print(
            f"Votes {ordinal + 1}/{len(frames)}: "
            f"{len(p):,} point-instance observations",
            flush=True,
        )

    strengths = scores.sum(axis=1)
    assert np.all(hits <= opportunities), "Positive votes lack visibility opportunity"
    consistent_hits = np.where(
        hits >= args.min_consistency * np.maximum(opportunities, 1), hits, 0
    )
    mapping, groups = merge_overlapping_instances(
        consistent_hits, labels, min_views=args.min_views
    )
    del consistent_hits
    representatives = [max(group, key=lambda i: strengths[i]) for group in groups]
    print(
        f"Mask-supported duplicate merge: {len(anchors)} -> {len(groups)} candidates",
        flush=True,
    )
    if len(groups) < len(anchors):
        del scores, hits, opportunities
        scores = np.zeros((len(groups), point_count), dtype=np.float32)
        hits = np.zeros((len(groups), point_count), dtype=np.uint16)
        opportunities = np.zeros((len(groups), point_count), dtype=np.uint16)
        for frame in frames:
            with np.load(
                vote_dir / f"frame_{int(frame['frame_index']):05d}.npz"
            ) as data:
                p, a, w = unique_frame_votes(
                    data["point_ids"],
                    mapping[data["anchor_ids"]],
                    data["weights"].astype(np.float32),
                    point_count,
                )
                op = data["opportunity_points"]
                op, oa, _ = unique_frame_votes(
                    op,
                    mapping[data["opportunity_anchors"]],
                    np.ones(len(op)),
                    point_count,
                )
            scores[a, p] += w
            hits[a, p] += 1
            opportunities[oa, op] += 1
    winners = assign_instances(
        scores,
        hits,
        min_views=args.min_views,
        opportunities=opportunities,
        min_consistency=args.min_consistency,
        min_mean_evidence=args.min_mean_evidence,
        relative_margin=args.relative_margin,
    )
    background_report = None
    if args.background_cleanup:
        planes, normals = estimate_structure(points, args.output)
        winners, background_report = remove_structure_leakage(
            points,
            normals,
            winners,
            planes,
            centers[representatives],
            sizes[representatives],
            rotations[representatives],
            labels=[labels[i] for i in representatives],
        )
        print("Structure cleanup:", json.dumps(background_report), flush=True)
    view_support = np.zeros(point_count, dtype=np.uint16)
    confidence = np.zeros(point_count, dtype=np.float32)
    keep = winners >= 0
    view_support[keep] = hits[winners[keep], np.flatnonzero(keep)]
    confidence[keep] = scores[winners[keep], np.flatnonzero(keep)] / view_support[keep]
    del scores, hits, opportunities

    import open3d as o3d

    instance_ids = np.zeros(point_count, dtype=np.uint32)
    objects = []
    furniture = {
        "chair",
        "armchair",
        "sofa",
        "sofa_bed",
        "futon",
        "beanbag",
        "bench",
        "desk",
        "table",
        "cabinet",
        "file_cabinet",
        "couch",
    }
    for candidate, representative in enumerate(representatives):
        ids = np.flatnonzero(winners == candidate)
        minimum_points = (
            max(args.min_points, args.min_furniture_points)
            if simple_label(labels[representative]) in furniture
            else args.min_points
        )
        if len(ids) < minimum_points:
            continue
        cloud = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(points[ids].astype(float))
        )
        clusters = np.asarray(
            cloud.cluster_dbscan(eps=0.045, min_points=3, print_progress=False)
        )
        good = clusters >= 0
        if good.any():
            counts = np.bincount(clusters[good])
            threshold = max(8, int(counts.max() * 0.005))
            local = (points[ids] - centers[representative]) @ rotations[representative]
            padding = np.maximum(0.05, sizes[representative] * 0.1)
            seeds = (np.abs(local) <= sizes[representative] / 2 + padding).all(axis=1)
            ids = ids[seeded_component_mask(clusters, seeds, threshold)]
        else:
            continue
        if len(ids) < minimum_points:
            continue
        object_id = len(objects) + 1
        instance_ids[ids] = object_id
        objects.append(
            {
                "id": object_id,
                "label": simple_label(labels[representative]),
                "source_label": labels[representative],
                "source_candidate_ids": [int(i + 1) for i in groups[candidate]],
                "source_representative_candidate_id": int(representative + 1),
                "working_point_count": len(ids),
                "obb": (
                    fit_obb_with_axes(points[ids], box_rotations[representative].T)
                    if args.bbox_orientation == "boxer"
                    else upright_obb(points[ids])
                ),
                "obb_fit_method": args.bbox_orientation + "_axes",
                "median_view_support": float(np.median(view_support[ids])),
            }
        )
    confidence[instance_ids == 0] = 0
    view_support[instance_ids == 0] = 0
    np.save(args.output / "working_instance_ids.npy", instance_ids)
    np.save(args.output / "working_view_support.npy", view_support)
    np.save(args.output / "working_mask_confidence.npy", confidence)
    metadata = {
        "working_point_cloud": str(args.point_cloud.resolve()),
        "working_point_count": point_count,
        "frames": len(frames),
        "initial_candidates": len(anchors),
        "merged_candidates": len(groups),
        "instance_count": len(objects),
        "assigned_working_points": int(np.count_nonzero(instance_ids)),
        "minimum_support_views": args.min_views,
        "minimum_mask_quality": args.min_mask_quality,
        "minimum_mask_consistency": args.min_consistency,
        "minimum_mean_evidence": args.min_mean_evidence,
        "minimum_relative_margin": args.relative_margin,
        "mask_erode_pixels": args.mask_erode_pixels,
        "background_cleanup": background_report,
        "bbox_orientation": args.bbox_orientation,
        "mask_association": config["association"],
        "duplicate_merge": "same canonical semantic family only",
        "spatial_support": config["spatial_support"],
        "minimum_furniture_points": args.min_furniture_points,
        "fused_boxes_source": str(args.fused_boxes.resolve()),
        "fused_boxes_sha256": config["fused_boxes_sha256"],
        "point_assignment": (
            "unique highest accumulated visible-mask evidence; 0 is unassigned"
        ),
        "labels_are_automatic_predictions": True,
        "objects": objects,
    }
    (args.output / "instances.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    status.update(
        state="complete",
        instance_count=len(objects),
        assigned_working_points=metadata["assigned_working_points"],
    )
    (args.output / "fusion_status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(
        json.dumps({key: value for key, value in metadata.items() if key != "objects"}),
        flush=True,
    )


if __name__ == "__main__":
    main()

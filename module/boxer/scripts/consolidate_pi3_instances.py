"""Consolidate competing labels for co-located multi-view object hypotheses.

Raw images, cameras, predicted geometry and already assigned point coverage are
preserved. Merged physical identities receive one label, ID and refitted box.
The existing ScanNet++ / sceneGenAgent pipeline rebuilds all exported labels.
"""

import copy
import csv
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from plyfile import PlyData
from scipy.sparse import csr_matrix

from scipy.spatial.transform import Rotation
from scripts.export_scannetpp_instances import save_json
from utils.instance_identity import resolve_boxer_identities, resolve_identities
from utils.instance_segmentation import fit_obb_with_axes, unique_frame_votes

DEFAULT_PREFERRED = [
    "beanbag",
    "sofa",
    "window",
    "cabinet",
    "recessed_light",
    "trash_can",
]
BOXER_PREFERRED = [
    "beanbag",
    "sofa",
    "chair",
    "table_lamp",
    "lamp",
    "window",
    "cabinet",
    "bookcase",
    "shelf",
    "recessed_light",
    "trash_can",
]
IDENTITY_VERSION = 2


def original_box(row):
    rotation = Rotation.from_quat(
        [
            float(row[k])
            for k in (
                "qx_world_object",
                "qy_world_object",
                "qz_world_object",
                "qw_world_object",
            )
        ]
    ).as_matrix()
    return {
        "centroid": [float(row[f"t{axis}_world_object"]) for axis in "xyz"],
        "axesLengths": [float(row[f"scale_{axis}"]) for axis in "xyz"],
        "normalizedAxes": rotation.T.ravel().tolist(),
    }


def mask_evidence(run, metadata):
    """Measure stable support before class competition partitions object surfaces.

    Each physical-hypothesis vote is counted at most once per view. Cached 3D
    mask votes preserve the previous class/spatial association constraints.
    """
    objects, n = metadata["objects"], metadata["working_point_count"]
    lookup = np.full(metadata["initial_candidates"], -1, dtype=int)
    for i, obj in enumerate(objects):
        lookup[np.asarray(obj["source_candidate_ids"]) - 1] = i
    hits = np.zeros((len(objects), n), np.uint16)
    opportunities = np.zeros_like(hits)
    scores = np.zeros((len(objects), n), np.float32)
    views = np.zeros(len(objects), dtype=int)
    caches = sorted((run / "votes").glob("*.npz"))
    if len(caches) != metadata["frames"]:
        raise ValueError(
            "Complete per-view vote caches are required for identity consensus"
        )
    for index, path in enumerate(caches):
        with np.load(path, allow_pickle=False) as data:
            a = lookup[data["anchor_ids"]]
            keep = a >= 0
            p, a, w = unique_frame_votes(
                data["point_ids"][keep],
                a[keep],
                data["weights"][keep].astype(np.float32),
                n,
            )
            hits[a, p] += 1
            scores[a, p] += w
            views += np.bincount(a, minlength=len(objects)) >= 30
            a = lookup[data["opportunity_anchors"]]
            keep = a >= 0
            p, a, _ = unique_frame_votes(
                data["opportunity_points"][keep], a[keep], np.ones(keep.sum()), n
            )
            opportunities[a, p] += 1
        if (index + 1) % 30 == 0:
            print(f"Identity evidence {index + 1}/{len(caches)} views", flush=True)
    support = csr_matrix(
        (
            (hits >= metadata["minimum_support_views"])
            & (
                hits
                >= metadata["minimum_mask_consistency"] * np.maximum(opportunities, 1)
            )
            & (scores >= metadata["minimum_mean_evidence"] * np.maximum(hits, 1))
        ).astype(np.int32)
    )
    return support, views, scores.sum(axis=1)


def consolidate_working_run(base, output, preferred_labels, identity_mode="boxer"):
    source, destination = base / "run", output / "run"
    metadata = json.loads((source / "instances.json").read_text())
    support, views, evidence = mask_evidence(source, metadata)
    objects = metadata["objects"]
    anchors = None
    if identity_mode == "boxer":
        boxes = output / "boxer" / metadata["scene_id"] / "boxer_3dbbs_fused.csv"
        with boxes.open() as file:
            rows = list(csv.DictReader(file))
        anchors = [
            original_box(rows[obj["source_representative_candidate_id"] - 1])
            for obj in objects
        ]
        groups, decisions = resolve_boxer_identities(
            objects, anchors, support, views, evidence, preferred_labels
        )
    else:
        groups, decisions = resolve_identities(
            objects, support, views, evidence, preferred_labels
        )
    del support
    cloud_path = output / "preparation" / Path(metadata["working_point_cloud"]).name
    vertices = PlyData.read(str(cloud_path))["vertex"]
    points = np.column_stack([vertices[axis] for axis in "xyz"]).astype(float)
    old_ids = np.load(source / "working_instance_ids.npy")
    mapping = np.zeros(max(obj["id"] for obj in objects) + 1, np.uint32)
    merged, changes = [], []
    for group in groups:
        representative = objects[group[0]]
        obj = copy.deepcopy(representative)
        obj["id"] = len(merged) + 1
        previous = [objects[i]["id"] for i in group]
        mapping[previous] = obj["id"]
        obj["previous_instance_ids"] = previous
        obj["source_candidate_ids"] = sorted(
            {k for i in group for k in objects[i]["source_candidate_ids"]}
        )
        obj["semantic_hypotheses"] = [
            {
                "label": objects[i]["label"],
                "previous_instance_id": objects[i]["id"],
                "support_views": int(views[i]),
                "accumulated_evidence": float(evidence[i]),
            }
            for i in group
        ]
        obj["semantic_resolution"] = (
            "supported specific label preference, then independent view support"
        )
        if anchors is not None:
            obj["identity_anchor_obb"] = anchors[group[0]]
            obj["identity_anchor_source"] = (
                "original fused Boxer box before SAM3 surface fitting"
            )
        selected = np.isin(old_ids, previous)
        axes = np.asarray(obj["obb"]["normalizedAxes"]).reshape(3, 3)
        obj["obb"] = fit_obb_with_axes(points[selected], axes)
        obj["working_point_count"] = int(selected.sum())
        for stale in [
            "point_cloud",
            "dense_point_count",
            "mesh_vertex_count",
            "semantic_id",
        ]:
            obj.pop(stale, None)
        obj["obb_point_scope"] = (
            "union of observed points belonging to one physical identity"
        )
        merged.append(obj)
        if len(group) > 1:
            changes.append(
                {
                    "new_id": obj["id"],
                    "label": obj["label"],
                    "previous_ids": previous,
                    "previous_labels": [objects[i]["label"] for i in group],
                }
            )
    new_ids = mapping[old_ids]
    np.testing.assert_array_equal(new_ids > 0, old_ids > 0)
    destination.mkdir()
    np.save(destination / "working_instance_ids.npy", new_ids)
    for name in [
        "working_mask_confidence.npy",
        "working_view_support.npy",
        "vote_config.json",
        "structure_planes.json",
    ]:
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)
    shutil.copytree(source / "votes", destination / "votes", copy_function=os.link)
    report = {
        "version": IDENTITY_VERSION,
        "mode": identity_mode,
        "source_pipeline": str(base),
        "instances_before": len(objects),
        "instances_after": len(merged),
        "groups": changes,
        "merge_evidence": decisions,
        "preferred_labels": list(preferred_labels),
        "source_to_new_instance_id": {
            str(obj["id"]): int(mapping[obj["id"]]) for obj in objects
        },
        "assigned_working_points_preserved": True,
        "method": (
            "direct original Boxer anchor identity + multiview evidence; SAM3 refines surfaces; no transitive chaining"
            if anchors is not None
            else "stable multi-view mask containment + comparable co-located geometry; no transitive chaining"
        ),
        "protected": "seat/table, cabinet/sink and sofa/cushion object/part identities stay separate",
    }
    metadata.update(
        objects=merged,
        instance_count=len(merged),
        identity_consensus=report,
        working_point_cloud=str(cloud_path),
        fused_boxes_source=str(
            output / "boxer" / metadata["scene_id"] / "boxer_3dbbs_fused.csv"
        ),
    )
    for stale in [
        "dense_point_count",
        "dense_assigned_points",
        "dense_unassigned_points",
        "mesh_vertices",
        "mesh_triangles",
        "dataset",
        "semantic_classes",
    ]:
        metadata.pop(stale, None)
    save_json(destination / "instances.json", metadata)
    save_json(destination / "identity_consensus.json", report)
    save_json(
        destination / "fusion_status.json",
        {
            "state": "complete",
            "total_frames": metadata["frames"],
            "completed_frames": metadata["frames"],
            "instance_count": len(merged),
            "assigned_working_points": int(np.count_nonzero(new_ids)),
            "identity_consensus": True,
        },
    )
    save_json(
        output / "refinement_source.json",
        {
            "source_pipeline": str(base),
            "reused": [
                "cameras",
                "raw and fused detections",
                "SAM3 votes",
                "predicted mesh",
            ],
            "recomputed": [
                "physical identities",
                "semantic labels",
                "instance bounds",
                "ScanNet++ / sceneGenAgent exports",
            ],
        },
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

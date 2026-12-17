"""Remove redundant semantic instances after Boxer/SAM3 identity consolidation.

Reuses cameras, point geometry, detections, masks and the predicted mesh. All
exported IDs, boxes, annotations, previews and sceneGenAgent inputs are rebuilt.
"""

import copy
import hashlib
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from plyfile import PlyData

from scripts.export_scannetpp_instances import save_json
from utils.instance_segmentation import fit_obb_with_axes
from utils.semantic_overlap import OVERLAP_VERSION, OverlapConfig, suppress_overlaps


def cleanup_signature(pipeline, config):
    run = Path(pipeline) / "run"
    cloud = Path(
        json.loads((run / "instances.json").read_text())["working_point_cloud"]
    )
    return dict(
        version=OVERLAP_VERSION,
        config=asdict(config),
        source_cloud=dict(
            path=str(cloud),
            size=cloud.stat().st_size,
            mtime_ns=cloud.stat().st_mtime_ns,
        ),
        source_metadata_sha256=hashlib.sha256(
            (run / "instances.json").read_bytes()
        ).hexdigest(),
        source_ids_sha256=hashlib.sha256(
            (run / "working_instance_ids.npy").read_bytes()
        ).hexdigest(),
    )


def cleanup_working_run(base, output, config):
    source, destination = base / "run", output / "run"
    metadata = json.loads((source / "instances.json").read_text())
    working = output / "preparation" / Path(metadata["working_point_cloud"]).name
    vertices = PlyData.read(str(working))["vertex"].data
    points = np.column_stack([vertices[a] for a in "xyz"])
    ids = np.load(source / "working_instance_ids.npy")
    new_ids, survivors, report = suppress_overlaps(
        metadata["objects"], points, ids, config
    )
    signature = cleanup_signature(base, config)
    destination.mkdir()
    np.save(destination / "working_instance_ids.npy", new_ids)
    objects = []
    for original in survivors:
        obj = copy.deepcopy(original)
        obj["previous_instance_id"] = original["id"]
        obj["id"] = len(objects) + 1
        selected = new_ids == obj["id"]
        obj["working_point_count"] = int(selected.sum())
        obj["obb"] = fit_obb_with_axes(
            points[selected], np.asarray(obj["obb"]["normalizedAxes"]).reshape(3, 3)
        )
        obj["obb_point_scope"] = (
            "surviving semantic instance and nearby supported transferred points"
        )
        for name in [
            "point_cloud",
            "dense_point_count",
            "mesh_vertex_count",
            "semantic_id",
        ]:
            obj.pop(name, None)
        objects.append(obj)
    for name in ["working_mask_confidence.npy", "working_view_support.npy"]:
        values = np.load(source / name)
        values[new_ids == 0] = 0
        np.save(destination / name, values)
    for name in [
        "vote_config.json",
        "structure_planes.json",
        "identity_consensus.json",
    ]:
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)
    if (source / "votes").is_dir():
        shutil.copytree(source / "votes", destination / "votes", copy_function=os.link)
    metadata.update(
        objects=objects,
        instance_count=len(objects),
        working_point_cloud=str(working),
        assigned_working_points=int(np.count_nonzero(new_ids)),
        overlap_cleanup=report,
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
    save_json(
        destination / "overlap_cleanup.json",
        {**report, "source_pipeline": str(base), "signature": signature},
    )
    save_json(destination / "overlap_cleanup_config.json", signature)
    save_json(
        destination / "fusion_status.json",
        dict(
            state="complete",
            total_frames=metadata["frames"],
            completed_frames=metadata["frames"],
            instance_count=len(objects),
            assigned_working_points=int(np.count_nonzero(new_ids)),
            semantic_overlap_cleanup=True,
        ),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

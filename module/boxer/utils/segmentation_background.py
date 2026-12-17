"""Estimate structural surfaces and remove background leakage from instances."""

import json
from pathlib import Path

import numpy as np


def select_structure_planes(candidates, lower_height, sample_count):
    """Select low horizontal surfaces and substantial boundary-wall planes."""
    floors, walls = [], []
    for item in candidates:
        plane = np.asarray(item["plane"], dtype=float)
        if abs(plane[2]) > 0.98:
            if item["center"][2] <= lower_height + 0.2 and item["area_m2"] >= 2:
                floors.append(item)
        elif (
            abs(plane[2]) < 0.08
            and max(abs(plane[0]), abs(plane[1])) > 0.98
            and item["count"] >= max(1500, sample_count * 0.015)
            and item["span"][2] >= 1.5
            and item["area_m2"] >= 2
            and item["one_side_fraction"] >= 0.9
        ):
            walls.append(item)
    if not floors:
        raise ValueError("No supported floor surface found; refusing a height cutoff")
    return floors, walls


def estimate_structure(points, output):
    """Fit planes and local normals from the reconstructed cloud, without labels."""
    import open3d as o3d
    from scipy.spatial import ConvexHull

    output = Path(output)
    plane_path, normal_path = (
        output / "structure_planes.json",
        output / "surface_normals.npy",
    )
    if plane_path.exists() and normal_path.exists():
        planes = json.loads(plane_path.read_text())
        normals = np.load(normal_path)
        assert normals.shape == points.shape
        return planes, normals
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(float)))
    sample = cloud.voxel_down_sample(0.04)
    sample_points = np.asarray(sample.points)
    remaining = sample
    candidates = []
    o3d.utility.random.seed(17)
    for _ in range(16):
        if len(remaining.points) < 1000:
            break
        model, inliers = remaining.segment_plane(
            distance_threshold=0.012,
            ransac_n=3,
            num_iterations=1500,
            probability=0.999,
        )
        selected = np.asarray(remaining.points)[inliers]
        plane = np.array(model)
        plane /= np.linalg.norm(plane[:3])
        _, _, basis = np.linalg.svd(plane[:3].reshape(1, 3))
        area = ConvexHull(selected @ basis[1:].T).volume
        signed = sample_points @ plane[:3] + plane[3]
        candidates.append(
            {
                "plane": plane.tolist(),
                "count": len(inliers),
                "area_m2": float(area),
                "center": np.median(selected, axis=0).tolist(),
                "span": np.ptp(selected, axis=0).tolist(),
                "one_side_fraction": float(
                    max((signed >= -0.04).mean(), (signed <= 0.04).mean())
                ),
            }
        )
        remaining = remaining.select_by_index(inliers, invert=True)
    floors, walls = select_structure_planes(
        candidates, float(np.quantile(sample_points[:, 2], 0.03)), len(sample_points)
    )
    print(
        f"Estimated {len(floors)} floor planes and {len(walls)} wall planes", flush=True
    )
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=0.035, max_nn=30)
    )
    cloud.normalize_normals()
    normals = np.asarray(cloud.normals).astype(np.float32)
    planes = {
        "method": "unlabeled cloud RANSAC planes and local surface normals",
        "sample_count": len(sample_points),
        "floors": floors,
        "walls": walls,
    }
    plane_path.write_text(json.dumps(planes, indent=2) + "\n")
    np.save(normal_path, normals)
    return planes, normals


def surface_mask(points, normals, planes, tolerance=0.025, min_alignment=0.9):
    result = np.zeros(len(points), dtype=bool)
    for item in planes:
        plane = np.asarray(item["plane"], dtype=np.float32)
        distance = np.abs(points @ plane[:3] + plane[3])
        alignment = np.abs(normals @ plane[:3])
        result |= (distance <= tolerance) & (alignment >= min_alignment)
    return result


def remove_structure_leakage(
    points,
    normals,
    winners,
    planes,
    centers,
    sizes,
    rotations,
    box_padding=0.025,
    labels=None,
):
    """Abstain on floor surfaces and walls outside the candidate's 3D footprint.

    Local normal agreement preserves vertical legs near the floor. Wall-mounted
    objects keep surface points within their 3D box, even if coplanar with a wall.
    """
    result = winners.copy()
    floor = surface_mask(points, normals, planes["floors"])
    floor_removed = (result >= 0) & floor
    result[floor_removed] = -1
    # Reconstructed walls can have noisy local normals around openings. Their
    # fitted geometry is still evidence of background for furniture masks.
    wall = surface_mask(
        points, normals, planes["walls"], tolerance=0.03, min_alignment=0
    )
    wall_removed = np.zeros(len(points), dtype=bool)
    planar_wall_objects = {"window", "door", "bulletin_board", "corkboard"}
    for candidate in range(len(centers)):
        ids = np.flatnonzero((result == candidate) & wall)
        if not len(ids):
            continue
        local = (points[ids] - centers[candidate]) @ rotations[candidate]
        outside = (np.abs(local) > sizes[candidate] / 2 + box_padding).any(axis=1)
        # Furniture silhouettes can include the wall visible through open backs
        # and gaps. A box containing that wall is not foreground evidence.
        if labels is not None and labels[candidate] not in planar_wall_objects:
            outside[:] = True
        wall_removed[ids[outside]] = True
    result[wall_removed] = -1
    return result, {
        "floor_points_rejected": int(floor_removed.sum()),
        "wall_points_rejected": int(wall_removed.sum()),
    }


def seeded_component_mask(clusters, seed_points, min_cluster_size):
    """Keep coherent components connected to the candidate's spatial seed."""
    valid = clusters >= 0
    if not valid.any():
        return np.zeros(len(clusters), dtype=bool)
    counts = np.bincount(clusters[valid])
    seed_counts = np.bincount(clusters[valid & seed_points], minlength=len(counts))
    retained = np.flatnonzero((counts >= min_cluster_size) & (seed_counts >= 3))
    return np.isin(clusters, retained)

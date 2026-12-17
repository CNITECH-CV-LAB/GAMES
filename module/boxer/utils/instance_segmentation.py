"""Geometry and voting helpers for multi-view instance segmentation."""

import numpy as np
from scipy.sparse import csr_matrix


def project_visible_points(
    points, camera_to_world, K, width, height, depth_tolerance=0.025, cell_size=2
):
    """Project world points and keep points close to the nearest cell surface.

    A small depth tolerance accommodates reconstruction noise. Camera axes are
    OpenCV and poses are camera-to-world; returned IDs index the input points.
    """
    camera = (points - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
    keep = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0.05)
    ids = np.flatnonzero(keep)
    camera = camera[keep]
    uv = camera @ K.T
    uv = np.floor(uv[:, :2] / uv[:, 2:] + 0.5).astype(np.int64)
    keep = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    ids, uv, depth = ids[keep], uv[keep], camera[keep, 2]
    columns = (width + cell_size - 1) // cell_size
    rows = (height + cell_size - 1) // cell_size
    cells = (uv[:, 1] // cell_size) * columns + uv[:, 0] // cell_size
    zbuffer = np.full(rows * columns, np.inf, dtype=np.float32)
    np.minimum.at(zbuffer, cells, depth)
    keep = depth <= zbuffer[cells] + depth_tolerance + 0.005 * depth
    return ids[keep], uv[keep, 0], uv[keep, 1]


def unique_frame_votes(point_ids, instance_ids, weights, point_count):
    """Count each (point, instance) once per view, keeping its strongest mask."""
    if not len(point_ids):
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )
    keys = instance_ids.astype(np.int64) * point_count + point_ids
    order = np.argsort(keys)
    keys, weights = keys[order], weights[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    maxima = np.maximum.reduceat(weights, starts)
    keys = keys[starts]
    return keys % point_count, (keys // point_count).astype(np.int32), maxima


def canonical_label(label):
    from utils.label_names import simple_label

    label = simple_label(label)
    aliases = {
        "monitor_(computer_equipment) computer_monitor": "monitor",
        "computer_keyboard": "keyboard",
        "mouse_(computer_equipment)": "mouse",
        "bookcase": "bookshelf",
        "desk": "table",
        "bulletin_board": "board",
        "corkboard": "board",
        "couch": "sofa",
    }
    return aliases.get(label, label)


def box_support_mask(
    points, center, size, rotation, min_padding=0.10, padding_ratio=0.15
):
    """Allow SAM boundaries to exceed a metric 3D anchor by a finite margin.

    Rotation columns are Boxer local axes in world coordinates. A soft distance
    score alone allowed isolated distant mask surfaces to expand instance bounds.
    The padding accommodates registration/noisy predictions; it is not the final
    bounding box, which is fitted to the surviving instance points.
    """
    padding = np.clip(np.asarray(size) * padding_ratio, min_padding, 0.25)
    local = (np.asarray(points) - center) @ rotation
    return (np.abs(local) <= np.asarray(size) / 2 + padding).all(axis=1)


def merge_overlapping_instances(
    hits, labels, min_views=2, same_class_iou=0.6, cross_class_iou=None
):
    """Merge duplicate candidates by overlap of their observed 3D mask support."""
    support = csr_matrix((hits >= min_views).astype(np.int32))
    intersection = (support @ support.T).toarray()
    sizes = np.asarray(support.sum(axis=1)).reshape(-1)
    union = sizes[:, None] + sizes[None, :] - intersection
    iou = np.divide(
        intersection, union, out=np.zeros_like(union, dtype=float), where=union > 0
    )
    parent = list(range(len(labels)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(labels)):
        for b in range(a + 1, len(labels)):
            same = canonical_label(labels[a]) == canonical_label(labels[b])
            if not same and cross_class_iou is None:
                continue
            threshold = same_class_iou if same else cross_class_iou
            if sizes[a] >= 30 and sizes[b] >= 30 and iou[a, b] >= threshold:
                parent[find(b)] = find(a)
    components = {}
    for i in range(len(labels)):
        components.setdefault(find(i), []).append(i)
    groups = list(components.values())
    mapping = np.empty(len(labels), dtype=np.int32)
    for i, members in enumerate(groups):
        mapping[members] = i
    return mapping, groups


def assign_instances(
    scores,
    hits,
    min_views=2,
    opportunities=None,
    min_consistency=0.0,
    min_mean_evidence=0.0,
    relative_margin=0.0,
):
    """Assign a unique instance by accumulated evidence, or -1 if unsupported."""
    eligible = hits >= min_views
    if opportunities is not None:
        eligible &= hits >= min_consistency * np.maximum(opportunities, 1)
    if min_mean_evidence:
        eligible &= scores >= min_mean_evidence * np.maximum(hits, 1)
    scores = np.where(eligible, scores, -np.inf)
    winners = scores.argmax(axis=0).astype(np.int32)
    confidence = scores[winners, np.arange(scores.shape[1])]
    winners[~np.isfinite(confidence) | (confidence <= 0)] = -1
    if relative_margin and scores.shape[0] > 1:
        runner_up = np.partition(scores, -2, axis=0)[-2]
        finite = np.isfinite(confidence) & np.isfinite(runner_up)
        ambiguous = np.zeros(len(confidence), dtype=bool)
        ambiguous[finite] = (
            confidence[finite] - runner_up[finite]
            < relative_margin * confidence[finite]
        )
        winners[ambiguous] = -1
    return winners


def upright_obb(points):
    """Fit a Z-up PCA box and return ScanNet++'s row-major normalized axes."""
    if not len(points):
        raise ValueError("Cannot fit an empty instance")
    if len(points) >= 3:
        covariance = np.cov(points[:, :2].T)
        _, vectors = np.linalg.eigh(covariance)
        direction = vectors[:, -1]
    else:
        direction = np.array([1.0, 0.0])
    x = np.r_[direction, 0.0]
    y = np.array([-x[1], x[0], 0.0])
    axes = np.array([x, y, [0.0, 0.0, 1.0]])
    return fit_obb_with_axes(points, axes)


def obb_from_local_bounds(low, high, axes):
    """Build a box from bounds in fixed row-major world-space local axes."""
    axes = np.asarray(axes, dtype=float)
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    if (
        axes.shape != (3, 3)
        or low.shape != (3,)
        or high.shape != (3,)
        or not np.isfinite(np.r_[axes.ravel(), low, high]).all()
        or np.any(high < low)
        or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(axes), 1, atol=1e-6)
    ):
        raise ValueError("Expected finite bounds and orthonormal right-handed axes")
    center = ((low + high) / 2) @ axes
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    corners = (signs * (high - low) / 2) @ axes + center
    return {
        "centroid": center.tolist(),
        "axesLengths": (high - low).tolist(),
        "normalizedAxes": axes.reshape(-1).tolist(),
        "min": corners.min(axis=0).tolist(),
        "max": corners.max(axis=0).tolist(),
    }


def fit_obb_with_axes(points, axes):
    """Fit center/extents to points without changing supplied Boxer rotation.

    Each row of axes is a local axis expressed in the Z-up world. Axis order
    and signs are preserved; the fit does not guess an object's semantic front.
    """
    points = np.asarray(points, dtype=float)
    axes = np.asarray(axes, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("Expected a nonempty Nx3 instance point cloud")
    local = points @ axes.T
    low, high = local.min(axis=0), local.max(axis=0)
    return obb_from_local_bounds(low, high, axes)


def expand_obb_to_points(obb, points):
    """Include dense points while retaining the fitted working-cloud bounds."""
    axes = np.asarray(obb["normalizedAxes"], dtype=float).reshape(3, 3)
    center = np.asarray(obb["centroid"], dtype=float) @ axes.T
    half_size = np.asarray(obb["axesLengths"], dtype=float) / 2
    if not len(points):
        return obb_from_local_bounds(center - half_size, center + half_size, axes)
    local = np.asarray(points, dtype=float) @ axes.T
    return obb_from_local_bounds(
        np.minimum(center - half_size, local.min(0)),
        np.maximum(center + half_size, local.max(0)),
        axes,
    )


def validate_segment_assignment(segment_ids, groups, semantic_labels, class_names):
    """Check per-vertex semantic agreement and unique segment ownership."""
    if len(segment_ids) != len(semantic_labels):
        raise ValueError("Segment and semantic vertex counts differ")
    owners, classes = {}, {}
    for group in groups:
        if group["label"] not in class_names:
            raise ValueError("Unknown semantic class: " + group["label"])
        for segment in group["segments"]:
            if segment in owners:
                raise ValueError("Segment assigned to multiple instances")
            owners[segment] = group["objectId"]
            classes[segment] = class_names.index(group["label"])
    unique, inverse = np.unique(segment_ids, return_inverse=True)
    expected = []
    for segment in unique:
        if segment == 0:
            expected.append(-100)
        elif int(segment) not in classes:
            raise ValueError("Non-background segment has no instance annotation")
        else:
            expected.append(classes[int(segment)])
    if not np.array_equal(np.asarray(expected)[inverse], semantic_labels):
        raise ValueError("Semantic labels disagree with instance annotations")
    if not set(owners).issubset(set(unique.tolist())):
        raise ValueError("Annotation references a segment absent from the mesh")

"""Apply fixed-lattice trilinear deformation, preserve native coordinates and check distortion."""

import itertools

import numpy as np
from scipy.spatial.transform import Rotation

from .write_deformed_mesh import measure_deformation


def transform_points(points, matrix):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def delta_matrix(parameters, center):
    rotation = Rotation.from_euler("xyz", parameters[3:6]).as_matrix()
    linear = np.exp(parameters[6]) * rotation
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = center + parameters[:3] - linear @ center
    return matrix


def cage_weights(points, lower, upper, grid_size=4, *, derivatives=False):
    points = np.asarray(points, float)
    span = np.asarray(upper) - lower
    if np.any(span <= 0) or grid_size < 2:
        raise ValueError("Cage needs nonzero extents and at least two nodes per axis")
    coordinates = (points - lower) / span * (grid_size - 1)
    if np.any(coordinates < -1e-8) or np.any(coordinates > grid_size - 1 + 1e-8):
        raise ValueError("Points outside fixed cage")
    base = np.minimum(np.floor(coordinates).astype(int), grid_size - 2)
    fraction = coordinates - base
    weights = np.zeros((len(points), grid_size**3))
    gradients = np.zeros((len(points), grid_size**3, 3)) if derivatives else None
    rows = np.arange(len(points))
    for corner in itertools.product((0, 1), repeat=3):
        corner = np.asarray(corner)
        factors = np.where(corner, fraction, 1 - fraction)
        index = np.ravel_multi_index((base + corner).T, (grid_size,) * 3)
        weights[rows, index] = factors.prod(axis=1)
        if derivatives:
            for axis in range(3):
                gradients[rows, index, axis] = (
                    (2 * corner[axis] - 1)
                    * (grid_size - 1)
                    / span[axis]
                    * factors[:, np.arange(3) != axis].prod(axis=1)
                )
    return weights, gradients


def cage_edges(grid_size):
    edges = []
    for coordinate in itertools.product(range(grid_size), repeat=3):
        for axis in range(3):
            if coordinate[axis] < grid_size - 1:
                neighbor = list(coordinate)
                neighbor[axis] += 1
                edges.append(
                    (
                        np.ravel_multi_index(coordinate, (grid_size,) * 3),
                        np.ravel_multi_index(neighbor, (grid_size,) * 3),
                    )
                )
    return np.asarray(edges)


def evaluate_cage_deformation(vertices, faces, matrix, lower, upper, controls, grid_size=4):
    weights, gradients = cage_weights(vertices, lower, upper, grid_size, derivatives=True)
    inverse = np.linalg.inv(matrix[:3, :3])
    offsets = weights @ controls
    changed = (vertices + offsets @ inverse.T).astype("<f4").astype(float)
    derivative = np.einsum("ka,nkb->nab", controls, gradients)
    jacobian = np.eye(3)[None] + np.einsum("ab,nbc->nac", inverse, derivative)
    base_world = transform_points(vertices, matrix)
    changed_world = transform_points(changed, matrix)
    world_jacobian = np.einsum("ab,nbc,cd->nad", matrix[:3, :3], jacobian, inverse)
    report = measure_deformation(base_world, changed_world, faces, world_jacobian)
    grid = controls.reshape((grid_size,) * 3 + (3,))
    column_bounds = [
        np.linalg.norm(np.diff(grid, axis=axis), axis=-1).max()
        * (grid_size - 1)
        / (upper[axis] - lower[axis])
        for axis in range(3)
    ]
    bound = float(np.linalg.norm(column_bounds) * np.linalg.norm(inverse, ord=2))
    size = float(np.ptp(base_world, axis=0).max())
    passed = (
        bound < 0.5
        and report["max_displacement"] <= 0.10 * size
        and report["stretch_min"] >= 0.75
        and report["stretch_max"] <= 1.25
        and report["edge_ratio_min"] >= 0.8
        and report["edge_ratio_max"] <= 1.25
        and report["normal_cosine_min"] >= 0.8
        and report["jacobian_det_min"] > 0
        and report["new_degenerate_faces"] == 0
    )
    report.update(
        geometry_passed=bool(passed),
        displacement_lipschitz_bound=bound,
        max_displacement_mm=report["max_displacement"] * 1000,
        displacement_limit_m=0.10 * size,
    )
    return changed, jacobian, report


def prepare_control_cage(vertices):
    lower, upper = vertices.min(0), vertices.max(0)
    size = float(np.ptp(vertices, axis=0).max())
    padding = np.maximum((upper - lower) * 0.03, size * 0.01)
    lower, upper = lower - padding, upper + padding
    nodes = np.array(
        list(itertools.product(*[np.linspace(lower[a], upper[a], 4) for a in range(3)]))
    )
    center = (vertices.min(0) + vertices.max(0)) / 2
    rest = {
        "grid_size": 4,
        "lower_native": lower.tolist(),
        "upper_native": upper.tolist(),
        "native_longest_side": size,
        "nodes_native": nodes.tolist(),
        "nodes_normalized": ((nodes - center) / size).tolist(),
        "edges": cage_edges(4).tolist(),
        "coordinate_system": "native GLB Y-up; offsets normalized by native longest side",
    }
    editable = {
        "pose": {
            "translation_world_m": [0.0, 0.0, 0.0],
            "rotation_world_xyz_deg": [0.0, 0.0, 0.0],
            "uniform_scale": 1.0,
        },
        "node_offsets_normalized": {},
        "protected_nodes": [],
        "regions": [],
        "reason": "Unedited; inspect the photographs, scan and model.",
    }
    return rest, editable


def apply_control_cage(vertices, faces, initial, rest, editable):
    pose = editable["pose"]
    translation = np.asarray(pose["translation_world_m"], float)
    rotation = np.asarray(pose["rotation_world_xyz_deg"], float)
    scale = float(pose["uniform_scale"])
    if (
        translation.shape != (3,)
        or rotation.shape != (3,)
        or not np.isfinite(np.r_[translation, rotation, scale]).all()
    ):
        raise ValueError("Invalid translation, rotation or scale")
    if scale <= 0:
        raise ValueError("Scale must be finite and positive")
    if np.any(abs(translation) > 0.3) or np.any(abs(rotation) > [25, 25, 180]):
        raise ValueError("Pose exceeds the allowed range")
    count = rest["grid_size"] ** 3
    local_offsets = np.zeros((count, 3))
    for key, value in editable["node_offsets_normalized"].items():
        if not key.isdigit() or str(int(key)) != key or not 0 <= int(key) < count:
            raise ValueError(f"Unknown control node {key}")
        offset = np.asarray(value, float)
        if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > 0.15:
            raise ValueError("Node displacement exceeds 15% of native longest side or is invalid")
        local_offsets[int(key)] = offset * rest["native_longest_side"]
    protected = editable["protected_nodes"]
    if any(type(index) is not int or not 0 <= index < count for index in protected):
        raise ValueError("Invalid protected node")
    if protected and np.any(local_offsets[protected] != 0):
        raise ValueError("Protected node moved")
    if not isinstance(editable["reason"], str) or not editable["reason"].strip():
        raise ValueError("Record the observations supporting the edit")
    center = transform_points(((vertices.min(0) + vertices.max(0)) / 2)[None], initial)[0]
    matrix = delta_matrix(np.r_[translation, np.radians(rotation), np.log(scale)], center) @ initial
    world_offsets = local_offsets @ matrix[:3, :3].T
    changed, jacobian, report = evaluate_cage_deformation(
        vertices,
        faces,
        matrix,
        np.asarray(rest["lower_native"]),
        np.asarray(rest["upper_native"]),
        world_offsets,
        rest["grid_size"],
    )
    report.update(
        controller="astra_direct_control_cage_edit",
        automatic_optimization=False,
        topology_preserved=True,
        protected_nodes=protected,
        edited_nodes=np.flatnonzero(np.linalg.norm(local_offsets, axis=1) > 0).tolist(),
        hidden_region_guarantee="Smooth deformation and local distortion are bounded; hidden geometry is unverified.",
    )
    return changed, jacobian, matrix, report

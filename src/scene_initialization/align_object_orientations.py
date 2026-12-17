"""Estimate object yaw in a calibrated Z-up scene and verify proposals on fixed observations."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Basis of the official Orient Anything camera relative to OpenCV camera coordinates.
ORIENT_TO_CV = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])


def wrap_angle(angle):
    """Wrap a yaw in radians to the half-open interval [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def validate_rotation(matrix):
    """Reject scale, shear and reflections before mapping a proposal into world coordinates."""
    matrix = np.asarray(matrix, dtype=float)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(matrix), 1, atol=1e-5)
    ):
        raise ValueError("Expected a right-handed orthonormal 3x3 rotation")
    return matrix


def orient_angles_to_matrix(angles_degrees):
    """Decode official azimuth, elevation and roll in degrees as Rx(roll) Ry(elevation) Rz(-azimuth)."""
    angles = np.asarray(angles_degrees, float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("Expected finite azimuth, elevation and roll")
    azimuth, elevation, roll = np.deg2rad(angles)
    return (
        Rotation.from_rotvec([roll, 0, 0]).as_matrix()
        @ Rotation.from_rotvec([0, elevation, 0]).as_matrix()
        @ Rotation.from_rotvec([0, 0, -azimuth]).as_matrix()
    )


def relative_rotation_to_world(angles_degrees, camera_to_world):
    """Convert the rendered-to-observed active rotation into the calibrated world frame."""
    relative = orient_angles_to_matrix(angles_degrees)
    camera_rotation = validate_rotation(np.asarray(camera_to_world)[:3, :3])
    basis = camera_rotation @ ORIENT_TO_CV
    return basis @ relative @ basis.T


def project_world_yaw(matrix):
    """Return world yaw and the discarded tilt angle, both in radians."""
    matrix = validate_rotation(matrix)
    yaw = float(np.arctan2(matrix[1, 0] - matrix[0, 1], matrix[0, 0] + matrix[1, 1]))
    residual = Rotation.from_matrix(
        Rotation.from_rotvec([0, 0, -yaw]).as_matrix() @ matrix
    ).magnitude()
    return yaw, float(residual)


def fuse_world_yaws(yaws, weights, symmetry_order=1, threshold=np.deg2rad(25)):
    """Fuse weighted yaw estimates modulo symmetry, rejecting competing directions."""
    if symmetry_order not in (1, 2, 4):
        raise ValueError("Expected discrete symmetry order 1, 2 or 4")
    values, weights = np.asarray(yaws, float), np.asarray(weights, float)
    if values.size == 0 or values.shape != weights.shape or not np.isfinite(values).all():
        raise ValueError("Invalid multiview angles")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Reliability weights must be finite and positive")
    distances = np.abs(wrap_angle((values[:, None] - values) * symmetry_order)) / symmetry_order
    supports = (distances <= threshold) @ weights
    medoid = max(range(len(values)), key=lambda i: (supports[i], -float(distances[i] @ weights)))
    competing = [
        i
        for i in range(len(values))
        if distances[medoid, i] > 2 * threshold and supports[i] >= supports[medoid] * 0.9
    ]
    if competing:
        raise ValueError("Two separated orientation clusters have comparable support")
    broad = distances[medoid] <= threshold
    local = distances[medoid, broad]
    adaptive = min(float(threshold), max(np.deg2rad(5), 3 * 1.4826 * float(np.median(local))))
    inliers = distances[medoid] <= adaptive
    phase = np.sum(weights[inliers] * np.exp(1j * values[inliers] * symmetry_order))
    concentration = abs(phase) / weights[inliers].sum()
    if concentration < 0.25 or weights[inliers].sum() < weights.sum() * 0.5:
        raise ValueError("No reliable multiview yaw consensus")
    mean = np.angle(phase) / symmetry_order
    candidates = [
        float(wrap_angle(mean + i * 2 * np.pi / symmetry_order)) for i in range(symmetry_order)
    ]
    return {
        "candidates": sorted(candidates, key=abs),
        "inliers": inliers.tolist(),
        "concentration": float(concentration),
        "support_weight_fraction": float(weights[inliers].sum() / weights.sum()),
        "outlier_threshold_deg": float(np.degrees(adaptive)),
        "distances_from_medoid_deg": np.degrees(distances[medoid]).tolist(),
        "medoid_rad": float(values[medoid]),
    }


def pose_passes_acceptance(geometry, collision_policy="enforce", contact_tolerance_m=0.005):
    """Apply the selected collision policy while retaining the support and descendant checks."""
    if collision_policy not in ("enforce", "report_only"):
        raise ValueError("Unknown collision policy")
    if geometry["valid"]:
        return True
    if collision_policy == "enforce" or not geometry.get("collisions"):
        return False
    required = ("support_gap_m", "support_center_error_m", "follow_transform_errors")
    if any(key not in geometry for key in required):
        return False
    gap, center = geometry["support_gap_m"], geometry["support_center_error_m"]
    return bool(
        np.isfinite(gap)
        and abs(gap) <= contact_tolerance_m
        and np.isfinite(center)
        and 0 <= center < 1e-6
        and not geometry["follow_transform_errors"]
    )


def crop_object_box(image, bbox, margin=0.1, size=518):
    """Crop only pixels inside the half-open box, pad to square and return the image-to-crop matrix."""
    values = np.asarray(bbox, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or margin < 0 or size < 28:
        raise ValueError("Invalid crop settings")
    left, top, right, bottom = values
    if right <= left or bottom <= top:
        raise ValueError("Bounding box has zero area")
    if right <= 0 or bottom <= 0 or left >= image.width or top >= image.height:
        raise ValueError("Bounding box lies outside the image")
    left, top = math.floor(left), math.floor(top)
    right, bottom = math.ceil(right), math.ceil(bottom)
    width, height = right - left, bottom - top
    side = max(1, math.ceil(max(width, height) * (1 + 2 * margin)))
    padding_x, padding_y = (side - width) // 2, (side - height) // 2
    x, y = left - padding_x, top - padding_y
    square = Image.new("RGB", (side, side), "white")
    region = (max(0, left), max(0, top), min(image.width, right), min(image.height, bottom))
    if "A" in image.getbands():
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), rgba)
    square.paste(image.convert("RGB").crop(region), (region[0] - x, region[1] - y))
    scale = size / side
    transform = [[scale, 0, -scale * x], [0, scale, -scale * y], [0, 0, 1]]
    return square.resize((size, size), Image.Resampling.BICUBIC), transform


def select_diverse_orientation_views(
    candidates, max_views=12, min_separation_deg=5, min_quality_ratio=0.7, min_box_coverage=0.8
):
    if max_views < 2 or not 0 <= min_separation_deg < 180 or not 0 < min_quality_ratio <= 1:
        raise ValueError("Invalid orientation view selection settings")
    best = max((view["score"] for view in candidates), default=0)
    pool, exclusions = [], []
    for raw in candidates:
        view = dict(raw)
        reason = (
            "low_quality"
            if view["score"] <= 0 or view["score"] < best * min_quality_ratio
            else "incomplete_box"
            if view["box_coverage"] < min_box_coverage
            else None
        )
        if reason:
            exclusions.append({"frame_id": view["frame_id"], "reason": reason})
        else:
            direction = np.asarray(view["view_direction"], float)
            if (
                direction.shape != (3,)
                or not np.isfinite(direction).all()
                or not np.isclose(np.linalg.norm(direction), 1, atol=1e-5)
            ):
                raise ValueError("Expected a finite unit viewing direction")
            pool.append(view)
    pool.sort(key=lambda view: (-view["score"], view["frame_id"]))
    selected = []
    while pool and len(selected) < max_views:
        if not selected:
            chosen = pool[0]
            separation = None
        else:

            def separation_of(view):
                return min(
                    float(
                        np.degrees(
                            np.arccos(
                                np.clip(
                                    np.dot(view["view_direction"], old["view_direction"]), -1, 1
                                )
                            )
                        )
                    )
                    for old in selected
                )

            chosen = max(
                pool, key=lambda view: (separation_of(view), view["score"], -view["frame_id"])
            )
            separation = separation_of(chosen)
            if separation < min_separation_deg:
                break
        chosen["min_selected_separation_deg"] = separation
        selected.append(chosen)
        pool = [view for view in pool if view["frame_id"] != chosen["frame_id"]]
    for view in pool:
        exclusions.append(
            {
                "frame_id": view["frame_id"],
                "reason": "view_limit"
                if len(selected) >= max_views
                else "near_duplicate_direction",
            }
        )
    if len(selected) < 2:
        raise ValueError("Fewer than two distinct views satisfy the quality gates")
    for view in selected:
        nearby = sum(
            float(
                np.degrees(
                    np.arccos(
                        np.clip(np.dot(view["view_direction"], other["view_direction"]), -1, 1)
                    )
                )
            )
            <= 15
            for other in selected
        )
        view["directional_density"] = nearby
        view["reliability_weight"] = view["score"] / nearby
    return selected, exclusions


class ScanOrientationEvidence:
    """Reuse fixed voxel samples and disjoint spatial folds for every yaw about the same world pivot."""

    def __init__(
        self,
        model_points,
        reference_points,
        pivot,
        *,
        voxel_m=None,
        max_points=8000,
        trim_fraction=0.85,
        min_points=48,
    ):
        model = np.asarray(model_points, float)
        reference = np.asarray(reference_points, float)
        self.pivot = np.asarray(pivot, float)
        for points in (model, reference):
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or len(points) < min_points
                or not np.isfinite(points).all()
            ):
                raise ValueError("Expected finite metric point samples of shape (N,3)")
        if (
            self.pivot.shape != (3,)
            or not np.isfinite(self.pivot).all()
            or not 0.5 <= trim_fraction <= 1
        ):
            raise ValueError("Invalid support center or trim fraction")
        self.voxel_m = voxel_m or max(0.002, np.linalg.norm(np.ptp(model, axis=0)) / 150)
        cells = np.floor(reference / self.voxel_m).astype(np.int64)
        _, indices = np.unique(cells, axis=0, return_index=True)
        if len(indices) > max_points:
            indices = indices[
                np.random.default_rng(13).choice(len(indices), max_points, replace=False)
            ]
        reference, cells = reference[indices], cells[indices]
        heldout = (
            cells[:, 0] * 73856093 ^ cells[:, 1] * 19349663 ^ cells[:, 2] * 83492791
        ) % 4 == 0
        if heldout.sum() < 12 or (~heldout).sum() < 24:
            raise ValueError("Insufficient training or held-out scan evidence")
        self.reference, self.heldout = reference, heldout
        self.characteristic_length_m = float(np.linalg.norm(np.ptp(model, axis=0)))
        self.tree = cKDTree(model)
        self.trim_fraction = trim_fraction

    def _metrics(self, distances):
        ordered = np.sort(distances)
        kept = ordered[: max(1, int(len(ordered) * self.trim_fraction))]
        return {
            "trimmed_rms_m": float(np.sqrt(np.mean(kept**2))),
            "mean_m": float(np.mean(ordered)),
            "p90_m": float(np.quantile(ordered, 0.9)),
            "point_count": len(ordered),
        }

    def evaluate(self, yaw):
        cosine, sine = math.cos(-yaw), math.sin(-yaw)
        rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1.0]])
        query = (self.reference - self.pivot) @ rotation.T + self.pivot
        distance = self.tree.query(query, workers=1)[0]
        return {
            "train": self._metrics(distance[~self.heldout]),
            "heldout": self._metrics(distance[self.heldout]),
            "trim_fraction": self.trim_fraction,
            "voxel_m": self.voxel_m,
            "source": "original_measurement_scan_points_to_sampled_model_surface",
        }

    def search(self, step_deg=5, refine_deg=1, max_candidates=4):
        if not 0 < refine_deg <= step_deg <= 30 or max_candidates < 1:
            raise ValueError("Invalid angular scan search parameters")
        cache = {}

        def assess(degrees):
            degrees = round(float(np.degrees(wrap_angle(math.radians(degrees)))), 6)
            if degrees not in cache:
                metrics = self.evaluate(math.radians(degrees))
                cache[degrees] = {"yaw_deg": degrees, **metrics}
            return cache[degrees]

        coarse = [assess(degrees) for degrees in np.arange(-180, 180, step_deg)]
        minima = [
            row
            for i, row in enumerate(coarse)
            if row["train"]["trimmed_rms_m"] <= coarse[i - 1]["train"]["trimmed_rms_m"]
            and row["train"]["trimmed_rms_m"]
            <= coarse[(i + 1) % len(coarse)]["train"]["trimmed_rms_m"]
        ]
        minima.sort(key=lambda row: row["train"]["trimmed_rms_m"])
        refined = []
        for row in minima[: max_candidates * 2]:
            local = []
            for degrees in np.arange(
                row["yaw_deg"] - step_deg, row["yaw_deg"] + step_deg + refine_deg / 2, refine_deg
            ):
                local.append(assess(degrees))
            refined.append(min(local, key=lambda row: row["train"]["trimmed_rms_m"]))
        ranked = sorted(refined, key=lambda row: row["train"]["trimmed_rms_m"])
        candidates = []
        for row in ranked:
            if all(
                abs(float(wrap_angle(math.radians(row["yaw_deg"] - old["yaw_deg"]))))
                >= math.radians(step_deg * 2)
                for old in candidates
            ):
                candidates.append(row)
                if len(candidates) == max_candidates:
                    break
        initial = assess(0)
        best = candidates[0]
        ambiguity_m = max(0.0015, best["train"]["trimmed_rms_m"] * 0.05)
        equivalents = [
            row["yaw_deg"]
            for row in candidates
            if row["train"]["trimmed_rms_m"] <= best["train"]["trimmed_rms_m"] + ambiguity_m
        ]
        return {
            "candidates": candidates,
            "initial": initial,
            "equivalent_yaws_deg": equivalents,
            "ambiguity_tolerance_m": ambiguity_m,
            "curve": sorted(cache.values(), key=lambda row: row["yaw_deg"]),
        }


def search_orientation_hypotheses(config, initial, evaluate, scan_evidence, scan_search, save_json):
    """Rank the fixed-view candidates and return both the recommendation and the accepted pose."""
    settings = config["hypothesis_search"]
    root = Path(config["output"])
    coarse = settings.get("coarse_step_deg", 45)
    refine = settings.get("refine_step_deg", 7.5)
    if (
        not 0 < refine < coarse <= 90
        or coarse < 15
        or not 1 <= settings.get("refine_modes", 2) <= 2
    ):
        raise ValueError("Invalid coarse/refinement settings")
    budget = settings.get("max_evaluations", 64)
    if (
        budget < math.ceil(360 / coarse)
        or settings.get("min_dense_improvement", 0.01) <= 0
        or settings.get("max_refine_distance_gap", 0.003) < 0
    ):
        raise ValueError("Invalid evaluation budget or feature thresholds")
    if initial.get("dense_feature") is None:
        raise ValueError("The baseline requires an independent dense feature score")
    attempts, evaluations = [], {0.0: initial}
    attempted_yaws = {0.0}
    geometry = config.get("geometry_evidence", {})
    minimum = settings.get("min_dense_improvement", 0.01)
    separation = math.radians(settings.get("mode_separation_deg", 45))
    refine_gap = settings.get("max_refine_distance_gap", 0.003)
    baseline = initial["dense_feature"]["distance"]

    def scan_fit_passes(fit):
        if scan_evidence is None:
            return True
        original = initial["scan_fit"]
        required = max(
            geometry.get("min_initial_improvement_m", 0.003),
            original["train"]["trimmed_rms_m"] * geometry.get("min_initial_improvement_ratio", 0.1),
        )
        best = scan_search["candidates"][0]["train"]["trimmed_rms_m"]
        return (
            original["train"]["trimmed_rms_m"] - fit["train"]["trimmed_rms_m"] >= required
            and fit["train"]["trimmed_rms_m"] <= best + geometry.get("max_scan_regret_m", 0.008)
            and fit["heldout"]["trimmed_rms_m"] <= original["heldout"]["trimmed_rms_m"]
            and fit["heldout"]["p90_m"]
            <= original["heldout"]["p90_m"] + geometry.get("max_p90_degradation_m", 0.002)
        )

    def scan_guard(evaluation):
        return scan_fit_passes(evaluation.get("scan_fit"))

    def evaluate_angles(angles, phase):
        for degrees in angles:
            yaw = (math.radians(float(degrees)) + math.pi) % (2 * math.pi) - math.pi
            key = round(yaw, 8)
            if abs(yaw) < 1e-7 or key in attempted_yaws:
                continue
            if len(attempts) >= budget - 1:
                break
            attempted_yaws.add(key)
            number = len(attempts)
            directory = root / "intermediate" / "hypotheses" / f"candidate_{number:03d}"
            row = {
                "iteration": 1,
                "candidate": number,
                "phase": phase,
                "from_yaw": 0.0,
                "proposed_yaw": yaw,
                "step_rad": yaw,
                "damping": 1.0,
                "accepted": False,
            }
            try:
                if scan_evidence is not None:
                    row["scan_precheck"] = scan_evidence.evaluate(yaw)
                    if not scan_fit_passes(row["scan_precheck"]):
                        row.update(
                            reason="scan_guard_pruned_before_render", scan_guard_passed=False
                        )
                        attempts.append(row)
                        save_json(root / "reports" / f"hypothesis_{number:03d}.json", row)
                        save_json(
                            root / "reports/orientation_hypotheses.json",
                            {"status": "running", "attempts": attempts},
                        )
                        continue
                value = evaluate(yaw, directory)
                evaluations[key] = value
                row.update(
                    evaluation=value,
                    improvement=baseline - value["dense_feature"]["distance"]
                    if value.get("dense_feature")
                    else None,
                    scan_guard_passed=scan_guard(value),
                    reason="hypothesis_evaluated",
                )
            except Exception as error:
                import traceback

                row.update(
                    reason="candidate_failed", error=str(error), traceback=traceback.format_exc()
                )
            attempts.append(row)
            save_json(root / "reports" / f"hypothesis_{number:03d}.json", row)
            save_json(
                root / "reports/orientation_hypotheses.json",
                {"status": "running", "attempts": attempts},
            )

    angles = list(np.arange(-180, 180, coarse))
    angles += [math.degrees(a) for a in initial["fusion"]["candidates"]]
    if scan_search:
        angles += [v["yaw_deg"] for v in scan_search["candidates"]]
    evaluate_angles(angles, "coarse")
    ranked = sorted(
        [v for v in evaluations.values() if v.get("dense_feature") and scan_guard(v)],
        key=lambda v: v["dense_feature"]["distance"],
    )
    centers = []
    for value in ranked:
        if value["dense_feature"]["distance"] - ranked[0]["dense_feature"]["distance"] > refine_gap:
            break
        if all(
            abs(math.remainder(value["yaw"] - yaw, 2 * math.pi)) >= separation for yaw in centers
        ):
            centers.append(value["yaw"])
        if len(centers) >= settings.get("refine_modes", 2):
            break
    evaluate_angles(
        [
            math.degrees(yaw) + offset
            for yaw in centers
            for offset in np.arange(-coarse / 2, coarse / 2 + refine / 2, refine)
        ],
        "refine",
    )
    eligible = sorted(
        [v for v in evaluations.values() if v.get("dense_feature") and scan_guard(v)],
        key=lambda v: v["dense_feature"]["distance"],
    )
    chosen = eligible[0] if eligible else None
    distance = chosen["dense_feature"]["distance"] if chosen else baseline
    far = (
        [
            v["dense_feature"]["distance"]
            for v in eligible
            if abs(math.remainder(v["yaw"] - chosen["yaw"], 2 * math.pi)) >= separation
        ]
        if chosen
        else []
    )
    margin = (min(far) if far else baseline) - distance
    verified = bool(chosen and baseline - distance >= minimum)
    recommendation = (
        {
            "yaw": chosen["yaw"],
            "yaw_deg": math.degrees(chosen["yaw"]),
            "directory": chosen["directory"],
            "dense_feature": chosen["dense_feature"],
            "geometry": chosen["geometry"],
            "scan_fit": chosen.get("scan_fit"),
        }
        if chosen
        else None
    )
    winner = None
    geometry_accepted = bool(
        chosen
        and pose_passes_acceptance(
            chosen["geometry"],
            config.get("collision_policy", "enforce"),
            config.get("contact_tolerance_m", 0.005),
        )
    )
    if verified and geometry_accepted:
        winner = next((row for row in attempts if row.get("evaluation") is chosen), None)
        if winner:
            winner.update(accepted=True, reason="accepted_independent_feature_hypothesis")
    reason = (
        "orientation_matched_geometry_rejected"
        if verified and not geometry_accepted
        else "independent_feature_hypothesis_selected"
        if winner
        else "orientation_hypotheses_unresolved"
    )
    report = {
        "status": "computed",
        "independent_feature_verified": verified,
        "recommendation": recommendation,
        "collision_policy": config.get("collision_policy", "enforce"),
        "initial_dense_distance": baseline,
        "dense_improvement": baseline - distance,
        "min_dense_improvement": minimum,
        "mode_margin": margin,
        "max_refine_distance_gap": refine_gap,
        "refinement_centers_deg": [math.degrees(yaw) for yaw in centers],
        "scene_update_accepted": bool(winner),
        "geometry_status": reason,
        "coarse_step_deg": coarse,
        "refine_step_deg": refine,
        "evaluated_count": len(evaluations),
        "max_evaluations": budget,
        "budget_exhausted": len(attempts) >= budget - 1,
        "candidate_directories": [v["directory"] for v in evaluations.values()],
        "nearby_yaw_candidates_deg": [
            math.degrees(v["yaw"])
            for v in eligible
            if v["dense_feature"]["distance"]
            <= distance + settings.get("nearby_distance_tolerance", 0.01)
        ],
    }
    for row in attempts:
        save_json(root / "reports" / f"hypothesis_{row['candidate']:03d}.json", row)
    save_json(root / "reports/orientation_hypotheses.json", {**report, "attempts": attempts})
    return chosen if winner else initial, attempts, report, reason


def collect_orientation_views(inputs):
    """Project the original box surfaces into every selected train frame and reuse its native depth."""
    import cv2
    from plyfile import PlyData

    from scene_parsing.collect_object_evidence import (
        ObjectViewSelector,
        _surface_in_box,
        _visible_candidate,
    )
    from utils.store_artifacts import file_sha256

    parsing = inputs.workspace / "scene_parsing"
    state = json.loads((parsing / "manifest.json").read_text())
    selector = ObjectViewSelector(
        parsing / state["depth_manifest"], parsing / state["instance_manifest"]
    )
    inventory = json.loads(selector.instance_path.read_text())
    if file_sha256(selector.surface) != inventory["products"][inventory["surface_mesh"]]:
        raise ValueError("The instance surface differs from the parsing result")
    vertices = PlyData.read(selector.surface)["vertex"].data
    surface = np.column_stack([vertices[k] for k in "xyz"]).astype(float).round(7)
    geometry = {oid: _surface_in_box(surface, obj["obb"]) for oid, obj in inputs.objects.items()}
    options = {oid: [] for oid in geometry}
    for frame, view in selector.views.items():
        path, digest = selector.depths[frame]
        if file_sha256(path) != digest:
            raise ValueError(f"Changed orientation depth for frame {frame}")
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16 or depth.shape != view.image_size[::-1]:
            raise ValueError(f"Invalid orientation depth for frame {frame}")
        inverse = np.linalg.inv(view.camera_to_scene)
        for oid, (points, corners) in geometry.items():
            row = _visible_candidate(points, corners, view, inverse, depth)
            if row:
                options[oid].append(row)
    clouds = {}
    for oid, rows in options.items():
        if rows:
            most = max(v["num_vis"] for v in rows)
            for v in rows:
                v.update(
                    score=v["quality"]
                    * min(1.0, v["num_vis"] / most / 0.60)
                    * (0.25 + 0.75 * v["coverage"]),
                    view_direction=v["direction"].tolist(),
                    box_coverage=v["coverage"],
                )
        points = geometry[oid][0]
        voxel = max(0.002, np.linalg.norm(inputs.objects[oid]["obb"]["axesLengths"]) / 150)
        _, indices = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_index=True)
        if len(indices) > 16000:
            indices = indices[np.random.default_rng(13).choice(len(indices), 16000, replace=False)]
        clouds[oid] = points[indices].astype(np.float32)
    return options, clouds


class EvidenceWorker:
    """Keep a model or Blender running for the room and separate replies from runtime diagnostics."""

    def __init__(self, command, log, prefix=""):
        import queue
        import threading

        self.prefix = prefix
        self.replies = queue.Queue()
        self.log = log.open("w")
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )

        def read():
            try:
                for line in self.proc.stdout:
                    if line.startswith(prefix + "{"):
                        self.replies.put(line[len(prefix) :])
                    else:
                        self.log.write(line)
            finally:
                self.replies.put(None)

        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def request(self, **message):
        import queue

        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        try:
            line = self.replies.get(timeout=1800)
        except queue.Empty as exc:
            raise TimeoutError(f"Worker timed out; inspect {self.log.name}") from exc
        if line is None:
            raise RuntimeError(f"Worker exited; inspect {self.log.name}")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=20)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        finally:
            self.thread.join()
            self.proc.stdout.close()
            self.log.close()


class OrientationAligner:
    """Score only fixed calibrated views, keep retained poses and propagate accepted parent rotations."""

    def __init__(self, inputs, assets, args):
        self.inputs = inputs
        self.assets = assets
        self.args = args

    def align(self, stage, job):
        from contextlib import ExitStack

        from utils.measure_runtime import work_progress

        work = stage / ".work/orientation"
        work.mkdir(parents=True, exist_ok=True)
        options, clouds = collect_orientation_views(self.inputs)
        rows = {}
        objects = self.inputs.objects
        nodes = {n["id"]: n for n in self.inputs.graph["nodes"]}
        ids = sorted(
            objects,
            key=lambda oid: (
                objects[oid]["level"] or math.inf,
                objects[oid].get("source_level", 0),
                int(oid),
            ),
        )
        evidence = Path(__file__).with_name("infer_orientation_evidence.py")
        with ExitStack() as stack, work_progress("Aligned", len(ids), "objects") as advance:

            def worker(command, name, prefix=""):
                proc = EvidenceWorker(command, work / (name + ".log"), prefix)
                stack.callback(proc.close)
                return proc

            blender = worker(
                [
                    self.args.blender,
                    "-b",
                    "-noaudio",
                    "--python-exit-code",
                    "1",
                    "-P",
                    Path(__file__).with_name("assemble_initial_scene.py"),
                    "--",
                    "observe",
                    job,
                ],
                "blender",
                "GAMES_RESULT ",
            )
            rotation = worker(
                [
                    self.args.orientation_python,
                    "-I",
                    evidence,
                    "rotation",
                    self.args.orientation_source,
                    self.args.orientation_checkpoint,
                ],
                "orientation",
            )
            feature = worker(
                [self.args.dinov3_python, "-I", evidence, "feature", self.args.dinov3_checkpoint],
                "features",
            )
            initial = blender.request(operation="matrices")
            for number, oid in enumerate(ids, 1):
                obj = objects[oid]
                record = rows[oid] = dict(
                    id=oid,
                    model_sha256=self.assets[oid]["files"][Path(self.assets[oid]["model"]).name],
                    initial_matrix=initial[oid],
                    accepted=False,
                    yaw_degrees=0.0,
                )
                try:
                    chosen, _ = select_diverse_orientation_views(options[oid])
                except ValueError as exc:
                    record.update(reason=str(exc))
                    advance(number)
                    continue
                if (
                    obj["relation"] == "attached"
                    and nodes.get(obj["parent_id"], {}).get("type") == "wall"
                ):
                    record.update(reason="fixed_wall_attachment_preserved")
                    advance(number)
                    continue
                views = []
                for v in chosen:
                    f = self.inputs.frames[v["frame_id"]]
                    views.append(
                        dict(
                            id=f"frame_{v['frame_id']}",
                            image=f["image"],
                            image_size=f["image_size"],
                            K=f["K"],
                            camera_to_world_cv=f["camera_to_world_cv_source_z_up"],
                            bbox=v["bbox"],
                            reliability_weight=v["reliability_weight"],
                        )
                    )
                descendants = list(nodes[oid].get("children", []))
                for child in descendants:
                    descendants.extend(nodes[child].get("children", []))
                directory = work / oid
                directory.mkdir(exist_ok=True)
                config = dict(
                    object_id=oid,
                    support_id=obj["parent_id"],
                    follow_ids=descendants,
                    views=views,
                    layout_center_world=obj["obb"]["centroid"],
                    evidence_center_world=obj["obb"]["centroid"],
                    render_samples=16,
                    collision_policy="report_only",
                    render_device=self.args.render_device,
                )
                if self.assets[oid]["decision"]["route"] == "trellis":
                    config["native_model"] = dict(
                        route="trellis",
                        glb=str(stage / self.assets[oid]["model"]),
                        sha256=record["model_sha256"],
                        target_dimensions_m=obj["obb"]["axesLengths"],
                    )
                actual = blender.request(operation="begin", config=config)["config"]
                try:
                    path = blender.request(operation="surface", directory=str(directory))[
                        "model_surface"
                    ]
                    with np.load(path) as samples:
                        scan = ScanOrientationEvidence(
                            samples["points"],
                            clouds[oid]
                            + np.asarray(actual["views"][0]["camera_translation_compensation_m"]),
                            actual["support_center_world"],
                        )
                except ValueError as exc:
                    record["reason"] = str(exc)
                else:
                    record.update(
                        self.evaluate(
                            oid, actual, scan, directory, stage, blender, rotation, feature
                        )
                    )
                blender.request(operation="finish", yaw=math.radians(record["yaw_degrees"]))
                import shutil

                shutil.rmtree(directory)
                advance(number)
            matrices = blender.request(operation="matrices")
        for oid, row in rows.items():
            row["matrix_world"] = matrices[oid]
        return rows

    def evaluate(self, oid, config, scan, directory, stage, blender, rotation, feature):
        """Use identical crops and weights for every candidate, retaining the final accepted comparison."""
        import shutil

        views = config["views"]
        references = {}
        for view in views:
            with Image.open(view["image"]) as photo:
                crop, transform = crop_object_box(photo, view["bbox"])
                left, top, right, bottom = view["bbox"]
                xy = (
                    np.array(transform)
                    @ np.array(
                        [
                            [max(0, left), max(0, top), 1],
                            [min(photo.width, right), min(photo.height, bottom), 1],
                        ]
                    ).T
                )
            path = directory / (view["id"] + "-rgb.png")
            crop.save(path)
            references[view["id"]] = (path, [xy[0, 0], xy[1, 0], xy[0, 1], xy[1, 1]])

        def evaluate(yaw, dest):
            rendered = blender.request(operation="render", yaw=yaw, directory=str(dest))
            yaws, weights, scores = [], [], []
            for view, img in zip(views, rendered["views"], strict=True):
                if view["id"] != img["id"]:
                    raise ValueError("Rendered frame identity changed")
                ref, bounds = references[view["id"]]
                with Image.open(img["image"]) as image:
                    crop, transform = crop_object_box(image, img["bbox"])
                    alpha = image.getchannel("A").transform(
                        crop.size,
                        Image.Transform.AFFINE,
                        np.linalg.inv(transform)[:2].ravel(),
                        resample=Image.Resampling.BILINEAR,
                        fillcolor=0,
                    )
                path = dest / (view["id"] + "-crop.png")
                mask = dest / (view["id"] + "-mask.png")
                crop.save(path)
                alpha.save(mask)
                if yaw == 0.0:
                    pred = rotation.request(images=[str(path), str(ref)])
                    angle, tilt = project_world_yaw(
                        relative_rotation_to_world(
                            pred["angles_degrees"], view["camera_to_world_cv"]
                        )
                    )
                    if tilt <= math.radians(20):
                        yaws.append(angle)
                        weights.append(view["reliability_weight"])
                metric = feature.request(
                    images=[str(ref), str(path), str(mask)],
                    reference_bounds=bounds,
                    radius=2,
                    trim_fraction=0.8,
                )
                scores.append(metric.get("distance"))
            try:
                fusion = fuse_world_yaws(yaws, weights) if yaws else {"candidates": []}
            except ValueError as exc:
                fusion = {"candidates": [], "reason": str(exc)}
            dense = (
                None
                if None in scores
                else dict(
                    distance=float(
                        np.average(scores, weights=[v["reliability_weight"] for v in views])
                    ),
                    view_count=len(views),
                    source="all_fixed_views_local_dinov3_patch_distance",
                )
            )
            return dict(
                yaw=yaw,
                directory=str(dest),
                dense_feature=dense,
                geometry=rendered["geometry"],
                scan_fit=scan.evaluate(yaw),
                fusion=fusion,
            )

        first = evaluate(0.0, directory / "initial")
        if first["dense_feature"] is None:
            return {"reason": "insufficient_render_foreground_patches"}
        config.update(output=str(directory), hypothesis_search={"max_evaluations": 40})

        def persist(path, data):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))

        final, attempts, report, reason = search_orientation_hypotheses(
            config, first, evaluate, scan, scan.search(), persist
        )
        failures = [row for row in attempts if row.get("reason") == "candidate_failed"]
        if failures:
            raise RuntimeError(f"Orientation candidate failed for {oid}: {failures[0]['error']}")
        view = views[0]["id"]
        folder = stage / "alignment" / Path(self.assets[oid]["model"]).stem
        folder.mkdir(parents=True, exist_ok=True)
        for name, src in [
            ("observation", references[view][0]),
            ("initial", Path(first["directory"]) / (view + "-crop.png")),
            ("adopted", Path(final["directory"]) / (view + "-crop.png")),
        ]:
            shutil.copy2(src, folder / (name + ".png"))
        return dict(
            reason=reason,
            accepted=report["scene_update_accepted"],
            yaw_degrees=math.degrees(final["yaw"]),
            recommended_degrees=(report["recommendation"] or {}).get("yaw_deg"),
            mode_margin=report["mode_margin"],
            improvement=report["dense_improvement"],
            candidates=len(attempts),
            views=[v["id"] for v in views],
            weights=[v["reliability_weight"] for v in views],
            preview_view=view,
            preview_dir=str(folder.relative_to(stage)),
        )

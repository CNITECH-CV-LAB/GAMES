"""Measure selected calibrated RGB-D regions and landmarks in the current object job."""

import json
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field

from utils.store_artifacts import write_stage_record as write_json

from . import ToolParamsModel


class Region(ToolParamsModel):
    frame_id: int
    box: tuple[int, int, int, int] = Field(
        description="Original-image pixel rectangle [x0,y0,x1,y1), including a single pixel or any region; this is not a target mask."
    )
    stride: int = Field(default=1, ge=1, le=100)


class SampleParams(ToolParamsModel):
    regions: list[Region] = Field(min_length=1, max_length=32)


class FitParams(ToolParamsModel):
    samples: list[str] = Field(
        min_length=1,
        max_length=32,
        description="Sample filenames returned by sample_depth_regions.",
    )
    normal: tuple[float, float, float] | None = Field(
        default=None, description="Optional known unit-normal constraint; omit to fit with SVD."
    )


class Ray(ToolParamsModel):
    frame_id: int
    pixel: tuple[float, float]


class LandmarkParams(ToolParamsModel):
    operation: Literal["ray_plane", "triangulate", "distance", "project"]
    rays: list[Ray] = Field(default_factory=list, max_length=16)
    plane: tuple[float, float, float, float] | None = Field(
        default=None, description="World-space plane in metres: nx*x+ny*y+nz*z+d=0."
    )
    points: list[tuple[float, float, float]] = Field(default_factory=list, max_length=100)
    frame_id: int | None = None


class InspectParams(ToolParamsModel):
    pass


def finite(values):
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("Measurements must be finite")
    return array


def fit_plane(points, normal=None):
    points = finite(points)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("Plane fitting needs three 3D points")
    center = points.mean(axis=0)
    _, singular, vectors = np.linalg.svd(points - center, full_matrices=False)
    if singular[1] < max(1e-8, singular[0] * 1e-5):
        raise ValueError("Collinear points or insufficient coverage")
    n = vectors[-1] if normal is None else finite(normal)
    if n.shape != (3,) or np.linalg.norm(n) < 1e-10:
        raise ValueError("Invalid plane normal")
    n = n / np.linalg.norm(n)
    if n[np.argmax(np.abs(n))] < 0:
        n = -n
    offset = -float(n @ center)
    residuals = np.abs(points @ n + offset)
    return {
        "plane": [*n.tolist(), offset],
        "center": center.tolist(),
        "count": len(points),
        "constrained_normal": normal is not None,
        "singular_values": singular.tolist(),
        "residual_m": {
            "median": float(np.median(residuals)),
            "p90": float(np.quantile(residuals, 0.9)),
            "max": float(residuals.max()),
        },
        "warning": "Fitting does not identify the target; assess mixed surfaces, occlusion and sparse coverage against the photographs.",
    }


def view_by_id(job, frame_id):
    matches = [v for v in json.loads((job / "views.json").read_text()) if v["frame_id"] == frame_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown selected frame: {frame_id}")
    return matches[0]


def world_ray(job, ray):
    v = view_by_id(job, ray.frame_id)
    pixel = finite(ray.pixel)
    w, h = v["image_size"]
    if not 0 <= pixel[0] < w or not 0 <= pixel[1] < h:
        raise ValueError("Pixel outside original observation")
    pose = np.asarray(v["camera_to_world_cv_source_z_up"])
    direction = pose[:3, :3] @ np.linalg.solve(np.asarray(v["K"]), [*pixel, 1])
    return pose[:3, 3], direction / np.linalg.norm(direction)


def sample_regions(job, params, destination):
    import cv2

    output = []
    requested = 0
    for region in params.regions:
        v = view_by_id(job, region.frame_id)
        x0, y0, x1, y1 = region.box
        w, h = v["image_size"]
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Invalid sampling rectangle")
        ys, xs = np.mgrid[y0 : y1 : region.stride, x0 : x1 : region.stride]
        requested += xs.size
        if requested > 20000:
            raise ValueError("At most 20000 samples per request")
        depth = cv2.imread(v["depth"], cv2.IMREAD_UNCHANGED)
        z = depth[ys, xs].astype(float) / 1000
        valid = z > 0
        pixels = np.column_stack([xs[valid], ys[valid]])
        camera = (
            np.linalg.solve(np.asarray(v["K"]), np.column_stack([pixels, np.ones(len(pixels))]).T).T
            * z[valid, None]
        )
        pose = np.asarray(v["camera_to_world_cv_source_z_up"])
        world = camera @ pose[:3, :3].T + pose[:3, 3]
        output.append(
            {
                "frame_id": region.frame_id,
                "box": list(region.box),
                "stride": region.stride,
                "requested": int(z.size),
                "valid": len(world),
                "valid_fraction": float(valid.mean()),
                "pixels": pixels.tolist(),
                "points_world_m": world.tolist(),
                "depth_m_quantiles": np.quantile(z[valid], [0, 0.1, 0.5, 0.9, 1]).tolist()
                if valid.any()
                else None,
            }
        )
        with Image.open(v["image"]) as source:
            annotated = source.convert("RGB")
        ImageDraw.Draw(annotated).rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 60, 0), width=3)
        annotated.save(destination.with_name(destination.stem + f"_{len(output)}.jpg"), quality=90)
    write_json(destination, {"regions": output})
    return {
        "sample": destination.name,
        "path": str(destination),
        "regions": [
            {k: v for k, v in row.items() if k not in ("pixels", "points_world_m")}
            for row in output
        ],
        "annotations": [
            str(destination.with_name(destination.stem + f"_{i + 1}.jpg"))
            for i in range(len(output))
        ],
    }


def measure_landmarks(job, params):
    op = params.operation
    if op == "distance":
        if len(params.points) != 2:
            raise ValueError("Distance needs two world points")
        delta = finite(params.points[1]) - finite(params.points[0])
        return {"distance_m": float(np.linalg.norm(delta)), "delta_xyz_m": delta.tolist()}
    if op == "project":
        if params.frame_id is None or not params.points:
            raise ValueError("Projection needs a frame and world points")
        v = view_by_id(job, params.frame_id)
        pose = np.asarray(v["camera_to_world_cv_source_z_up"])
        camera = (finite(params.points) - pose[:3, 3]) @ pose[:3, :3]
        if (camera[:, 2] <= 0).any():
            raise ValueError("Point behind the camera")
        pixel = camera @ np.asarray(v["K"]).T
        return {
            "pixels": (pixel[:, :2] / pixel[:, 2:]).tolist(),
            "camera_z_m": camera[:, 2].tolist(),
        }
    rays = [world_ray(job, r) for r in params.rays]
    if op == "ray_plane":
        if not rays or params.plane is None:
            raise ValueError("Ray-plane intersection needs rays and a plane")
        plane = finite(params.plane)
        norm = np.linalg.norm(plane[:3])
        if norm < 1e-10:
            raise ValueError("Invalid plane")
        plane /= norm
        points = []
        for origin, direction in rays:
            denominator = plane[:3] @ direction
            if abs(denominator) < 1e-6:
                raise ValueError("Ray parallel to plane")
            t = -(plane[:3] @ origin + plane[3]) / denominator
            if t <= 0:
                raise ValueError("Ray–plane intersection is behind the camera")
            points.append((origin + t * direction).tolist())
        return {"points_world_m": points}
    if len(rays) < 2:
        raise ValueError("Triangulation needs at least two views of the same point")
    matrices = [np.eye(3) - np.outer(d, d) for _, d in rays]
    A = sum(matrices)
    condition = np.linalg.cond(A)
    if condition > 1e6:
        raise ValueError("Degenerate triangulation")
    point = np.linalg.solve(A, sum(M @ o for M, (o, _) in zip(matrices, rays)))
    if any((point - o) @ d <= 0 for o, d in rays):
        raise ValueError("Triangulated point is behind a source camera")
    residual = [float(np.linalg.norm(M @ (point - o))) for M, (o, _) in zip(matrices, rays)]
    return {
        "point_world_m": point.tolist(),
        "ray_residuals_m": residual,
        "condition_number": float(condition),
    }


OBJECT_TOOLS = {
    "sample_depth_regions": (
        SampleParams,
        "Sample calibrated original RGB-D rectangles in world metres and return annotated selections.",
    ),
    "fit_surfaces": (
        FitParams,
        "Fit a world-metre plane to previously saved depth samples. Return residuals and coverage.",
    ),
    "measure_landmarks": (
        LandmarkParams,
        "Measure ray-plane intersections, multi-view triangulation, distances and calibrated projections.",
    ),
    "inspect_object": (
        InspectParams,
        "Rebuild the current target and room. Inspect one geometric correction. A successful observation freezes the source.",
    ),
}


def run_object_tool(job, name, arguments):
    """Bind each measurement and inspection to the current private object job."""
    from ..objects.refine_procedural_objects import check_scope, inspect_candidate

    check_scope(job)
    params = OBJECT_TOOLS[name][0].model_validate(arguments)
    if name == "inspect_object":
        return inspect_candidate(job)
    return run_measurement(job, name, params)


def run_measurement(job, name, params):
    """Measure calibrated depth for a room-bound editing job."""
    scratch = job / "scratch"
    dest = scratch / f"measurement_{len(list(scratch.glob('measurement_*.json'))) + 1:04d}.json"
    if dest.exists():
        raise FileExistsError(dest)
    if name == "sample_depth_regions":
        return sample_regions(job, params, dest)
    if name == "fit_surfaces":
        points = []
        for sample in params.samples:
            import re

            if not re.fullmatch(r"measurement_[0-9]+\.json", sample):
                raise ValueError("Expected a sample from this job")
            for region in json.loads((scratch / sample).read_text())["regions"]:
                points.extend(region["points_world_m"])
        result = fit_plane(points, params.normal)
    else:
        result = measure_landmarks(job, params)
    write_json(dest, {"parameters": params.model_dump(), "result": result})
    return result

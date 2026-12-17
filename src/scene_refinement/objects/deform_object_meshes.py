"""Observe, deform, check and replay one static asset against its calibrated views and instance surface."""

import asyncio
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from numba import njit
from PIL import Image, ImageDraw
from plyfile import PlyData
from scipy.spatial import cKDTree

from agent.run_codex_session import CodexHarness, SessionResult, SessionSpec
from agent.run_visual_session import resolve_codex, response, run_codex
from utils.store_artifacts import file_sha256
from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_stage_record as write

from ..room.rebuild_room import english_blender_command
from ..room.render_observations import extract_object_geometry, render_object_context
from .deform_control_cage import apply_control_cage, prepare_control_cage, transform_points
from .write_deformed_mesh import TexturedMesh, write_geometry_candidate

REVIEW_PROMPT = "Independent acceptance review: the first image shows the original placement and the second shows the candidate deformed by the Agent's control cage. Three-view previews of the original model and candidate cage are also attached. Orange lines are model projections. Photo segmentation is absent by default: inspect the original photographs directly. Cyan points are a scan that may contain noise and holes. Passing depth or rendering-consistency checks cannot replace photographic silhouette assessment. Judge real placement, orientation, silhouette and the object's intrinsic shape. Preserve category-defining features, parts, holes, thin shells and plausible back-side geometry. Do not sacrifice overall properties to fit local scan points. Ignore textures, text and materials. Choose reject for obvious shape destruction or cross-view misalignment, and uncertain when evidence is inconclusive. Merely improving on the original is insufficient. Return only the specified JSON. Do not call tools, edit files or delegate. Write all free-text JSON values in English."

GLB_TO_Z_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


def load_model_geometry(path):
    source = TexturedMesh(path)
    vertices, faces, offset = [], [], 0
    for _, points, triangles in source.primitives:
        vertices.append(points)
        faces.append(triangles + offset)
        offset += len(points)
    return np.concatenate(vertices), np.concatenate(faces), source


class SparseScan(ValueError):
    """A valid instance has insufficient observed points for the original spatial split."""


def split_scan_points(points, voxel=0.01):
    points = np.asarray(points, float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or len(points) < 80
    ):
        raise ValueError("At least 80 finite 3D points required")
    cells = np.floor(points / voxel).astype(np.int64)
    hashed = cells[:, 0] * 73856093 ^ cells[:, 1] * 19349663 ^ cells[:, 2] * 83492791
    validation = hashed % 4 == 0
    if validation.sum() < 20 or (~validation).sum() < 50:
        raise SparseScan("Insufficient independent spatial samples")
    return ~validation, validation


def measure_scan_fit(vertices, faces, matrix, points):
    mesh = trimesh.Trimesh(transform_points(vertices, matrix), faces, process=False)
    distances = np.concatenate(
        [
            trimesh.proximity.closest_point(mesh, points[start : start + 512])[1]
            for start in range(0, len(points), 512)
        ]
    )
    if not np.isfinite(distances).all():
        raise ValueError("Invalid surface distances")
    return {
        "count": len(points),
        "median_mm": float(np.median(distances) * 1000),
        "p90_mm": float(np.quantile(distances, 0.9) * 1000),
        "mean_mm": float(distances.mean() * 1000),
        "within_5mm_fraction": float(np.mean(distances <= 0.005)),
        "within_10mm_fraction": float(np.mean(distances <= 0.01)),
    }


def build_projection_views(frames, observed_vertices, observed_faces):
    views = []
    for frame in frames:
        width, height = frame["image_size"]
        with Image.open(frame["depth"]) as opened:
            depth = np.asarray(opened, dtype=np.float32) / 1000
        if depth.shape != (height, width):
            raise ValueError("Depth and calibration sizes differ")
        view = {
            "frame_id": frame["frame_id"],
            "shape": (height, width),
            "K": np.asarray(frame["K"], float),
            "roi": [0, 0, width, height],
            "scale": 1.0,
            "world_to_camera": np.linalg.inv(np.asarray(frame["camera_to_world_cv_source_z_up"])),
            "scene_depth": depth,
            "photo_mask": None,
        }
        view["target_depth"] = project_depth(observed_vertices, observed_faces, np.eye(4), view)
        views.append(view)
    return views


@njit
def raster_depth(uv, z, faces, height, width):
    depth = np.full((height, width), np.inf)
    for face in faces:
        a, b, c = face
        if min(z[a], z[b], z[c]) <= 0.01:
            continue
        x0, y0 = uv[a]
        x1, y1 = uv[b]
        x2, y2 = uv[c]
        determinant = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(determinant) < 1e-12:
            continue
        left, right = (
            max(0, int(np.floor(min(x0, x1, x2)))),
            min(width - 1, int(np.ceil(max(x0, x1, x2)))),
        )
        top, bottom = (
            max(0, int(np.floor(min(y0, y1, y2)))),
            min(height - 1, int(np.ceil(max(y0, y1, y2)))),
        )
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                dx, dy = x + 0.5 - x0, y + 0.5 - y0
                w1 = (dx * (y2 - y0) - dy * (x2 - x0)) / determinant
                w2 = ((x1 - x0) * dy - (y1 - y0) * dx) / determinant
                w0 = 1 - w1 - w2
                if min(w0, w1, w2) < -1e-10:
                    continue
                value = 1 / (w0 / z[a] + w1 / z[b] + w2 / z[c])
                if value < depth[y, x]:
                    depth[y, x] = value
    for y in range(height):
        for x in range(width):
            if not np.isfinite(depth[y, x]):
                depth[y, x] = 0
    return depth


def project_depth(vertices, faces, matrix, view):
    world = transform_points(vertices, matrix)
    local = transform_points(world, view["world_to_camera"])
    projected = local @ view["K"].T
    safe_z = np.where(abs(projected[:, 2]) > 1e-8, projected[:, 2], 1e-8)
    uv = projected[:, :2] / safe_z[:, None]
    return raster_depth(uv, local[:, 2], faces, *view["shape"])


def observed_depth_checks(reports):
    return bool(reports) and all(
        row["observed_depth_pixels"] >= 30
        and row["depth_median_mm"] is not None
        and row["depth_median_mm"] <= 10
        and row["depth_mae_with_missing_mm"] <= 10
        for row in reports
    )


def compare_depths(predicted, view):
    target = view["target_depth"]
    scene = view["scene_depth"]
    observed = (target > 0) & (scene > 0) & (np.abs(target - scene) <= 0.1)
    model = (predicted > 0) & ((scene == 0) | (predicted <= scene + 0.1))
    if observed.sum() < 30:
        raise ValueError("Insufficient observed surface depth pixels")
    distances = np.minimum(np.abs(predicted - target), 0.03)
    distances[~model] = 0.03
    error = float(distances[observed].mean())
    depth_overlap = observed & model
    raw = np.abs(predicted[depth_overlap] - target[depth_overlap])
    report = {
        "frame_id": view["frame_id"],
        "iou": None,
        "precision": None,
        "recall": None,
        "model_pixels": int(model.sum()),
        "photo_pixels": None,
        "observed_depth_pixels": int(observed.sum()),
        "depth_mae_with_missing_mm": error * 1000,
        "depth_median_mm": float(np.median(raw) * 1000) if len(raw) else None,
        "depth_p90_mm": float(np.quantile(raw, 0.9) * 1000) if len(raw) else None,
        "silhouette_status": "not_evaluated_no_photo_mask",
        "loss": None,
    }
    return report


def visible_scan_pixels(scan, frame, depth):
    inverse = np.linalg.inv(np.asarray(frame["camera_to_world_cv_source_z_up"]))
    local = transform_points(scan, inverse)
    local = local[local[:, 2] > 0.01]
    projected = local @ np.asarray(frame["K"]).T
    uv = np.floor(projected[:, :2] / projected[:, 2:]).astype(int)
    height, width = depth.shape
    valid = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    uv, local = uv[valid], local[valid]
    measured = depth[uv[:, 1], uv[:, 0]] / 1000.0
    visible = (measured > 0) & (np.abs(measured - local[:, 2]) <= 0.1)
    pixels = np.unique(uv[visible], axis=0)
    if len(pixels) < 20:
        raise SparseScan(
            f"Only {len(pixels)} visible instance pixels in frame {frame['frame_id']}; at least 20 are required"
        )
    return pixels, depth[pixels[:, 1], pixels[:, 0]] / 1000.0


def validate_projection(run, label, matrix, vertices, faces):
    spec = read(run / "experiment.json")
    observed = np.load(run / "evidence/observed_surface.npz")
    views = build_projection_views(spec["views"], observed["vertices"], observed["faces"])
    reports, renderer_checks = [], []
    for view in views:
        predicted = project_depth(vertices, faces, matrix, view)
        reports.append(compare_depths(predicted, view))
        blender_mask = (
            np.asarray(
                Image.open(run / f"iterations/{label}/{view['frame_id']}_mask.png").getchannel("A")
            )
            > 127
        )
        x0, y0, x1, y1 = view["roi"]
        blender_mask = blender_mask[y0:y1, x0:x1]
        raster_mask = predicted > 0
        iou = float((blender_mask & raster_mask).sum() / max((blender_mask | raster_mask).sum(), 1))
        renderer_checks.append(
            {"frame_id": view["frame_id"], "blender_raster_iou": iou, "passed": iou >= 0.98}
        )
    depth_passed = observed_depth_checks(reports)
    report = {
        "views": reports,
        "renderer_checks": renderer_checks,
        "passed": depth_passed and all(row["passed"] for row in renderer_checks),
        "depth_checks_passed": depth_passed,
        "silhouette_passed": None,
        "silhouette_evaluated_frames": [],
        "photo_alignment_requires_visual_review": True,
        "validation_scope": "depth_and_render_consistency_only",
        "resolution": "full_original_image",
        "mask_status": "not_supplied",
    }
    write(run / f"iterations/{label}/projection.json", report)
    return report


def render_cage_preview(run, label, vertices, scan, matrix, rest, editable):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    points = transform_points(vertices, matrix)
    nodes = np.asarray(rest["nodes_native"]).copy()
    for key, offset in editable["node_offsets_normalized"].items():
        nodes[int(key)] += np.asarray(offset) * rest["native_longest_side"]
    nodes = transform_points(nodes, matrix)
    figure = plt.figure(figsize=(19, 7))
    for column, azimuth in enumerate((25, 145, 265)):
        axes = figure.add_subplot(1, 3, column + 1, projection="3d")
        sampled = points[np.linspace(0, len(points) - 1, min(9000, len(points))).astype(int)]
        axes.scatter(*sampled.T, s=0.3, c="#777777", alpha=0.3)
        axes.scatter(*scan.T, s=0.7, c="#00aabb", alpha=0.6)
        axes.scatter(*nodes.T, s=12, c="#dd5500")
        axes.add_collection3d(
            Line3DCollection(
                nodes[np.asarray(rest["edges"])], linewidths=0.6, colors="#dd5500", alpha=0.5
            )
        )
        for index, node in enumerate(nodes):
            axes.text(*node, str(index), fontsize=6)
        combined = np.vstack([nodes, scan])
        center = (combined.min(0) + combined.max(0)) / 2
        radius = np.ptp(combined, axis=0).max() / 2 * 1.05
        axes.set(
            xlim=(center[0] - radius, center[0] + radius),
            ylim=(center[1] - radius, center[1] + radius),
            zlim=(center[2] - radius, center[2] + radius),
            xlabel="world X / m",
            ylabel="world Y / m",
            zlabel="world Z / m",
        )
        axes.set_box_aspect((1, 1, 1))
        axes.view_init(elev=23, azim=azimuth)
    figure.suptitle(
        f"{label}: orange=editable cage IDs; gray=model; cyan=observed scan (incomplete)"
    )
    figure.tight_layout()
    output = run / "iterations" / label
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "control_cage.jpg", dpi=130)
    plt.close(figure)


def observed_surface(instances, oid):
    """Restrict the calibrated reconstruction surface to faces whose three labels match the instance."""
    data = read(instances / "manifest.json")
    surface = instances / data["surface_mesh"]
    labels_path = instances / data["surface_labels"]
    for path in (surface, labels_path):
        if file_sha256(path) != data["products"][path.name]:
            raise ValueError(f"Changed instance geometry: {path}")
    ply = PlyData.read(surface)
    vertices = np.column_stack([ply["vertex"][k] for k in "xyz"])
    faces = np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)
    labels = np.load(labels_path, allow_pickle=False)
    if labels.shape != (len(vertices),) or labels.dtype != np.uint32:
        raise ValueError("Surface labels do not match the published surface")
    selected = labels == int(oid)
    local = faces[selected[faces].all(axis=1)]
    if len(local) < 20:
        raise SparseScan(
            f"Only {len(local)} observed triangles for {oid}; at least 20 are required"
        )
    return vertices[selected], np.cumsum(selected)[local] - 1


def mesh_observation(job, label, vertices, faces, matrix, rest, edit, model_path):
    """Generate the original independent Blender evidence, plus read-only parent context."""
    spec = read(job / "experiment.json")
    out = job / "iterations" / label
    out.mkdir(parents=True)
    req = out / "render_input.json"
    write(
        req,
        {
            "model": str(model_path),
            "matrix_world_z_up": matrix.tolist(),
            "output": str(out),
            "views": spec["views"],
        },
    )
    script = Path(__file__).parents[1] / "blender/render_mesh_projection.py"
    command = [
        spec["blender"],
        "-b",
        "--factory-startup",
        "--threads",
        "8",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--python-expr",
        "import os,sys;sys.stdout.flush();os._exit(0)",
        "--",
        str(req),
    ]
    with (out / "render.log").open("w") as log:
        subprocess.run(
            english_blender_command(command),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=600,
        )
    with tempfile.TemporaryDirectory(dir=out) as temp:
        geometry = Path(temp)
        np.savez(
            geometry / (spec["id"] + ".npz"),
            vertices=transform_points(vertices, matrix),
            faces=faces,
        )
        parent = spec["parent_id"]
        if parent:
            (geometry / f"{parent}.npz").symlink_to(job / "geometry" / f"{parent}.npz")
        rows = render_object_context(
            geometry,
            spec["id"],
            parent,
            spec["views"],
            out,
            job / "iterations/before" if parent and label != "before" else None,
        )
    sheet = Image.new("RGB", (1600, 560 * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (view, row) in enumerate(zip(spec["views"], rows, strict=True)):
        fid = view["frame_id"]
        x0, y0, x1, y1 = view["bbox"]
        margin = int(max(x1 - x0, y1 - y0) * 0.65)
        w, h = view["image_size"]
        box = (max(0, x0 - margin), max(0, y0 - margin), min(w, x1 + margin), min(h, y1 + margin))
        for col, path in enumerate((view["image"], row["outline_overlay"])):
            with Image.open(path) as src:
                im = src.convert("RGB").crop(box)
            if col:
                im.save(out / f"{fid}_overlay.jpg", quality=94)
            im.thumbnail((780, 500), Image.Resampling.LANCZOS)
            sheet.paste(im, (col * 800 + (800 - im.width) // 2, idx * 560 + 45))
            draw.text(
                (col * 800 + 10, idx * 560 + 10),
                f"{label} | frame {fid} | "
                + ("Original" if col == 0 else "Target (orange) and parent (blue)"),
                fill="black",
            )
    sheet.save(out / "overview.jpg", quality=94)
    scan = np.load(job / "evidence/scan_z_up.npz")["points"]
    render_cage_preview(job, label, vertices, scan, matrix, rest, edit)
    return validate_projection(job, label, matrix, vertices, faces)


def inspect_cage(job, label):
    """Replay an agent-selected trial against protected rest geometry and calibrated observations."""
    spec = read(job / "experiment.json")
    if label != "final" and label not in [
        f"trial_{i:02d}" for i in range(1, spec["max_trials"] + 1)
    ]:
        raise ValueError("Unknown trial or trial budget exhausted")
    for key, signature in read(job / "protected.json").items():
        if file_sha256(Path(key)) != signature:
            raise ValueError(f"Protected mesh evidence changed: {key}")
    out = job / "iterations" / label
    if out.exists():
        raise FileExistsError(out)
    selected = read(job / "selection.json")["iteration"] if label == "final" else label
    if not re.fullmatch(r"trial_\d{2,}", selected):
        raise ValueError("Invalid selected trial")
    notes = read(job / "scratch/round_notes" / (selected + ".json"))
    for field in (
        "observations",
        "decision_summary",
        "planned_changes",
        "preservation_constraints",
    ):
        if not isinstance(notes.get(field), str) or not notes[field].strip():
            raise ValueError(f"Missing {field} in {selected}")
    edit = read(job / "control_cage.json")
    if label == "final" and edit != read(job / "iterations" / selected / "control_cage.json"):
        raise ValueError("Final cage differs from the observed trial")
    vertices, faces, mesh = load_model_geometry(spec["source_model"])
    rest = read(job / "evidence/control_cage_rest.json")
    changed, jac, matrix, geometry = apply_control_cage(
        vertices, faces, np.asarray(spec["initial_matrix_world_z_up"]), rest, edit
    )
    report = {
        "geometry": geometry,
        "notes": notes,
        "iteration": label,
        "matrix_native_to_world_z_up": matrix.tolist(),
        "status": "rejected_geometry",
    }
    if geometry["geometry_passed"]:
        with tempfile.TemporaryDirectory(dir=job) as temp:
            native = Path(temp) / "native.glb"
            report["preservation"] = write_geometry_candidate(
                mesh, split_primitives(mesh, changed, jac), native
            )
            projection = mesh_observation(job, label, changed, faces, matrix, rest, edit, native)
            report.update(
                status="candidate_needs_review" if projection["passed"] else "projection_failed",
                projection=projection,
                scan_diagnostic=measure_scan_fit(
                    changed, faces, matrix, np.load(job / "evidence/scan_z_up.npz")["points"]
                ),
            )
    else:
        out.mkdir(parents=True)
    write(out / "control_cage.json", edit)
    write(out / "report.json", report)
    return report


def split_primitives(mesh, vertices, gradients):
    offset = 0
    pieces = []
    for _, points, _ in mesh.primitives:
        count = len(points)
        pieces.append((vertices[offset : offset + count], gradients[offset : offset + count]))
        offset += count
    return pieces


class MeshRefiner:
    """Bind fixed-lattice trials to an assembled mesh and a stable direct parent."""

    def __init__(self, settings):
        self.settings = settings

    def prepare(self, job, current_room, current_blend, obj, observations):
        job.mkdir()
        evidence = job / "evidence"
        evidence.mkdir()
        (job / "scratch/round_notes").mkdir(parents=True)
        assets = read(current_room / "manifest.json")["assets"]
        asset = next(a for a in assets if a["maps_to_prim"] == obj["id"])
        model = current_room / asset["glb"]
        vertices, faces, _ = load_model_geometry(model)
        ids = [obj["id"]] + ([obj["parent_id"]] if obj["parent_id"] else [])
        source = (
            {"blend": str(current_blend)}
            if current_blend
            else {
                "room": str(current_room),
                "assets": str(current_room),
                "observations": str(observations),
            }
        )
        extract_object_geometry(
            self.settings["blender"],
            job / "geometry",
            ids,
            source_model=str(model),
            inventory=True,
            **source,
        )
        matrix = np.asarray(read(job / "geometry/placement.json"))
        native = transform_points(vertices, matrix)
        placed = np.load(job / "geometry" / (obj["id"] + ".npz"))["vertices"]
        if (
            max(cKDTree(native).query(placed)[0].max(), cKDTree(placed).query(native)[0].max())
            > 0.0002
        ):
            raise ValueError("Native mesh placement disagrees with the evaluated room")
        instances = observations.parents[1] / "evidence/instances"
        instance = read(instances / "manifest.json")
        cloud = Path(obj["point_cloud"])
        if file_sha256(cloud) != instance["products"][str(cloud.relative_to(instances))]:
            raise ValueError(f"Changed instance cloud {cloud}")
        cloud_data = PlyData.read(cloud)["vertex"]
        scan = np.column_stack([cloud_data[k] for k in "xyz"]).astype(float)
        if np.isfinite(scan).all() and len(scan) < 80:
            raise SparseScan(f"Only {len(scan)} finite instance points")
        train, hold = split_scan_points(scan)
        ov, of = observed_surface(instances, obj["id"])
        np.savez(evidence / "observed_surface.npz", vertices=ov, faces=of)
        np.savez(evidence / "scan_z_up.npz", points=scan)
        views = []
        for v in obj["views"]:
            view = {k: str(value) if isinstance(value, Path) else value for k, value in v.items()}
            with Image.open(view["depth"]) as depth:
                pixels, measured = visible_scan_pixels(scan, view, np.array(depth))
            path = evidence / f"{view['frame_id']}_pixels.npz"
            np.savez(path, pixels=pixels, measured_depth=measured)
            views.append({**view, "pixel_evidence": str(path)})
        spec = {
            "id": obj["id"],
            "parent_id": obj["parent_id"],
            "source_model": str(model),
            "blender": self.settings["blender"],
            "views": views,
            "initial_matrix_world_z_up": matrix.tolist(),
            "max_trials": self.settings["mesh_max_trials"],
            "baseline_training": measure_scan_fit(vertices, faces, matrix, scan[train]),
            "baseline_held_out": measure_scan_fit(vertices, faces, matrix, scan[hold]),
            "photo_mask_status": "not_supplied",
        }
        write(job / "experiment.json", spec)
        rest, edit = prepare_control_cage(vertices)
        write(evidence / "control_cage_rest.json", rest)
        write(job / "control_cage.json", edit)
        mesh_observation(job, "before", vertices, faces, matrix, rest, edit, model)
        protected = [
            model,
            job / "experiment.json",
            job / "geometry/protected_scene.json",
            *evidence.iterdir(),
            *(job / "geometry").glob("*.npz"),
        ]
        for view in views:
            protected.extend((Path(view["image"]), Path(view["depth"])))
        write(job / "protected.json", {str(p): file_sha256(p) for p in protected})

    async def edit(self, job):
        """Run file-based lattice inspection and a separate read-only image review; replay latest."""
        settings = self.settings
        spec = read(job / "experiment.json")
        prompt = Path(__file__).with_name("control_cage_prompt.md").read_text()
        prompt = (
            prompt.replace("@RUN@", str(job))
            .replace("@PYTHON@", sys.executable)
            .replace("@TRIALS@", str(spec["max_trials"]))
            .replace("@LAST@", f"trial_{spec['max_trials']:02d}")
        )
        protected = file_sha256(job / "protected.json")
        name = Path(spec["source_model"]).parent.name
        reported_trials = set()
        usage = []
        for attempt in range(6):
            extra = ""
            if attempt:
                done = sorted(p.name for p in (job / "iterations").glob("trial_*"))
                extra = f"\nContinue after a capacity error. Existing trials: {done}. Preserve the total trial budget."
            session = SessionSpec(
                prompt + extra,
                job,
                settings["model"],
                settings["reasoning_effort"],
                settings["timeout_seconds"],
                settings.get("mesh_step_budget", 70),
            )
            terminal = None
            async for event in CodexHarness().run(session):
                for report in sorted((job / "iterations").glob("trial_*/report.json")):
                    if report not in reported_trials:
                        reported_trials.add(report)
                        trial = report.parent.name.removeprefix("trial_")
                        print(
                            f"    {name} · measured trial {trial}/{spec['max_trials']}", flush=True
                        )
                if isinstance(event, SessionResult):
                    terminal = event
            if terminal:
                usage.append((terminal.raw or {}).get("usage"))
            if terminal and not terminal.stopped and not terminal.is_error:
                break
            message = terminal.result if terminal else "Missing terminal event"
            if attempt == 5 or not any(
                v in message.lower()
                for v in (
                    "at capacity",
                    "rate limit",
                    "usage limit",
                    "quota exceeded",
                    "too many requests",
                )
            ):
                raise RuntimeError(message)
            await asyncio.sleep(min(60, 10 * (attempt + 1)))
        if file_sha256(job / "protected.json") != protected:
            raise ValueError("Mesh source protection record changed")
        selection = read(job / "selection.json")
        if selection.get("decision") not in ("accept", "reject", "uncertain"):
            raise ValueError("Invalid cage decision")
        final = inspect_cage(job, "final")
        review = {"decision": "not_run_geometry_failed"}
        if final["geometry"]["geometry_passed"]:
            schema = {
                "type": "object",
                "additionalProperties": False,
                "required": ["decision", "reason", "placement_improved", "uncertainties"],
                "properties": {
                    "decision": {"type": "string", "enum": ["accept", "reject", "uncertain"]},
                    "reason": {"type": "string"},
                    "placement_improved": {"type": "boolean"},
                    "uncertainties": {"type": "array", "items": {"type": "string"}},
                },
            }
            images = [
                job / "iterations" / label / name
                for name in ("overview.jpg", "control_cage.jpg")
                for label in ("before", "final")
            ]
            print(f"    {name} · independent visual review", flush=True)
            review_prompt = REVIEW_PROMPT
            for attempt in range(6):
                try:
                    events = run_codex(
                        resolve_codex(),
                        settings["model"],
                        images[0],
                        review_prompt,
                        job / "review" / str(attempt + 1),
                        settings["timeout_seconds"],
                        additional_images=images[1:],
                        schema=schema,
                    )
                except RuntimeError as exc:
                    if attempt == 5 or not any(
                        v in str(exc).lower()
                        for v in (
                            "at capacity",
                            "rate limit",
                            "usage limit",
                            "quota exceeded",
                            "too many requests",
                        )
                    ):
                        raise
                    await asyncio.sleep(min(60, 10 * (attempt + 1)))
                    continue
                review = response(events)
                usage.extend(e.get("usage") for e in events if e.get("type") == "turn.completed")
                break
            if review["decision"] == "accept" and not review["placement_improved"]:
                review["quality_note"] = (
                    "Review accepted the candidate without confirming improved placement"
                )
        latest = max(
            (p for p in (job / "iterations").glob("trial_*") if (p / "report.json").is_file()),
            key=lambda p: int(p.name.split("_")[1]),
        )
        if file_sha256(job / "protected.json") != protected:
            raise ValueError("Mesh source protection record changed")
        vertices, faces, mesh = load_model_geometry(spec["source_model"])
        rest = read(job / "evidence/control_cage_rest.json")
        changed, jac, matrix, geometry = apply_control_cage(
            vertices,
            faces,
            np.asarray(spec["initial_matrix_world_z_up"]),
            rest,
            read(latest / "control_cage.json"),
        )
        if (
            geometry != read(latest / "report.json")["geometry"]
            or not all(np.isfinite(v).all() for v in (changed, jac, matrix))
            or geometry["new_degenerate_faces"]
            or geometry["jacobian_det_min"] <= 0
        ):
            raise ValueError("Latest mesh cannot be independently replayed as valid geometry")
        world = transform_points(changed, matrix)
        lower, upper = world.min(axis=0), world.max(axis=0)
        center = (lower + upper) / 2
        local = (world - center) @ GLB_TO_Z_UP
        gradient = np.einsum("ij,njk->nik", GLB_TO_Z_UP.T @ matrix[:3, :3], jac)
        model = job / "verified.glb"
        write_geometry_candidate(mesh, split_primitives(mesh, local, gradient), model)
        np.savez(job / "expected_world.npz", vertices=world, faces=faces)
        return {
            "model": str(model),
            "placement": {"center": center.tolist(), "size": (upper - lower).tolist(), "yaw": 0.0},
            "adopted": latest.name,
            "reviewed": selection["iteration"],
            "selection": selection,
            "independent_review": review,
            "quality": "passed"
            if latest.name == selection["iteration"]
            and selection["decision"] == "accept"
            and review["decision"] == "accept"
            and review["placement_improved"]
            and final["status"] == "candidate_needs_review"
            else "needs_review",
            "usage": usage,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    print(json.dumps(inspect_cage(args.run.resolve(), args.label), indent=2))

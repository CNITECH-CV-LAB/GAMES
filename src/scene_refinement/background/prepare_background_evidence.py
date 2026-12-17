"""Prepare the original OPEN evidence layout from GAMES training observations."""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData

from scene_parsing.prepare_observations import ScanNetPPScene
from utils.store_artifacts import file_sha256

from ..room.rebuild_room import read_shell
from ..room.render_observations import (
    WallPlane,
    load_frame_calibration,
    project_camera_points,
    wall_planes_from_shell,
    world_to_camera,
)
from .evidence_helpers import contact_sheets
from .evidence_helpers.read_scan import C_ARKIT_TO_BLENDER, Scan

README = """\
# Evidence pack — {scan_name}

All units metres. Two world frames appear in this data:
* **ARKit world** (Y up): `frame_NNNNN.json["cameraPoseARFrame"]` (row-major 4x4 camera->world),
  the available point cloud and `room.usdz` (see the inventory below).
* **Blender world** (Z up), which `Room.py` and every helper output use:
  `world_blender = Rx(+90) @ world_arkit`  (y_arkit -> z_blender, z_arkit -> -y_blender).
The ARKit camera looks down its local -Z with +Y up — Blender's camera convention — so a photo's
Blender camera matrix is simply `Rx(90) @ cameraPoseARFrame`. `helpers/arkit_cameras.py` builds
those cameras inside Blender; `Room.py` already carries them as `cam_NNNNN`.

## scan/
* `frame_NNNNN.jpg` — {n_frames} photographs in the source pixel orientation ({w}x{h}).
  Pixel coordinates (u right, v down) refer to the stored undistorted image. `frame_NNNNN.json` — its pose and 3x3 `intrinsics` (fx 0 cx / 0 fy cy / 0 0 1).
{geometry_inventory}

## stitches/
One head-on (rectified) image per wall/floor/ceiling plus an unknown-mask (white = not observed).
Furniture smears onto the plane; the material is what is behind it.

## helpers/  (`import sys; sys.path.insert(0, "evidence/helpers")`)
```python
from read_scan import Scan; import measure, rectify, contact_sheets
S = Scan("evidence/scan")
measure.probe_depth(S, 12, 960, 720)                 # available depth -> Blender xyz; conf=None if absent
measure.triangulate(S, [(12, (u, v)), (14, (u, v))]) # same feature in 2+ photos -> xyz
measure.height_profile(S, (x0, y0, x1, y1), floor_z=SHELL["floor_z"])   # peaks = horizontal surfaces
measure.pcd_slice(S, 0.70, 0.80, out_png="slice.png", floor_z=SHELL["floor_z"])  # a plan at one height
rectify.rectify_region(S, 12, quad_px, "textures/monitor.png", (1024, 640))     # photo quad -> texture
```
Only use helpers whose input data exists. Check measured floor height against the photographs and
the current SHELL; neither a histogram peak nor the existing scene is guaranteed correct.
`arkit_cameras.py` runs inside Blender only (`blender -b Room.blend --python your_script.py`).

## contact_sheets/
Every photograph, upright, numbered — look at all of them before building anything.
"""


def _facts(scan_dir: Path) -> dict:
    """Numbers the README quotes — read from the files, never assumed."""
    facts = {"n_frames": 0, "w": "?", "h": "?", "dw": "?", "dh": "?", "n_points": "?"}
    try:
        from PIL import Image

        jsons = sorted(
            f for f in os.listdir(scan_dir) if f.startswith("frame_") and f.endswith(".json")
        )
        facts["n_frames"] = len(jsons)
        if jsons:
            i = jsons[0][6:11]
            with Image.open(scan_dir / f"frame_{i}.jpg") as im:
                facts["w"], facts["h"] = im.size
            dp = scan_dir / f"depth_{i}.png"
            if dp.is_file():
                with Image.open(dp) as im:
                    facts["dw"], facts["dh"] = im.size
        pcd = scan_dir / "pointcloud.pcd"
        if pcd.is_file():
            with open(pcd, "rb") as fh:
                for _ in range(12):
                    line = fh.readline().decode("ascii", errors="replace")
                    if line.startswith("POINTS"):
                        facts["n_points"] = int(line.split()[1])
                        break
    except Exception:  # noqa: BLE001 — a README with '?' beats no pack
        pass
    meta_path = scan_dir / "capture_evidence.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    depth_count = len(list(scan_dir.glob("depth_*.png")))
    conf_count = len(list(scan_dir.glob("conf_*.png")))
    inventory = [
        f"* Depth: {depth_count} frame(s); source: {meta.get('depth_source', 'unspecified; verify provenance')}. "
        "When present, depth_NNNNN.png is millimetre camera-Z depth (0 = invalid); "
        f"size {facts['dw']}x{facts['dh']}. Scale RGB intrinsics to that resolution.",
        f"* Confidence: {conf_count} frame(s). Missing confidence is NOT high confidence; "
        "Scan.conf() returns None and depth measurements return conf=None.",
    ]
    npy = scan_dir / "pointcloud.npy"
    if npy.is_file():
        import numpy as np

        facts["n_points"] = len(np.load(npy, mmap_mode="r", allow_pickle=False))
        inventory.append(
            f"* pointcloud.npy: {facts['n_points']} xyz vertices, Y-up metres, "
            f"source: {meta.get('pointcloud_source', 'unspecified')}. "
            "Scan.pcd() reads it directly; Scan.pcd_blender() converts to Z-up."
        )
    elif (scan_dir / "pointcloud.pcd").is_file():
        inventory.append(f"* pointcloud.pcd: {facts['n_points']} xyz points in Y-up metres.")
    else:
        inventory.append("* Point cloud unavailable; height_profile and pcd_slice cannot be used.")
    if (scan_dir / "scan_mesh_source.ply").is_file():
        inventory.append(
            "* scan_mesh_source.ply: source ScanNet++ mesh, NOT already converted to Y-up. "
            "Use source_to_usd_y_up in capture_evidence.json before comparing with Scan.pose(); "
            "use the additional Rx(+90) transform for Blender world."
        )
    if (scan_dir / "room.usdz").is_file():
        inventory.append(
            "* room.usdz: compatibility room structure and semantic boxes, not a scan mesh."
        )
    if meta:
        inventory.append(
            "* capture_evidence.json: provenance, per-frame availability and mesh coordinate transform."
        )
    facts["geometry_inventory"] = "\n".join(inventory)
    return facts


def prepare_background_evidence(room: Path, observations: Path) -> Path:
    """Link original RGB/depth, convert poses and aligned points to the OPEN measurement basis."""
    job = room.parent
    manifest = json.loads(observations.read_text())
    cloud = ScanNetPPScene.load(Path(manifest["request"]["scene"]))
    scan = job / "capture"
    scan.mkdir()
    axes = np.diag([1.0, -1.0, -1.0, 1.0])
    to_y = np.linalg.inv(C_ARKIT_TO_BLENDER)
    hashes = manifest["inputs"]["source_sha256"]
    ids = set()
    for frame in manifest["frames"]:
        idx = frame["frame_index"]
        if idx in ids or frame["split"] != "train":
            raise ValueError(f"Invalid training frame {idx}")
        ids.add(idx)
        rgb = Path(frame["image"])
        depth = observations.parent / frame["depth"]
        if file_sha256(rgb) != hashes[str(rgb)] or file_sha256(depth) != frame["sha256"]:
            raise ValueError(f"Observation changed: {rgb.name}")
        stem = f"frame_{idx:05d}"
        (scan / (stem + ".jpg")).symlink_to(rgb)
        (scan / f"depth_{idx:05d}.png").symlink_to(depth.resolve())
        pose = to_y @ np.asarray(frame["camera_to_world_cv_source_z_up"]) @ axes
        (scan / (stem + ".json")).write_text(
            json.dumps(
                dict(
                    frame_index=idx,
                    image_size=frame["image_size"],
                    intrinsics=np.asarray(frame["K"]).ravel().tolist(),
                    cameraPoseARFrame=pose.ravel().tolist(),
                )
            )
        )
    data = PlyData.read(cloud.point_cloud)["vertex"]
    xyz = np.column_stack([data[k] for k in ("x", "y", "z")])
    transform = to_y @ cloud.cloud_to_scene
    np.save(
        scan / "pointcloud.npy", (xyz @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
    )
    (scan / "capture_evidence.json").write_text(
        json.dumps(
            dict(
                image_orientation="upright",
                depth_source="Pi3X aligned cloud projected into calibrated training cameras",
                pointcloud_source="Aligned Pi3X cloud in Y-up metres",
                source_to_usd_y_up=to_y.tolist(),
            )
        )
    )
    pack = job / "evidence"
    pack.mkdir()
    (pack / "scan").symlink_to(scan)
    refs = job / "surface_ref"
    stitch_surfaces(scan, refs, read_shell(room), cloud.scene_id)
    (pack / "stitches").symlink_to(refs)
    shutil.copytree(
        Path(__file__).parent / "evidence_helpers",
        pack / "helpers",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (pack / "README.md").write_text(README.format(scan_name=cloud.scene_id, **_facts(scan)))
    contact_sheets.build(Scan(str(scan)), str(pack / "contact_sheets"), rotate_cw=False)
    if len(list((pack / "contact_sheets").glob("sheet_*.jpg"))) != (len(ids) + 11) // 12:
        raise RuntimeError("Incomplete observation contact sheets")
    return pack


def find_frame_pairs(scene_dir: str | Path) -> list[tuple[Path, Path]]:
    """All (rgb_jpg, meta_json) capture pairs in a scene dir (also checks images/)."""
    scene_dir = Path(scene_dir)
    pairs: list[tuple[Path, Path]] = []
    for json_path in sorted(scene_dir.glob("frame_*.json")):
        jpg = json_path.with_suffix(".jpg")
        if jpg.exists():
            pairs.append((jpg, json_path))
        elif (scene_dir / "images" / jpg.name).exists():
            pairs.append((scene_dir / "images" / jpg.name, json_path))
    return pairs


def _bilinear_sample(image: np.ndarray, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    x, y = pixels[:, 0], pixels[:, 1]
    valid = (x >= 0) & (x <= w - 2) & (y >= 0) & (y <= h - 2)
    colors = np.zeros((len(pixels), 3), dtype=np.float32)
    if not np.any(valid):
        return colors, valid
    xv, yv = x[valid], y[valid]
    x0 = np.floor(xv).astype(np.int32)
    y0 = np.floor(yv).astype(np.int32)
    dx = (xv - x0)[:, None]
    dy = (yv - y0)[:, None]
    c00 = image[y0, x0].astype(np.float32)
    c10 = image[y0, x0 + 1].astype(np.float32)
    c01 = image[y0 + 1, x0].astype(np.float32)
    c11 = image[y0 + 1, x0 + 1].astype(np.float32)
    colors[valid] = (
        c00 * (1 - dx) * (1 - dy) + c10 * dx * (1 - dy) + c01 * (1 - dx) * dy + c11 * dx * dy
    )
    return colors, valid


def _sample_depth_m(depth_image, conf_image, pixels, image_size):
    image_w, image_h = image_size
    dh, dw = depth_image.shape[:2]
    finite = np.all(np.isfinite(pixels), axis=1) & np.all(np.abs(pixels) < 1e6, axis=1)
    x = np.zeros(len(pixels), dtype=np.int32)
    y = np.zeros(len(pixels), dtype=np.int32)
    if np.any(finite):
        x[finite] = np.rint(pixels[finite, 0] * dw / image_w).astype(np.int32)
        y[finite] = np.rint(pixels[finite, 1] * dh / image_h).astype(np.int32)
    valid = finite & (x >= 0) & (x < dw) & (y >= 0) & (y < dh)
    depth_m = np.full(len(pixels), np.nan, dtype=np.float32)
    if np.any(valid):
        raw = depth_image[y[valid], x[valid]].astype(np.float32)
        depth_m[valid] = raw / 1000.0  # ARKit depth PNG is uint16 millimetres
        valid[valid] &= raw > 0
    if conf_image is not None and np.any(valid):
        conf = np.zeros(len(pixels), dtype=np.uint8)
        conf[valid] = conf_image[y[valid], x[valid]]
        valid &= conf > 0
    return depth_m, valid


def _depth_path(image_path: Path, prefix: str) -> Path:
    return image_path.with_name(f"{prefix}_{image_path.stem.replace('frame_', '')}.png")


def _plane_grid(plane: WallPlane, ppm: int):
    """Regular ortho grid of world points across the wall (and an all-True mask)."""
    w = max(64, int(math.ceil(plane.width_m * ppm)))
    h = max(64, int(math.ceil(plane.height_m * ppm)))
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
    ys = 0.5 - (np.arange(h, dtype=np.float32) + 0.5) / h
    uu, vv = np.meshgrid(xs * plane.width_m, ys * plane.height_m)
    points = plane.center + uu[..., None] * plane.u_axis + vv[..., None] * plane.v_axis
    return points.reshape(-1, 3), w, h


def stitch_wall(
    plane: WallPlane,
    frame_pairs: Sequence[tuple[Path, Path]],
    out_path: str | Path,
    pixels_per_meter: int = 220,
    max_frames: int | None = None,
    use_depth_occlusion: bool = True,
    depth_tolerance_m: float = 0.08,
    annotate: bool = True,
    fill_holes: bool = True,
    relax_facing: float = 0.05,
) -> dict:
    """Stitch one wall -> writes <out_path> (+ _known_mask.png / _unknown_mask.png).
    Returns a result dict (coverage, size, paths, frames_used).

    Coverage is built in two best-frames-first passes: a STRICT pass (depth-verified,
    head-on facing > 0.12) lays down clean pixels, then — if ``fill_holes`` — a RELAXED
    pass (depth-occlusion dropped, grazing allowed down to ``relax_facing``) fills only
    the pixels the strict pass left blank. Clean observations always win; the relaxed
    pixels just plug the holes that noisy/missing ARKit depth and oblique-only views
    would otherwise leave unobserved."""
    out_path = Path(out_path)
    points, W, H = _plane_grid(plane, pixels_per_meter)
    n = len(points)
    best_score = np.zeros(n, dtype=np.float32)
    best_color = np.zeros((n, 3), dtype=np.float32)
    observations = np.zeros(n, dtype=np.uint16)
    frame_obs: list[dict] = []
    used = 0

    pairs = frame_pairs[:max_frames] if max_frames is not None else frame_pairs
    for image_path, json_path in pairs:
        image = np.asarray(Image.open(image_path).convert("RGB"))
        img_h, img_w = image.shape[:2]
        intrinsics, pose = load_frame_calibration(json_path)
        cam = world_to_camera(points, pose)
        depth = -cam[:, 2]
        in_front = depth > 0.08
        pixels = project_camera_points(cam, intrinsics)
        sampled, inside = _bilinear_sample(image, pixels)

        depth_visible = np.ones(n, dtype=bool)
        # OCCLUDED = depth data EXISTS and measures something clearly in FRONT of the wall point
        # (a chair/desk/etc). Used to keep foreground objects out of BOTH passes — the relaxed
        # hole-fill must still drop these, only relaxing where depth is genuinely MISSING.
        confirmed_occluded = np.zeros(n, dtype=bool)
        if use_depth_occlusion:
            dpath, cpath = _depth_path(image_path, "depth"), _depth_path(image_path, "conf")
            if dpath.exists():
                depth_img = np.asarray(Image.open(dpath))
                conf_img = np.asarray(Image.open(cpath)) if cpath.exists() else None
                obs_depth, dvalid = _sample_depth_m(depth_img, conf_img, pixels, (img_w, img_h))
                depth_visible = dvalid & (obs_depth + depth_tolerance_m >= depth)
                # wall point is >occl_margin BEHIND the measured surface → a foreground object
                # (chair/desk) sits in front. Margin > tol so depth noise doesn't punch holes.
                occl_margin = max(depth_tolerance_m, 0.15)
                confirmed_occluded = dvalid & (depth - obs_depth > occl_margin)

        cam_pos = pose[:3, 3]
        to_cam = cam_pos[None, :] - points
        dist = np.linalg.norm(to_cam, axis=1)
        to_cam /= np.maximum(dist[:, None], 1e-6)
        to_cam = np.nan_to_num(to_cam)
        with np.errstate(invalid="ignore", over="ignore"):
            facing = np.abs(np.sum(to_cam * np.nan_to_num(plane.normal)[None, :], axis=1))
        facing[~np.isfinite(facing)] = 0.0
        margin = np.minimum.reduce(
            [pixels[:, 0], pixels[:, 1], img_w - 1 - pixels[:, 0], img_h - 1 - pixels[:, 1]]
        )
        edge_weight = np.clip(margin / 120.0, 0.0, 1.0)
        score = (facing**2) * edge_weight / np.maximum(dist, 0.3)  # head-on, central, close
        score[~np.isfinite(score)] = 0.0

        # relaxed (hole-fill) base now EXCLUDES depth-confirmed foreground occluders, so chairs /
        # desks in front of the wall no longer get smeared onto the plane; only genuinely
        # missing-depth holes get filled from oblique frames.
        base = in_front & inside & (facing > relax_facing) & ~confirmed_occluded
        strict = base & depth_visible & (facing > 0.12)
        scount = int(np.count_nonzero(strict))
        rcount = int(np.count_nonzero(base))
        if scount or rcount:
            frame_obs.append(
                {
                    "strict": strict,
                    "relaxed": base,
                    "score": score,
                    "sampled": sampled,
                    "squality": float(np.mean(score[strict]) * scount) if scount else 0.0,
                    "rquality": float(np.mean(score[base]) * rcount) if rcount else 0.0,
                }
            )
        observations += strict.astype(np.uint16)
        used += 1

    # best-frames-first, fill-only (no blending, no overwrite). Pass 1 STRICT lays clean
    # depth-verified pixels; pass 2 RELAXED fills only the still-blank holes.
    passes = [("strict", "squality")] + ([("relaxed", "rquality")] if fill_holes else [])
    for mask_key, q_key in passes:
        for it in sorted(frame_obs, key=lambda d: d[q_key], reverse=True):
            fill = it[mask_key] & (best_score <= 0)
            if np.any(fill):
                best_score[fill] = np.maximum(it["score"][fill], 1e-6)  # >0 marks it filled
                best_color[fill] = it["sampled"][fill]

    filled = best_score > 0
    canvas = np.full((n, 3), 236, dtype=np.uint8)  # unobserved = light gray
    canvas[filled] = np.clip(best_color[filled], 0, 255).astype(np.uint8)
    out = canvas.reshape(H, W, 3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(out)
    if annotate:
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle((0, 0, img.width - 1, img.height - 1), outline=(40, 40, 40, 220), width=2)
        d.text(
            (12, 10),
            plane.name,
            fill=(255, 255, 255, 255),
            stroke_width=3,
            stroke_fill=(0, 0, 0, 180),
        )
    img.save(out_path, quality=94)

    known = (filled.astype(np.uint8) * 255).reshape(H, W)
    unknown = ((~filled).astype(np.uint8) * 255).reshape(H, W)
    known_path = out_path.with_name(f"{out_path.stem}_known_mask.png")
    unknown_path = out_path.with_name(f"{out_path.stem}_unknown_mask.png")
    Image.fromarray(known).save(known_path)
    Image.fromarray(unknown).save(unknown_path)

    return {
        "name": plane.name,
        "image": str(out_path),
        "known_mask": str(known_path),
        "unknown_mask": str(unknown_path),
        "size_px": [W, H],
        "surface_size_m": [plane.width_m, plane.height_m],
        "frames_used": used,
        "coverage": float(np.count_nonzero(filled) / n),
        "strict_coverage": float(np.count_nonzero(observations > 0) / n),
        "mean_observations_per_pixel": float(np.mean(observations)),
        "stitch_strategy": (
            "best_frames_first_fill_only_no_blend"
            + ("_strict+relaxed_holefill" if fill_holes else "")
        ),
    }


LOW_COVERAGE = float(os.environ.get("HARNESS_TRIAGE_LOWCOV", "0.22"))  # < this -> barely observed

PLAIN_EDGE_MED = float(os.environ.get("HARNESS_TRIAGE_EDGE", "3.0"))  # median gradient (0..255/px)

BAND_N = int(os.environ.get("HARNESS_BAND_N", "6"))  # horizontal strips per wall

BAND_COLOR_DELTA = float(os.environ.get("HARNESS_BAND_COLOR", "26"))  # RGB dist from wall colour

BAND_EDGE_DELTA = float(os.environ.get("HARNESS_BAND_EDGE", "1.6"))  # extra median gradient vs wall


def _wall_world_corners(plane) -> np.ndarray:
    """The 4 world-space corners of a WallPlane (centre +/- half-width u +/- half-height v)."""
    u = plane.u_axis * (plane.width_m / 2.0)
    v = plane.v_axis * (plane.height_m / 2.0)
    c = plane.center
    return np.array([c - u - v, c + u - v, c + u + v, c - u + v], dtype=float)


def _derive_floor_ceiling(WallPlane, planes):
    """Floor + ceiling planes from the wall corners: an axis-aligned ground rectangle
    (XZ bounding box of the walls) placed at the wall-bottom and wall-top heights.
    Floor normal points up (+Y), ceiling normal points down (-Y) — both face the room,
    so the cameras see them. Slightly larger than the true floor polygon, but the
    known/unknown mask marks the unobserved corners, so the over-extent is harmless."""
    corners = np.vstack([_wall_world_corners(p) for p in planes])
    y_floor, y_ceil = float(corners[:, 1].min()), float(corners[:, 1].max())
    xmin, xmax = float(corners[:, 0].min()), float(corners[:, 0].max())
    zmin, zmax = float(corners[:, 2].min()), float(corners[:, 2].max())
    cx, cz = (xmin + xmax) / 2.0, (zmin + zmax) / 2.0
    width, depth = max(xmax - xmin, 0.2), max(zmax - zmin, 0.2)
    floor = WallPlane(
        "Floor0",
        np.array([cx, y_floor, cz]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([0.0, 1.0, 0.0]),
        width,
        depth,
    )
    ceiling = WallPlane(
        "Ceiling0",
        np.array([cx, y_ceil, cz]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, -1.0, 0.0]),
        width,
        depth,
    )
    return floor, ceiling


def _band_profile(img: np.ndarray, known: np.ndarray, height_m: float) -> dict:
    """Slice the rectified wall into BAND_N horizontal strips (floor->top) and flag the band(s)
    whose colour / texture deviates from the wall's dominant strips — a likely tiled splashback,
    wainscot, dado or feature band that the whole-wall triage flattens away. Returns
    {bands:[{v_lo,v_hi,color_hex,edge_med,coverage}], flag:{v_lo,v_hi,color_hex,reason}|None}."""
    H, W = known.shape
    gray = img.mean(axis=2)
    gy, gx = np.gradient(gray)
    grad = np.hypot(gx, gy)
    bands = []
    for i in range(BAND_N):  # band i = i-th strip up from the FLOOR (image row 0 = wall TOP)
        v_lo, v_hi = height_m * i / BAND_N, height_m * (i + 1) / BAND_N
        r0 = int(round(H * (1.0 - (i + 1) / BAND_N)))
        r1 = int(round(H * (1.0 - i / BAND_N)))
        m = known[r0:r1]
        rec = {
            "v_lo": round(v_lo, 2),
            "v_hi": round(v_hi, 2),
            "coverage": round(float(m.mean()), 2),
        }
        if m.sum() >= 32:
            px = img[r0:r1][m]
            col = [int(v) for v in np.median(px, axis=0)]
            rec |= {
                "color_rgb": col,
                "color_hex": "#%02x%02x%02x" % tuple(col),
                "edge_med": round(float(np.median(grad[r0:r1][m])), 2),
            }
        else:
            rec |= {"color_rgb": None, "color_hex": None, "edge_med": None}
        bands.append(rec)

    valid = [b for b in bands if b["color_rgb"] and b["coverage"] >= 0.25]
    if len(valid) < 3:
        return {"bands": bands, "flag": None}
    base_col = np.median([b["color_rgb"] for b in valid], axis=0)  # the plain-wall colour/texture
    base_edge = float(np.median([b["edge_med"] for b in valid]))
    flagged = []
    for b in valid:
        dcol = float(np.linalg.norm(np.array(b["color_rgb"], float) - base_col))
        dedge = b["edge_med"] - base_edge
        if dcol >= BAND_COLOR_DELTA or dedge >= BAND_EDGE_DELTA:
            flagged.append((b, dcol, dedge))
    if not flagged:
        return {"bands": bands, "flag": None}
    lo = min(b["v_lo"] for b, _, _ in flagged)
    hi = max(b["v_hi"] for b, _, _ in flagged)
    b0, dc, de = max(flagged, key=lambda t: max(t[1] / BAND_COLOR_DELTA, t[2] / BAND_EDGE_DELTA))
    why = []
    if dc >= BAND_COLOR_DELTA:
        why.append(f"colour {b0['color_hex']} differs from the wall (Δ{dc:.0f})")
    if de >= BAND_EDGE_DELTA:
        why.append(f"more pattern/texture here (edge {b0['edge_med']} vs {base_edge:.1f})")
    return {
        "bands": bands,
        "flag": {
            "v_lo": round(lo, 2),
            "v_hi": round(hi, 2),
            "color_hex": b0["color_hex"],
            "reason": "; ".join(why),
        },
    }


def _triage_one(
    image_path: Path, unknown_mask_path: Path, coverage: float, height_m: float | None = None
) -> dict:
    """Classify a surface from the KNOWN region of its stitch.
    plain: low colour spread + low edge energy (uniform paint/plaster).
    detailed: structured colour/pattern (tile, wood planks, feature wall, splashback).
    low_coverage: barely observed — don't focus; lean on the shared material / obliques."""
    img = np.asarray(Image.open(image_path).convert("RGB")).astype(np.float32)
    unknown = np.asarray(Image.open(unknown_mask_path).convert("L")) > 127
    known = ~unknown
    if known.sum() < 64:
        return {
            "class": "low_coverage",
            "coverage": round(coverage, 3),
            "color_rgb": None,
            "color_hex": None,
            "color_mad": None,
            "edge_med": None,
            "edge_p90": None,
        }
    px = img[known]
    color_rgb = [int(v) for v in np.median(px, axis=0)]
    color_mad = float(np.median(np.abs(px - np.median(px, axis=0))))  # robust spread (reported)
    gray = img.mean(axis=2)
    gy, gx = np.gradient(gray)
    g = np.hypot(gx, gy)[known]
    edge_med = float(np.median(g))  # robust pattern signal -> the gate
    edge_p90 = float(np.percentile(g, 90))  # how strong the strongest structure is

    if coverage < LOW_COVERAGE:
        cls = "low_coverage"
    elif edge_med < PLAIN_EDGE_MED:
        cls = "plain"
    else:
        cls = "detailed"
    # localize a sub-wall material band (tiled splashback / wainscot / dado) — walls only
    band = _band_profile(img, known, height_m) if height_m else {"bands": [], "flag": None}
    return {
        "class": cls,
        "coverage": round(coverage, 3),
        "color_rgb": color_rgb,
        "color_hex": "#%02x%02x%02x" % tuple(color_rgb),
        "color_mad": round(color_mad, 1),
        "edge_med": round(edge_med, 2),
        "edge_p90": round(edge_p90, 2),
        "bands": band["bands"],
        "band_flag": band["flag"],
    }


def _pooled_wall_color(surfaces: list[dict]) -> dict | None:
    """One shared wall colour from the pooled plain walls (most rooms = one wall finish).
    Median of the plain walls' measured colours, weighted by coverage."""
    plains = [
        s
        for s in surfaces
        if s["name"].startswith("Wall")
        and s["triage"]["class"] == "plain"
        and s["triage"]["color_rgb"]
    ]
    if not plains:
        return None
    cols = np.array([s["triage"]["color_rgb"] for s in plains], dtype=float)
    rgb = [int(v) for v in np.median(cols, axis=0)]
    return {
        "color_rgb": rgb,
        "color_hex": "#%02x%02x%02x" % tuple(rgb),
        "from_walls": [s["name"] for s in plains],
    }


def stitch_surfaces(
    scan_dir: Path, surface_ref: Path, shell: dict, scan_name: str, ppm: int = 160
) -> dict:
    planes = wall_planes_from_shell(shell)
    if not planes:
        raise ValueError("Editable shell has no wall planes")
    manifest_path = surface_ref / "surface_ref_manifest.json"

    floor, ceiling = _derive_floor_ceiling(WallPlane, planes)
    frame_pairs = find_frame_pairs(scan_dir)
    if not frame_pairs:
        raise SystemExit(f"no frame_*.jpg/json pairs in {scan_dir}")

    surface_ref.mkdir(parents=True, exist_ok=True)
    surfaces: list[dict] = []
    for plane in list(planes) + [floor, ceiling]:
        out = surface_ref / f"{plane.name}_stitched.jpg"
        # clean texture (no name/border overlay) so colour sampling is honest
        info = stitch_wall(plane, frame_pairs, out, pixels_per_meter=ppm, annotate=False)
        # band profile is vertical → walls only (height_m = the wall's real height)
        h_m = info["surface_size_m"][1] if plane.name.startswith("Wall") else None
        tri = _triage_one(Path(info["image"]), Path(info["unknown_mask"]), info["coverage"], h_m)
        surfaces.append(
            {
                "name": plane.name,
                "kind": (
                    "floor"
                    if plane.name.startswith("Floor")
                    else "ceiling"
                    if plane.name.startswith("Ceiling")
                    else "wall"
                ),
                "image": info["image"],
                "unknown_mask": info["unknown_mask"],
                "size_m": info["surface_size_m"],
                # The ortho basis this image was rasterised on. Recorded because size_m alone is
                # NOT enough to put world geometry back onto the picture: the caller would have to
                # re-derive centre/axes, and the floor and ceiling deliberately differ in v_axis
                # sign ([0,0,-1] vs [0,0,+1], so both face the room). Guessing that sign mirrors
                # the overlay vertically. Use project_to_surface() rather than reading these raw.
                "center": [float(v) for v in plane.center],
                "u_axis": [float(v) for v in plane.u_axis],
                "v_axis": [float(v) for v in plane.v_axis],
                "triage": tri,
            }
        )
        print(
            f"    {plane.name:9} cov={info['coverage']:.0%} -> {tri['class']:12} "
            f"{tri.get('color_hex') or '--'}",
            flush=True,
        )

    manifest = {
        "scan": scan_name,
        "ppm": ppm,
        "shared_wall_color": _pooled_wall_color(surfaces),
        "surfaces": surfaces,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest

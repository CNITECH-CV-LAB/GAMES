"""Prepare calibrated views, surface observations and texture evidence for appearance edits."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

from utils.store_artifacts import file_sha256 as digest
from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_json as write

from ..room.rebuild_room import english_blender_command


class UnsupportedCandidateEdit(RuntimeError):
    pass


def run_blender(request, directory, blender=None, *, render_device=None):
    if render_device is not None:
        request = dict(request, render_device=render_device)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    request_path, report_path = directory / "request.json", directory / "result.json"
    view_count = len(request.get("views") or []) if request.get("render_dir") else 0
    timeout_seconds = max(900, 300 + 180 * view_count)
    write(request_path, request)
    write(
        directory / "execution.json",
        {"timeout_seconds": timeout_seconds, "render_view_count": view_count},
    )
    report_path.unlink(missing_ok=True)
    env = os.environ.copy()
    env.setdefault("ALSOFT_DRIVERS", "null")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH")))
    )
    command = [
        str(blender),
        "-b",
        "-noaudio",
        "--python-exit-code",
        "1",
        "--python",
        str(Path(__file__).resolve().parents[1] / "blender/apply_scene_appearance.py"),
        "--python-expr",
        "import os,sys;sys.stdout.flush();os._exit(0)",
        "--",
        str(request_path),
        str(report_path),
    ]
    with (directory / "blender.log").open("w") as stream:
        result = subprocess.run(
            english_blender_command(command),
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=timeout_seconds,
        )
    report = read(report_path) if report_path.is_file() else {}
    if result.returncode or not report.get("passed"):
        if report.get("unsupported_edit"):
            raise UnsupportedCandidateEdit(report["error"])
        reason = str(
            report.get("error") or f"Blender exited with code {result.returncode}"
        ).splitlines()[0]
        raise RuntimeError(
            f"Appearance render failed: {reason[:240]} (see {directory / 'blender.log'})"
        )
    return report


def assert_inputs_current(inputs):
    for filename, expected in inputs.items():
        path = Path(filename)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Appearance input changed: {path}")


def select_appearance_views(
    surfaces, views, *, max_views=8, distinct_poses=False, shared_views=False
):
    if not 2 <= max_views <= 12:
        raise ValueError("Select between 2 and 12 appearance comparison views")
    per_surface = {}
    frame_scores = {view["frame_id"]: 0.0 for view in views}
    visibility = {view["frame_id"]: set() for view in views}
    for surface in surfaces:
        candidates = []
        for view in views:
            rectangle = project_visible_bounds(surface["bounds"], view)
            if rectangle is None:
                continue
            area = (rectangle[2] - rectangle[0]) * (rectangle[3] - rectangle[1])
            if area < 0.0001:
                continue
            candidates.append((area, view["frame_id"]))
            if surface["owner"] is not None:
                visibility[view["frame_id"]].add(surface["owner"])
            frame_scores[view["frame_id"]] += area
        candidates.sort(key=lambda item: (-item[0], item[1]))
        per_surface[surface["id"]] = [index for _, index in candidates[:2]]
    selected, covered = [], set()
    remaining = set(frame_scores)
    cameras = {
        view["frame_id"]: np.asarray(view["camera_to_world_cv_source_z_up"], dtype=float)
        for view in views
    }

    def novelty(frame):
        if not selected:
            return 0
        return min(
            float(np.linalg.norm(cameras[frame][:3, 3] - cameras[previous][:3, 3]))
            + float(np.linalg.norm(cameras[frame][:3, :3] - cameras[previous][:3, :3]))
            for previous in selected
        )

    while remaining and len(selected) < max_views:
        index = max(
            remaining,
            key=lambda frame: (
                len(visibility[frame] - covered),
                novelty(frame),
                frame_scores[frame],
                -frame,
            ),
        )
        remaining.remove(index)
        if distinct_poses or shared_views:
            remaining.difference_update(
                [
                    other
                    for other in remaining
                    if np.allclose(cameras[other], cameras[index], atol=1e-5)
                ]
            )
        selected.append(index)
        covered |= visibility[index]
    selected_views = [
        next(view for view in views if view["frame_id"] == index) for index in selected
    ]
    # A subset of the twelve views can cover walls and objects occluded in a single holdout image.
    owners = {s["owner"] for s in surfaces if s["owner"]}
    if shared_views:
        return {
            "views": selected_views,
            "fit_frames": selected,
            "holdout_frames": [],
            "shared_views": True,
            "surface_frames": per_surface,
            "holdout_independent": False,
            "unverified_targets": sorted(owners - covered),
        }
    distinct_pairs = {
        (a, b)
        for a in selected
        for b in selected
        if not np.allclose(cameras[a], cameras[b], atol=1e-5)
    }

    def verified(held):
        fit = [index for index in selected if index not in held]
        return {
            owner
            for owner in owners
            if any(
                owner in visibility[a] and owner in visibility[b] and (a, b) in distinct_pairs
                for a in fit
                for b in held
            )
        }

    choices = [
        held
        for count in range(1, len(selected) // 2 + 1)
        for held in itertools.combinations(selected[1:], count)
    ]
    holdout = (
        list(
            max(
                choices, key=lambda held: (len(verified(held)), -len(held), tuple(-i for i in held))
            )
        )
        if choices
        else []
    )
    covered_both = verified(holdout)
    if not covered_both:
        holdout = []
    fit_frames = [index for index in selected if index not in holdout]
    return {
        "views": selected_views,
        "fit_frames": fit_frames,
        "holdout_frames": holdout,
        "surface_frames": per_surface,
        "holdout_independent": bool(holdout),
        "unverified_targets": sorted(owners - covered_both),
    }


def compose_light_fixture_evidence(measurements, views, holdout_frames, directory):
    import cv2
    from PIL import Image

    if not measurements or not measurements.get("fixtures"):
        return {"images": [], "fixtures": [], "unobserved": [], "inputs": {}}
    from plyfile import PlyData

    clouds, sources, missing = {}, {}, []
    for entry in measurements["fixtures"]:
        path = Path(entry["point_cloud"])
        vertex = PlyData.read(path)["vertex"]
        clouds[entry["id"]] = np.column_stack([vertex[k] for k in ("x", "y", "z")])
        sources[str(path)] = digest(path)
    clouds = {
        key: value[np.linspace(0, len(value) - 1, min(len(value), 4096), dtype=int)]
        for key, value in clouds.items()
    }
    best, held = {}, set(holdout_frames)
    for view in views:
        if view["frame_id"] in held:
            continue
        width, height = view["image_size"]
        depth = cv2.imread(view["depth"], cv2.IMREAD_UNCHANGED)
        if (
            depth is None
            or depth.dtype != np.uint16
            or depth.shape != (height, width)
            or not depth.any()
        ):
            raise ValueError(
                "Fixture evidence requires nonempty uint16 depth matching the image dimensions"
            )
        sources[view["depth"]] = digest(Path(view["depth"]))
        official = cv2.imread(view["mask"], cv2.IMREAD_GRAYSCALE) if view.get("mask") else None
        if view.get("mask"):
            sources[view["mask"]] = digest(Path(view["mask"]))
        if view.get("mask") and (
            official is None or official.dtype != np.uint8 or official.shape != depth.shape
        ):
            raise ValueError("Invalid official privacy mask for fixture evidence")
        for identifier, points in clouds.items():
            pixels, z = project_world_points(points, view)
            valid = (
                (z > 0)
                & (pixels[:, 0] >= 0)
                & (pixels[:, 0] < width - 1)
                & (pixels[:, 1] >= 0)
                & (pixels[:, 1] < height - 1)
            )
            indices = np.flatnonzero(valid)
            if not len(indices):
                continue
            integer = np.rint(pixels[indices]).astype(int)
            observed = depth[integer[:, 1], integer[:, 0]]
            visible = (observed > 0) & (np.abs(observed.astype(float) / 1000 - z[indices]) <= 0.1)
            if official is not None:
                allowed = cv2.remap(
                    official.astype(np.float32) / 255,
                    pixels[indices, 0].astype(np.float32).reshape(-1, 1),
                    pixels[indices, 1].astype(np.float32).reshape(-1, 1),
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                ).reshape(-1)
                visible &= allowed >= 1 - 1e-6
            indices = indices[visible]
            if len(indices) < 32:
                continue
            low, high = pixels[indices].min(0), pixels[indices].max(0)
            area = float(np.prod(high - low))
            if area <= 0:
                continue
            fraction = len(indices) / len(points)
            score = fraction * np.sqrt(area)
            if identifier not in best or (score, -view["frame_id"]) > (
                best[identifier]["score"],
                -best[identifier]["frame_id"],
            ):
                best[identifier] = {
                    "frame_id": view["frame_id"],
                    "score": float(score),
                    "visible_fraction": fraction,
                    "low": low,
                    "high": high,
                    "view": view,
                }
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = {
        "images": [],
        "fixtures": [],
        "unobserved": missing,
        "inputs": sources,
        "policy": "Non-holdout images document fixture appearance and state only; do not infer the switch state or reconstruct missing geometry.",
    }
    for identifier in clouds:
        selected = best.get(identifier)
        if selected is None:
            result["unobserved"].append(
                {
                    "id": identifier,
                    "reason": "Insufficient non-holdout images with consistent depth and privacy masks; switch state unconfirmed.",
                }
            )
            continue
        if Path(identifier).name != identifier or identifier in (".", ".."):
            raise ValueError("Fixture IDs cannot contain path separators")
        view, low, high = selected["view"], selected["low"], selected["high"]
        width, height = view["image_size"]
        margin = np.maximum((high - low) * 0.2, 32)
        box = [
            max(0, int(np.floor(low[0] - margin[0]))),
            max(0, int(np.floor(low[1] - margin[1]))),
            min(width, int(np.ceil(high[0] + margin[0]))),
            min(height, int(np.ceil(high[1] + margin[1]))),
        ]
        path = directory / f"{identifier}_frame_{view['frame_id']}.png"
        with Image.open(view["image"]) as image:
            if image.size != (width, height):
                raise ValueError("Fixture image dimensions differ from the camera calibration")
            crop = image.convert("RGB").crop(box)
            if view.get("mask"):
                with Image.open(view["mask"]) as mask:
                    hidden = mask.convert("L").crop(box).point(lambda x: 255 if x < 255 else 0)
                crop.paste((96, 96, 96), mask=hidden)
            crop.save(path)
        row = {key: selected[key] for key in ("frame_id", "score", "visible_fraction")}
        row.update(
            id=identifier,
            crop=str(path),
            box=box,
            image=view["image"],
            depth=view["depth"],
            mask=view.get("mask"),
            role="non_holdout_fixture_state_evidence",
        )
        result["fixtures"].append(row)
        result["images"].append(str(path))
        for source in (view["image"], view["depth"], view.get("mask"), str(path)):
            if source:
                result["inputs"][source] = digest(Path(source))
    write(directory / "source.json", result)
    result["inputs"][str(directory / "source.json")] = digest(directory / "source.json")
    return result


def prepare_fit_color_inputs(views, fit_frames, max_size, directory):
    import cv2

    fit = [view for view in views if view["frame_id"] in fit_frames]
    if not fit or len(fit) != len(set(fit_frames)) or len(set(fit_frames)) != len(fit_frames):
        raise ValueError("Color response selection requires a complete set of unique fit frames")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows, sources = [], {}
    for view in fit:
        width, height = view["image_size"]
        rgb = cv2.imread(view["image"], cv2.IMREAD_COLOR)
        depth = cv2.imread(view["depth"], cv2.IMREAD_UNCHANGED)
        if (
            rgb is None
            or rgb.shape != (height, width, 3)
            or depth is None
            or depth.dtype != np.uint16
            or depth.shape != (height, width)
            or not depth.any()
        ):
            raise ValueError(
                "Color response selection requires calibrated RGB and nonempty uint16 depth of matching dimensions"
            )
        percentage = min(100, max(1, round(100 * max_size / max(view["image_size"]))))
        size = (max(1, width * percentage // 100), max(1, height * percentage // 100))
        reference = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)[..., ::-1]
        valid = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST) > 0
        if view.get("mask"):
            official = cv2.imread(view["mask"], cv2.IMREAD_GRAYSCALE)
            if official is None or official.dtype != np.uint8 or official.shape != depth.shape:
                raise ValueError(
                    "Color response selection requires an official privacy mask of matching dimensions"
                )
            valid &= (
                cv2.resize(official.astype(np.float32) / 255, size, interpolation=cv2.INTER_AREA)
                >= 1 - 1e-6
            )
        for source in (view["image"], view["depth"], view.get("mask")):
            if source:
                sources[source] = digest(Path(source))
        path = directory / f"frame_{view['frame_id']}.npz"
        np.savez_compressed(path, rgb=reference, valid=valid)
        rows.append({"frame_id": view["frame_id"], "data": str(path), "sha256": digest(path)})
    result = {
        "frames": rows,
        "sources": sources,
        "policy": "Fit photographs select one look and exposure for the room. Holdout photographs are excluded.",
    }
    write(directory / "source.json", result)
    return result


def check_texture_edit(surface, operation, linked_inputs):
    policy = surface.get("texture_policy")
    if policy is None:
        return
    kind = operation["kind"]
    if kind in ("photo", "restore_masked_photo") and policy == "photo_content":
        return
    if kind != "parameters":
        raise ValueError(
            "Only confirmed printed fronts permit photo projection; use parameters for other surfaces"
        )
    sockets = {
        "color": "Base Color",
        "roughness": "Roughness",
        "metallic": "Metallic",
        "transmission": "Transmission Weight",
        "ior": "IOR",
        "specular_ior_level": "Specular IOR Level",
        "emission_color": "Emission Color",
        "emission_strength": "Emission Strength",
    }
    if any(key in operation and socket in linked_inputs for key, socket in sockets.items()):
        raise ValueError(
            "Preserve existing texture connections; use the corresponding parameter scale"
        )


CACHE = Path(os.environ.get("GAMES_TEXTURE_CACHE", Path.home() / ".cache/games/textures"))
API = "https://api.polyhaven.com/files/{id}"
_FILES_CACHE = {}
_ASSETS_CACHE = None


def recolor_to_rgb(src_bgr: np.ndarray, rgb, pattern_strength: float = 1.0) -> np.ndarray:
    """src_bgr: HxWx3 BGR uint8. rgb: the target colour (R,G,B) 0-255. Returns BGR uint8."""
    import cv2

    src = src_bgr.astype(np.uint8)
    lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    target = cv2.cvtColor(np.uint8([[list(rgb)]]), cv2.COLOR_RGB2LAB)[0][0].astype(np.float32)
    out = np.empty_like(lab)
    for i in range(3):  # L, a, b: translate each channel's mean onto the target
        ch = lab[:, :, i]
        mean = ch.mean()
        # Keep each pixel's offset from the mean (that IS the pattern), scale it by strength,
        # then re-centre everything on the target mean.
        out[:, :, i] = target[i] + pattern_strength * (ch - mean)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def request_texture_resource(url: str, *, timeout: int):
    import requests

    for attempt in range(3):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            status = exc.response.status_code if exc.response is not None else None
            transient = (
                isinstance(exc, (requests.ConnectionError, requests.Timeout))
                or status == 429
                or (status is not None and status >= 500)
            )
            if not transient or attempt == 2:
                raise
            warnings.warn(
                f"Temporary texture request failure, attempt {attempt + 1}/3: {url}: {exc}",
                RuntimeWarning,
            )
            time.sleep(2**attempt)


def load_texture_metadata(url: str, cached: Path) -> dict:
    if cached.is_file():
        try:
            data = json.loads(cached.read_text())
            if not isinstance(data, dict) or not data:
                raise ValueError("Expected a nonempty texture catalog")
            return data
        except (OSError, ValueError) as exc:
            warnings.warn(f"Invalid cached texture catalog: {cached}: {exc}", RuntimeWarning)
    data = request_texture_resource(url, timeout=30).json()
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Invalid texture service catalog at {url}")
    _write_cache(cached, json.dumps(data).encode())
    return data


def _write_cache(path: Path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _api_files(asset_id: str) -> dict:
    if asset_id not in _FILES_CACHE:
        # Image downloads are cached by URL; cache the URL catalogue too so
        # rebuilding cached materials does not require an API connection.
        key = hashlib.sha256(asset_id.encode()).hexdigest()
        cached = CACHE / "metadata" / f"{key}.json"
        _FILES_CACHE[asset_id] = load_texture_metadata(API.format(id=asset_id), cached)
    return _FILES_CACHE[asset_id]


def _pick_url(asset_id: str, map_name: str, res: str):
    """Returns (url, md5, ext). map_name is e.g. Diffuse/Rough/nor_gl; res is e.g. 1k/2k."""
    files = _api_files(asset_id)
    if map_name not in files:
        raise KeyError(f"{asset_id} has no map '{map_name}' (available: {list(files)})")
    by_res = files[map_name].get(res) or next(iter(files[map_name].values()))
    fmt = "jpg" if "jpg" in by_res else next(iter(by_res))  # prefer jpg
    info = by_res[fmt]
    return info["url"], info.get("md5"), fmt


def _download(url: str, md5: str | None) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(url.encode()).hexdigest()[:16]
    dst = CACHE / f"{key}_{Path(url).name}"
    if dst.exists():
        if not md5 or hashlib.md5(dst.read_bytes()).hexdigest() == md5:
            return dst
        warnings.warn(f"Texture checksum mismatch, downloading {dst}", RuntimeWarning)
    r = request_texture_resource(url, timeout=120)
    if md5 and hashlib.md5(r.content).hexdigest() != md5:
        raise IOError(f"md5 mismatch: {url}")
    _write_cache(dst, r.content)
    return dst


def materialize(recipe: dict, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for fname, spec in recipe.items():
        out = out_dir / fname
        if spec["from"] == "polyhaven":
            url, md5, _ = _pick_url(spec["id"], spec["map"], spec.get("res", "1k"))
            src = _download(url, md5)
            out.write_bytes(src.read_bytes())
        elif spec["from"] == "recolor":
            import cv2

            url, md5, _ = _pick_url(spec["base"], spec.get("map", "Diffuse"), spec.get("res", "1k"))
            base = _download(url, md5)
            img = cv2.imread(str(base), cv2.IMREAD_COLOR)
            rec = recolor_to_rgb(img, spec["rgb"], spec.get("pattern_strength", 1.0))
            cv2.imwrite(str(out), rec)
        elif spec["from"] == "bundled":
            continue  # a fallback texture that cannot be rebuilt: the caller copies the real
            # file across from the definition's textures/
        else:
            raise ValueError(f"unknown from: {spec['from']} ({fname})")
        made.append(fname)
    return made


def _all_texture_assets() -> dict:
    global _ASSETS_CACHE
    if _ASSETS_CACHE is None:
        _ASSETS_CACHE = load_texture_metadata(
            "https://api.polyhaven.com/assets?type=textures", CACHE / "metadata/texture_assets.json"
        )
    return _ASSETS_CACHE


def search_assets(query: str, k: int = 5) -> list[tuple[str, int]]:
    """Rank texture assets by WHOLE-WORD overlap with name/tags/categories.

    Substring matching burned us: 'blue carpet' matched 'bark_bluegum' (tree bark) via the
    'blue' substring. Only whole tokens count now, and category/tag hits (curated) outweigh
    name hits. MATERIAL-type words (carpet/tile/wood/...) count double — colour words alone
    must never select an asset."""
    material_words = {
        "carpet",
        "tile",
        "tiles",
        "wood",
        "plank",
        "planks",
        "brick",
        "plaster",
        "concrete",
        "fabric",
        "metal",
        "stone",
        "marble",
        "vinyl",
        "linoleum",
        "asphalt",
        "leather",
        "ceramic",
        "granite",
        "parquet",
        "laminate",
        "rug",
        "wicker",
        "denim",
        "terrazzo",
    }
    terms = [t for t in re.split(r"[^a-z0-9]+", query.lower()) if len(t) > 2]
    scored = []
    for aid, meta in _all_texture_assets().items():
        name_tokens = set(re.split(r"[^a-z0-9]+", (aid + " " + meta.get("name", "")).lower()))
        cat_tokens = set()
        for c in list(meta.get("tags", [])) + list(meta.get("categories", [])):
            cat_tokens |= set(re.split(r"[^a-z0-9]+", str(c).lower()))
        score = 0
        for t in terms:
            w = 2 if t in material_words else 1
            if t in cat_tokens:
                score += 3 * w
            elif t in name_tokens:
                score += 2 * w
        # an asset that matches NO material word when the query names one is almost surely wrong
        wanted = [t for t in terms if t in material_words]
        if wanted and not any(t in cat_tokens or t in name_tokens for t in wanted):
            score = 0
        # PLACEMENT sanity: 'wall tiles' must not return roof tiles. If the query names a
        # placement and the asset names only DIFFERENT placements, it is almost surely wrong.
        placements = {"wall", "floor", "ceiling", "roof", "ground", "road", "facade"}
        q_place = {t for t in terms if t in placements}
        a_place = (cat_tokens | name_tokens) & placements
        if q_place:
            if q_place & a_place:
                score += 4  # right placement — boost above generic material matches
            elif a_place:
                score //= 4  # explicitly a different placement (roof vs wall)
        if score:
            scored.append((aid, score))
    scored.sort(key=lambda x: -x[1])
    return scored[:k]


class SurfaceObservationError(ValueError):
    """The photographs provide insufficient surface coverage. Retain the current material."""


def project_world_points(points, view):
    points = np.asarray(points, dtype=np.float64)
    pose = np.asarray(view["camera_to_world_cv_source_z_up"], dtype=np.float64)
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    projected = camera @ np.asarray(view["K"], dtype=np.float64).T
    pixels = projected[:, :2] / np.maximum(camera[:, 2:3], 1e-12)
    return pixels, camera[:, 2]


def project_visible_bounds(bounds, view):
    low, high = np.asarray(bounds)
    corners = np.array(
        [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    )
    pose = np.asarray(view["camera_to_world_cv_source_z_up"])
    camera = (corners - pose[:3, 3]) @ pose[:3, :3]
    near = 0.01
    clipped = [point for point in camera if point[2] >= near]
    for index in range(8):
        for bit in (1, 2, 4):
            other = index ^ bit
            if other <= index:
                continue
            a, b = camera[index], camera[other]
            if (a[2] < near) != (b[2] < near):
                clipped.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
    if not clipped:
        return None
    points = np.asarray(clipped) @ np.asarray(view["K"]).T
    pixels = points[:, :2] / points[:, 2:3]
    w, h = view["image_size"]
    lo, hi = np.maximum(pixels.min(0), [0, 0]), np.minimum(pixels.max(0), [w, h])
    if np.any(hi - lo < 2):
        return None
    return [float(lo[0] / w), float(lo[1] / h), float(hi[0] / w), float(hi[1] / h)]


def sample_surface(surface, view, width, height, tolerance_m=0.1, *, return_redaction=False):
    import cv2

    image = cv2.imread(str(view["image"]), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(view["depth"]), cv2.IMREAD_UNCHANGED)
    w, h = view["image_size"]
    if (
        image is None
        or image.shape != (h, w, 3)
        or depth is None
        or depth.dtype != np.uint16
        or depth.shape != (h, w)
        or not depth.any()
    ):
        raise ValueError("Photo projection requires matched RGB and nonempty uint16 depth")
    center = np.asarray(surface["center"], dtype=float)
    u_axis, v_axis = np.asarray(surface["u_axis"]), np.asarray(surface["v_axis"])
    if not np.allclose(
        [np.linalg.norm(u_axis), np.linalg.norm(v_axis), u_axis @ v_axis], [1, 1, 0], atol=1e-5
    ):
        raise ValueError("Texture plane axes must be orthogonal unit vectors")
    anonymization = None
    if view.get("mask"):
        anonymization = cv2.imread(str(view["mask"]), cv2.IMREAD_GRAYSCALE)
        if (
            anonymization is None
            or anonymization.dtype != np.uint8
            or anonymization.shape != (h, w)
        ):
            raise ValueError(
                "The official privacy mask is missing or has invalid dimensions or type"
            )
    size_u, size_v = surface["size_m"]
    u = ((np.arange(width) + 0.5) / width - 0.5) * size_u
    v = (0.5 - (np.arange(height) + 0.5) / height) * size_v
    uu, vv = np.meshgrid(u, v)
    world = center + uu[..., None] * u_axis + vv[..., None] * v_axis
    pixels, z = project_world_points(world.reshape(-1, 3), view)
    mx = pixels[:, 0].reshape(height, width).astype(np.float32)
    my = pixels[:, 1].reshape(height, width).astype(np.float32)
    z = z.reshape(height, width)
    observed = cv2.remap(depth, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    valid = (
        (z > 0)
        & (mx >= 0)
        & (mx <= w - 1)
        & (my >= 0)
        & (my <= h - 1)
        & (observed > 0)
        & (np.abs(observed.astype(float) / 1000 - z) <= tolerance_m)
    )
    redacted = np.zeros_like(valid)
    if anonymization is not None:
        # Require the entire interpolation neighborhood to be valid so private pixels cannot bleed
        # into the projection.
        allowed = cv2.remap(
            anonymization.astype(np.float32) / 255,
            mx,
            my,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        redacted = valid & (allowed < 1 - 1e-6)
        valid &= ~redacted
    sampled = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return (sampled, valid, redacted) if return_redaction else (sampled, valid)


def estimate_surface_pixel_density(surface, view, valid):
    rows, columns = np.nonzero(valid)
    coordinates = np.column_stack((rows, columns))
    row, column = coordinates[
        np.argmin(np.sum((coordinates - np.median(coordinates, axis=0)) ** 2, axis=1))
    ]
    height, width = valid.shape
    u_axis, v_axis = np.asarray(surface["u_axis"]), np.asarray(surface["v_axis"])
    anchor = (
        np.asarray(surface["center"])
        + ((column + 0.5) / width - 0.5) * surface["size_m"][0] * u_axis
        + (0.5 - (row + 0.5) / height) * surface["size_m"][1] * v_axis
    )
    step = 1e-4
    pixels, z = project_world_points([anchor, anchor + step * u_axis, anchor + step * v_axis], view)
    if np.any(z <= 0.01):
        return 0.0
    jacobian = np.column_stack(((pixels[1] - pixels[0]) / step, (pixels[2] - pixels[0]) / step))
    return float(np.linalg.svd(jacobian, compute_uv=False)[-1])


def extract_surface_texture(surface, views, out_dir, *, max_size=4096, min_coverage=0.6):
    import cv2

    out_dir = Path(out_dir)
    normal = np.cross(surface["u_axis"], surface["v_axis"])
    ranked = []
    for view in views:
        to_camera = np.asarray(view["camera_to_world_cv_source_z_up"])[:3, 3] - surface["center"]
        facing = float(normal @ to_camera / max(np.linalg.norm(to_camera), 1e-12))
        if facing <= 0.15:
            continue
        sampled, valid = sample_surface(surface, view, 64, 64)
        if not valid.any():
            continue
        density = estimate_surface_pixel_density(surface, view, valid)
        density = min(density, max_size / max(surface["size_m"]))
        # Rank sharpness with coverage and obliquity so distant front views do not obscure fine
        # text.
        ranked.append((float(valid.mean()) * facing * density, view, density))
    ranked.sort(key=lambda item: (-item[0], item[1]["frame_id"]))
    if not ranked or ranked[0][0] <= 0:
        raise SurfaceObservationError("No source view observes this surface at a consistent depth")
    density = ranked[0][2]
    width, height = [max(8, int(round(size * density))) for size in surface["size_m"]]
    output = np.zeros((height, width, 4), dtype=np.uint8)
    known = np.zeros((height, width), dtype=bool)
    redacted = np.zeros_like(known)
    sources = []
    for _, view, view_density in ranked[:4]:
        sampled, valid, masked = sample_surface(surface, view, width, height, return_redaction=True)
        redacted |= masked
        added = valid & ~known
        output[added, :3], output[added, 3] = sampled[added], 255
        known |= valid
        sources.append(
            {
                "frame_id": view["frame_id"],
                "image": view["image"],
                "depth": view["depth"],
                "image_sha256": digest(Path(view["image"])),
                "depth_sha256": digest(Path(view["depth"])),
                "mask": view.get("mask"),
                "mask_sha256": digest(Path(view["mask"])) if view.get("mask") else None,
                "filled_pixels": int(added.sum()),
                "projected_pixels_per_m": float(view_density),
            }
        )
        if known.all():
            break
    if known.mean() < min_coverage:
        raise SurfaceObservationError(
            f"Insufficient photo coverage: {known.mean():.1%}. Retained the original material."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "color.png"
    if not cv2.imwrite(str(path), output):
        raise OSError(f"Could not write texture: {path}")
    record = {
        "surface": surface,
        "sources": sources,
        "coverage": float(known.mean()),
        "image_size": [width, height],
        "color": str(path),
        "sha256": digest(path),
        "alpha_zero": "keep_existing_material",
        "lighting_removed": False,
        "limitations": "Observed texture may retain shadows or highlights. Unobserved areas are left open.",
    }
    if any(view.get("mask") for _, view, _ in ranked):
        reset = out_dir / "redaction.png"
        if not cv2.imwrite(str(reset), ((redacted & ~known) * 255).astype(np.uint8)):
            raise OSError(f"Could not write projected privacy mask: {reset}")
        record.update(
            redaction=str(reset),
            redaction_sha256=digest(reset),
            redaction_policy="only official masked unknown pixels reset to original base; ordinary occlusion preserves existing photo",
        )
    write(out_dir / "source.json", record)
    return record


def _words(value):
    value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value or "")
    return re.sub(r"[\W_\d]+", " ", value).strip().casefold()


def visible_panel_front(planes, views):
    if len(planes) < 2 or len({s["mesh"] for s in planes}) != 1:
        return None
    a, b = sorted(planes, key=lambda s: np.prod(s["plane"]["size_m"]), reverse=True)[:2]
    pa, pb = a["plane"], b["plane"]
    if not np.allclose(sorted(pa["size_m"]), sorted(pb["size_m"]), rtol=0.05):
        return None
    normal = np.cross(pa["u_axis"], pa["v_axis"])
    if normal @ np.cross(pb["u_axis"], pb["v_axis"]) > -0.99:
        return None
    separation = normal @ (np.asarray(pa["center"]) - pb["center"])
    if not 0 < separation < 0.1 * min(pa["size_m"]):
        return None
    cameras = [
        np.asarray(v["camera_to_world_cv_source_z_up"])[:3, 3]
        for v in views
        if project_visible_bounds(a["bounds"], v)
    ]
    if cameras and all(normal @ (c - pa["center"]) > 0 for c in cameras):
        return a
    if cameras and all(normal @ (c - pb["center"]) < 0 for c in cameras):
        return b
    return None


def restrict_texture_edits(surfaces, categories, views=()):
    backing_planes = {}
    explicit_fronts = set()
    for s in surfaces:
        owner = s.get("owner") or ""
        mesh = s["mesh"]
        part = mesh.removeprefix(owner) if owner else mesh
        part = _words(part)
        label = _words(owner + " " + categories.get(owner, ""))
        carrier = re.search(
            r"\b(poster|billboard|advertisement|notice|sign|signboard|white ?board|black ?board|chalk ?board|bulletin ?board|notice ?board|cork ?board|calendar|pennant|mural|artwork|art print)\b|海报|广告|公告|告示|标牌|锦旗|白板|黑板|壁画",
            label,
        )
        printed = re.search(
            r"\b(printed|lettering|inscription|text|writing|label|decal|typography)\b|印刷|文字|标签|题字",
            part,
        )
        accessory = re.search(
            r"\b(frame|back|backing|rear|edge|tray|base|border|mount|screw|rail|lip|cord|finial|sleeve|tassel|stand|support|bracket|pole)\b|边框|背板|支架|挂绳",
            part,
        )
        if carrier and s.get("plane") is not None:
            if not accessory:
                explicit_fronts.add(owner)
            elif (
                views
                and part in ("back", "backing", "back panel", "backing panel")
                and s.get("texture_editable")
            ):
                backing_planes.setdefault(owner, []).append(s)
        allowed = bool(
            s.get("texture_editable")
            and s.get("plane") is not None
            and not accessory
            and (carrier or printed)
        )
        s["texture_policy"] = "photo_content" if allowed else "preserve_maps"
        s["texture_preference"] = "photo_first" if allowed else None
        if allowed:
            s["content_sensitive"] = True
        if s.get("members"):
            restrict_texture_edits(s["members"], categories, views)
    for owner, planes in backing_planes.items():
        if owner not in explicit_fronts:
            front = visible_panel_front(planes, views)
            if front is not None:
                front.update(
                    texture_policy="photo_content",
                    texture_preference="photo_first",
                    content_sensitive=True,
                )

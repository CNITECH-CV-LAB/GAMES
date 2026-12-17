"""Export registered full PI3 clouds as metric camera-Z depth PNGs on CPU.

Manifest entries require scene, point_cloud, registration and frames paths.
Raw clouds are transformed by inv(camera_to_world) @ source_to_original_world.
No input file or existing pipeline output is modified.
"""

import argparse
import ctypes
import hashlib
import html
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from plyfile import PlyData

REPO = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rasterizer(cache):
    source = REPO / "utils/depth_projection.cpp"
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / ("depth_projection_" + sha256(source)[:16] + ".so")
    if not binary.exists():
        temp = binary.with_suffix(".tmp.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(source),
                "-o",
                str(temp),
            ],
            check=True,
        )
        temp.replace(binary)
    function = ctypes.CDLL(str(binary)).project_depth
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    function.argtypes = [
        f32,
        ctypes.c_size_t,
        f64,
        f64,
        ctypes.c_int,
        ctypes.c_int,
        f32,
    ]
    function.restype = None
    return function


def render_depth(points, raw_to_camera, K, size, rasterizer):
    width, height = map(int, size)
    depth = np.empty((height, width), dtype=np.float32)
    rasterizer(
        points,
        len(points),
        np.ascontiguousarray(raw_to_camera, dtype=np.float64),
        np.ascontiguousarray(K, dtype=np.float64),
        width,
        height,
        depth,
    )
    depth[~np.isfinite(depth)] = 0
    return depth


def encode_mm(depth):
    rounded = np.floor(depth.astype(np.float64) * 1000 + 0.5)
    if np.any(rounded > 65535):
        raise ValueError(
            "Visible depth exceeds uint16 millimeter range; use a float depth format"
        )
    valid = depth > 0
    # Reserve zero for missing pixels even when an observed point is <0.5 mm away.
    rounded[valid] = np.maximum(rounded[valid], 1)
    return rounded.astype(np.uint16)


def check_frame(frame):
    if frame.get("model") != "PINHOLE" or np.any(np.asarray(frame.get("D", [])) != 0):
        raise ValueError(
            "Depth export requires the pipeline PINHOLE/rectified RGB camera"
        )
    pose = np.asarray(frame["camera_to_world_cv_source_z_up"], dtype=np.float64)
    K = np.asarray(frame["K"], dtype=np.float64)
    assert pose.shape == (4, 4) and K.shape == (3, 3)
    assert np.isfinite(pose).all() and np.isfinite(K).all()
    np.testing.assert_allclose(pose[3], [0, 0, 0, 1], atol=1e-7)
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=2e-4)
    assert np.linalg.det(pose[:3, :3]) > 0
    assert min(frame["image_size"]) > 0
    return pose, K


def preview(folder, frames, rgbd):
    panels = []
    for index in sorted({0, len(frames) // 2, len(frames) - 1}):
        frame = frames[index]
        depth = cv2.imread(str(folder / frame["depth"]), cv2.IMREAD_UNCHANGED)
        color = cv2.applyColorMap(
            np.uint8(np.clip(depth / 10000, 0, 1) * 255), cv2.COLORMAP_TURBO
        )
        color[depth == 0] = 0
        reference = frame["rgb_reference"]
        rgb = cv2.imread(reference)
        if rgb is None:
            raise ValueError(f"RGB preview not found: {reference}")
        size = (640, max(1, round(640 * depth.shape[0] / depth.shape[1])))
        pair = np.hstack(
            [
                cv2.resize(rgb, size),
                cv2.resize(color, size, interpolation=cv2.INTER_NEAREST),
            ]
        )
        cv2.putText(
            pair,
            f"{frame['original_name']} | camera Z: 0-10m, black=missing",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        panels.append(pair)
    assert cv2.imwrite(str(folder / "preview.jpg"), np.vstack(panels))


def export_scene(
    entry, root, rasterizer, workers, *, output_folder=None, observations=None,
    previous_run=None, verbose=True, on_frame=None,
):
    scene = entry["scene"]
    if Path(scene).name != scene or scene in {".", ".."}:
        raise ValueError("Unsafe scene name")
    folder = root / scene if output_folder is None else output_folder
    folder.mkdir(exist_ok=True)
    (folder / "depth").mkdir(exist_ok=True)
    source, registration_file, frames_file = [
        Path(entry[k]) for k in ["point_cloud", "registration", "frames"]
    ]
    frames = json.loads(frames_file.read_text()) if observations is None else observations[0]
    assert len(frames) == entry["expected_frames"]
    registration = json.loads(registration_file.read_text()) if observations is None else observations[1]
    transform = np.asarray(registration["source_to_original_world"], dtype=np.float64)
    assert transform.shape == (4, 4) and np.isfinite(transform).all()
    np.testing.assert_allclose(transform[3], [0, 0, 0, 1], atol=1e-7)
    scale = float(np.cbrt(np.linalg.det(transform[:3, :3])))
    assert scale > 0
    np.testing.assert_allclose(
        (transform[:3, :3] / scale).T @ (transform[:3, :3] / scale),
        np.eye(3),
        atol=2e-4,
    )
    references, output_names = [], []
    for frame in frames:
        check_frame(frame)
        name = Path(frame["original_name"]).stem + ".png"
        assert Path(name).name == name
        output_names.append(name)
        # Match the original pipeline loader: capture_image is the actual
        # prepared RGB filename; old 67 manifests also carry a stale image key.
        rgb = frames_file.parent / (
            "image/" + frame["capture_image"]
            if frame.get("capture_image")
            else frame.get("image") or ("image/" + frame["original_name"])
        )
        if not rgb.is_file():
            raise FileNotFoundError(rgb)
        assert list(cv2.imread(str(rgb)).shape[1::-1]) == frame["image_size"]
        references.append(str(rgb))
    assert len(set(output_names)) == len(frames), "Duplicate output filenames"
    fingerprint = {
        str(p): {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in [source, registration_file, frames_file]
    }
    configuration = {
        "source_files": fingerprint,
        "source_to_world": transform.tolist(),
        "algorithm": "full-cloud nearest-pixel z-buffer v1",
        "depth_unit": "millimeter",
        "depth_definition": "OpenCV camera Z, not Euclidean ray distance",
        "format": "uint16 PNG",
        "invalid_value": 0,
        "hole_filling": False,
        "point_sampling": False,
        "pixel_rounding": "floor(u+0.5)",
        "near_z_m": 0.0001,
        "far_policy": "fail if visible depth cannot fit uint16 mm",
    }
    previous = previous_run or {}
    manifest_file = folder / ("manifest.json" if observations is None else ".depth-progress.json")
    if manifest_file.exists():
        previous = json.loads(manifest_file.read_text())
    if previous:
        if previous["configuration"] != configuration:
            raise ValueError(
                f"{scene}: existing outputs belong to a different input/configuration"
            )
        if (
            previous.get("status") == "complete"
            and len(previous["frames"]) == len(frames)
            and len(list((folder / "depth").glob("*.png"))) == len(frames)
            and all(
                (folder / row["depth"]).is_file()
                and sha256(folder / row["depth"]) == row["sha256"]
                for row in previous["frames"]
            )
        ):
            if on_frame is not None:
                on_frame(len(frames))
            if verbose:
                print(f"{scene}: REUSED {len(frames)} verified existing PNGs", flush=True)
            return {
                k: previous[k]
                for k in [
                    "scene",
                    "status",
                    "input_point_count",
                    "mean_coverage",
                    "min_coverage",
                    "finished_at",
                ]
            } | {"frames": len(frames), "directory": str(folder)}
    completed = {r["frame_index"]: r for r in previous.get("frames", [])}
    manifest = {
        "scene": scene,
        "status": "running",
        "started_at": previous.get("started_at", now()),
        "configuration": configuration,
        "input": entry,
        "source_cloud_sha256": previous.get("source_cloud_sha256") or sha256(source),
        "frames": [],
    }
    save_json(manifest_file, manifest)
    if verbose:
        print(f"{scene}: reading full original PI3 cloud", flush=True)
    cloud = PlyData.read(str(source))["vertex"].data
    points = np.ascontiguousarray(
        np.column_stack([cloud[a] for a in "xyz"]), dtype=np.float32
    )
    del cloud
    manifest["input_point_count"] = len(points)
    expected = registration.get("original_points")
    if expected is not None and expected != len(points):
        raise ValueError(f"Point count mismatch: {len(points)} != {expected}")
    start = time.monotonic()

    def worker(index):
        frame = frames[index]
        name, rgb = output_names[index], references[index]
        target = folder / "depth" / name
        old = completed.get(frame["frame_index"])
        if old and target.is_file() and sha256(target) == old["sha256"]:
            image = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
            if (
                image is not None
                and image.dtype == np.uint16
                and list(image.shape[1::-1]) == frame["image_size"]
            ):
                return old
        pose, K = check_frame(frame)
        depth = render_depth(
            points, np.linalg.inv(pose) @ transform, K, frame["image_size"], rasterizer
        )
        valid = depth > 0
        if not valid.any():
            raise ValueError(f"{scene}/{name}: no visible PI3 points")
        encoded = encode_mm(depth)
        temp = target.with_name(target.stem + ".partial.png")
        if not cv2.imwrite(str(temp), encoded, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise OSError(f"Cannot write {temp}")
        decoded = cv2.imread(str(temp), cv2.IMREAD_UNCHANGED)
        assert decoded is not None and decoded.dtype == np.uint16
        assert np.array_equal(decoded, encoded), "PNG readback mismatch"
        temp.replace(target)
        error = float(
            np.max(np.abs(encoded[valid].astype(float) / 1000 - depth[valid]))
        )
        assert error <= 0.001001
        return {
            **frame,
            "depth": "depth/" + name,
            "rgb_reference": rgb,
            "valid_pixels": int(valid.sum()),
            "coverage": float(valid.mean()),
            "min_depth_m": float(depth[valid].min()),
            "max_depth_m": float(depth[valid].max()),
            "max_quantization_error_m": error,
            "sha256": sha256(target),
            "png_readback_passed": True,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(worker, range(len(frames))), 1):
            manifest["frames"].append(result)
            if on_frame is not None:
                on_frame(index)
            if index % 10 == 0 or index == len(frames):
                save_json(manifest_file, manifest)
                if verbose:
                    print(
                        f"{scene}: depth {index}/{len(frames)}, elapsed={time.monotonic() - start:.1f}s",
                        flush=True,
                    )
    assert fingerprint == {
        str(p): {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in [source, registration_file, frames_file]
    }, "Input changed during export"
    assert len(list((folder / "depth").glob("*.png"))) == len(frames)
    if observations is None:
        save_json(folder / "frames.json", manifest["frames"])
    preview(folder, manifest["frames"], frames_file.parent)
    manifest.update(
        status="complete",
        finished_at=now(),
        mean_coverage=float(np.mean([r["coverage"] for r in manifest["frames"]])),
        min_coverage=float(min(r["coverage"] for r in manifest["frames"])),
        png_readback_all_passed=True,
    )
    save_json(manifest_file, manifest)
    if verbose:
        print(
            f"{scene}: COMPLETE {len(frames)} depth PNGs, coverage={manifest['mean_coverage']:.3f}",
            flush=True,
        )
    return {
        k: manifest[k]
        for k in [
            "scene",
            "status",
            "input_point_count",
            "mean_coverage",
            "min_coverage",
            "finished_at",
        ]
    } | {"frames": len(frames), "directory": str(folder)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    assert 1 <= args.workers <= 8
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    entries = json.loads(args.manifest.read_text())["scenes"]
    assert len({r["scene"] for r in entries}) == len(entries)
    assert all(
        root != Path(e[k]).resolve() and root not in Path(e[k]).resolve().parents
        for e in entries
        for k in ["point_cloud", "registration", "frames"]
    )
    cv2.setNumThreads(1)
    rasterizer = load_rasterizer(root / "_runtime")
    status = {"started_at": now(), "status": "running", "scenes": []}
    save_json(root / "status.json", status)
    for entry in entries:
        status["current_scene"] = entry["scene"]
        save_json(root / "status.json", status)
        try:
            result = export_scene(entry, root, rasterizer, args.workers)
        except Exception as error:
            result = {
                "scene": entry["scene"],
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
            print(json.dumps(result), flush=True)
        status["scenes"].append(result)
        save_json(root / "status.json", status)
    status.update(
        status="complete"
        if all(r["status"] == "complete" for r in status["scenes"])
        else "failed",
        finished_at=now(),
        current_scene=None,
    )
    save_json(root / "status.json", status)
    page = (
        '<!doctype html><meta charset="utf-8"><title>Projected depth</title>'
        '<style>body{font:16px/1.7 system-ui;margin:24px}td,th{padding:8px;border:1px solid #ccc}'
        'table{border-collapse:collapse}</style><h1>Projected depth</h1>'
        '<p>16-bit PNG, millimeters. Zero is invalid. Each pixel stores the nearest observed '
        'OpenCV camera Z. Camera and image records are paired in frames.json.</p>'
        '<table><tr><th>Scene</th><th>Status</th><th>Frames</th><th>Mean coverage</th><th>Files</th></tr>'
    )
    for r in status["scenes"]:
        scene = html.escape(r["scene"], quote=True)
        page += f'<tr><td>{scene}</td><td>{r["status"]}</td><td>{r.get("frames", "—")}</td><td>{r.get("mean_coverage", 0):.1%}</td><td><a href="{scene}/depth/">Depth maps</a> · <a href="{scene}/preview.jpg">RGB/depth preview</a> · <a href="{scene}/manifest.json">Provenance</a></td></tr>'
    (root / "index.html").write_text(page + "</table>")
    if status["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

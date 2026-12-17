"""Read calibrated ScanNet++ training observations and project registered Pi3X points into depth maps."""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import cv2
import numpy as np
from games_boxer.scripts import export_pi3_depth_maps as boxer
from PIL import Image

from utils.measure_runtime import work_progress
from utils.store_artifacts import file_sha256
from utils.store_artifacts import lock_directory as _lock_run

_GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


_SWAP_XY_NEGATE_Z = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])


_DISTORTION = ("k1", "k2", "k3", "k4", "p1", "p2")


def sample_training_names(names: Sequence[str], viewnum: int) -> list[str]:
    """Select up to viewnum DSLR frames in acquisition order from the official train list."""
    if viewnum < 1:
        raise ValueError("viewnum must be positive")
    ordered = sorted(names)
    count = len(ordered)
    if count <= viewnum:
        return ordered
    # Integer interval starts are distinct even for nonintegral N / viewnum.
    return [ordered[i * count // viewnum] for i in range(viewnum)]


def _check_pinhole(record: dict, label: str) -> None:
    if record.get("camera_model", "PINHOLE") != "PINHOLE" or any(
        not abs(float(record.get(k, 0))) <= 1e-9 for k in _DISTORTION
    ):
        raise ValueError(f"{label}: expected undistorted PINHOLE calibration")


def _rgb_intrinsics(record: dict, metadata: dict, size: tuple[int, int]) -> np.ndarray:
    """Scale the frame-specific pinhole K to the decoded RGB size, preserving pixel centers."""
    try:
        fx, fy, cx, cy, w, h = [
            float(record.get(k, metadata.get(k))) for k in ("fl_x", "fl_y", "cx", "cy", "w", "h")
        ]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{record['file_path']}: invalid calibration") from error
    if not np.isfinite([fx, fy, cx, cy, w, h]).all() or min(fx, fy, w, h) <= 0:
        raise ValueError(f"{record['file_path']}: invalid calibration")
    sx, sy = size[0] / w, size[1] / h
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ np.array(
        [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    )


@dataclass(frozen=True, eq=False)
class CalibratedView:
    """An undistorted RGB view with intrinsics at image_size (width, height).

    camera_to_scene maps OpenCV camera coordinates into the metric dataset world.
    """

    frame_id: int
    name: str
    split: str
    rgb_path: Path
    image_size: tuple[int, int]
    intrinsics: np.ndarray
    camera_to_scene: np.ndarray
    rgb_sha256: str

    def boxer_record(self) -> dict:
        """Serialize global frame identity, native pixel intrinsics and OpenCV pose for Boxer."""
        return {
            "frame_index": self.frame_id,
            "original_name": self.name,
            "image": str(self.rgb_path),
            "image_size": list(self.image_size),
            "model": "PINHOLE",
            "D": [],
            "split": self.split,
            "K": self.intrinsics.tolist(),
            "camera_to_world_cv_source_z_up": self.camera_to_scene.tolist(),
        }


@dataclass(frozen=True, eq=False)
class ScanNetPPScene:
    """A read-only scene index. Frame IDs follow sorted filenames, independent of selection.

    cloud_to_scene maps the original PLY to the metric dataset world. frame_ids retains
    the official training sequence order. RGB headers and hashes are read on first view access.
    """

    root: Path
    point_cloud: Path
    point_count: int
    cloud_coordinates: str
    cloud_to_scene: np.ndarray
    dslr_to_scene: np.ndarray
    frame_ids: Mapping[str, int]
    source_sha256: Mapping[Path, str]
    geometry_input_views: Mapping[str, int]
    _rgb_dir: Path = field(repr=False)
    _metadata: dict = field(repr=False)
    _frames: dict[int, tuple[str, dict, np.ndarray]] = field(repr=False)
    _views: dict[int, CalibratedView] = field(default_factory=dict, init=False, repr=False)

    @property
    def scene_id(self) -> str:
        return self.root.name

    @classmethod
    def load(cls, root: Path) -> "ScanNetPPScene":
        """Read and validate the Pi3X manifest, PLY hash and named DSLR/conditioning poses.

        Resolve the DSLR world basis against the OpenCV conditioning poses. The resulting
        similarity maps raw PLY vertices into metric dataset space; an already registered
        PLY uses identity. Ambiguous bases, pose mismatches and stale inputs raise errors.
        RGB pixels and the point array are not materialized by this operation.
        """
        root = Path(root).resolve()
        source = root / "pi3/manifest.json"
        calibration = root / "dslr/nerfstudio/transforms_undistorted.json"
        split_file = root / "dslr/train_test_lists.json"
        hashes = {p: file_sha256(p) for p in (source, calibration, split_file)}
        split = json.loads(split_file.read_text())
        training, testing = split["train"], split["test"]
        if not training or any(not isinstance(seq, list) for seq in (training, testing)):
            raise ValueError(
                f"{split_file}: expected train and test lists and a nonempty train split"
            )
        all_names = training + testing
        if any(not isinstance(n, str) or Path(n).name != n or not n for n in all_names) or len(
            set(all_names)
        ) != len(all_names):
            raise ValueError(f"{split_file}: duplicate or invalid DSLR filename")
        manifest = json.loads(source.read_text())
        cloud_info, camera_info = manifest["point_cloud"], manifest["cameras"]
        if manifest["scene"] != root.name or camera_info["convention"] != "OpenCV camera-to-world":
            raise ValueError(f"{source}: scene or camera convention mismatch")
        cloud = (source.parent / cloud_info["path"]).resolve()
        archive = (source.parent / camera_info["path"]).resolve()
        for path, info in [(cloud, cloud_info), (archive, camera_info)]:
            hashes[path] = info["sha256"]
            if file_sha256(path) != hashes[path]:
                raise ValueError(f"{path}: SHA-256 differs from {source}")

        metadata = json.loads(calibration.read_text())
        if metadata.get("camera_model") != "PINHOLE":
            raise ValueError(f"{calibration}: expected PINHOLE camera model")
        _check_pinhole(metadata, str(calibration))
        records = {}
        for key, split in (("frames", "train"), ("test_frames", "test")):
            for record in metadata.get(key, []):
                name = Path(record["file_path"]).name
                if name in records:
                    raise ValueError(f"{calibration}: duplicate view {name}")
                records[name] = record, split

        for label, sequence in (("train", training), ("test", testing)):
            if {n for n, (_, group) in records.items() if group == label} != set(sequence):
                raise ValueError(f"{calibration}: {label} frames disagree with {split_file}")

        space = cloud_info["coordinate_frame"]
        with np.load(archive, allow_pickle=False) as data:
            image_names = data["image_names"]
            if image_names.ndim != 1 or image_names.dtype.kind not in {"U", "S"}:
                raise ValueError(f"{archive}: expected a one-dimensional array of image names")
            names = image_names.astype(str).tolist()
            conditioning = data["input_c2w"]
            if space == "Pi3X model world":
                transform = np.array(data["prediction_to_dataset"], dtype=float)
            elif space == "dataset world":
                transform = np.eye(4)
            else:
                raise ValueError(f"{cloud}: unsupported coordinate frame {space!r}")
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{archive}: empty or duplicate camera names")
        if conditioning.shape != (len(names), 4, 4):
            raise ValueError(f"{archive}: invalid input pose array")
        if (
            transform.shape != (4, 4)
            or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7)
        ):
            raise ValueError(f"{cloud}: expected a finite homogeneous cloud-to-scene transform")
        scale = np.cbrt(np.linalg.det(transform[:3, :3]))
        rotation = transform[:3, :3] / scale if scale > 0 else None
        if rotation is None or not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4):
            raise ValueError(f"{cloud}: expected a positive cloud-to-scene similarity")
        # Common DSLR cameras identify the world basis even when the external
        # geometry producer included extra images or only part of the capture.
        common = [i for i, n in enumerate(names) if n in records]
        if not common:
            raise ValueError(f"{archive}: need a named DSLR camera to identify the world basis")
        conditioning = conditioning[common]
        cv_poses = (
            np.asarray([records[names[i]][0]["transform_matrix"] for i in common], dtype=float)
            @ _GL_TO_CV
        )
        if cv_poses.shape != conditioning.shape:
            raise ValueError(f"{calibration}: expected 4x4 DSLR poses")
        # Conditioning poses identify the basis without a scan mesh. Retain DSLR precision
        # (conditioning matrices may have already been rounded to float32).
        matches = [
            basis
            for basis in (np.eye(4), _SWAP_XY_NEGATE_Z)
            if np.allclose(basis @ cv_poses, conditioning, rtol=0, atol=2e-5)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{archive}: DSLR poses disagree with named dataset-world input cameras"
            )
        basis = matches[0].copy()
        # Registration may use a subset of the capture. The observation sequence is
        # independent: every official training frame uses its own DSLR calibration.
        ids = {name: i for i, name in enumerate(sorted(all_names))}
        frames = {}
        for name in training:
            record = records[name][0]
            pose = basis @ np.asarray(record["transform_matrix"], dtype=float) @ _GL_TO_CV
            pose.setflags(write=False)
            frames[ids[name]] = (name, record, pose)
        transform.setflags(write=False)
        basis.setflags(write=False)
        geometry_counts = {
            label: sum(names[i] in group for i in common)
            for label, group in (("train", set(training)), ("test", set(testing)))
        }
        if len(common) != len(names):
            geometry_counts["other"] = len(names) - len(common)
        return cls(
            root=root,
            point_cloud=cloud,
            point_count=cloud_info["vertices"],
            cloud_coordinates=space,
            cloud_to_scene=transform,
            dslr_to_scene=basis,
            frame_ids=MappingProxyType({n: ids[n] for n in training}),
            source_sha256=MappingProxyType(hashes),
            geometry_input_views=MappingProxyType(geometry_counts),
            _rgb_dir=(source.parent / manifest["input_images"]).resolve(),
            _metadata=metadata,
            _frames=frames,
        )

    def view(self, frame_id: int) -> CalibratedView:
        """Read the RGB header/hash on first access and cache its calibrated observation.

        Frame IDs index the sorted filenames across both splits. Reject unknown IDs,
        evaluation views, non-rigid camera poses and distortion.
        """
        if frame_id not in self._frames:
            raise KeyError(f"Unknown frame ID: {frame_id}")
        if frame_id not in self._views:
            name, record, pose = self._frames[frame_id]
            _check_pinhole(record, name)
            rotation = pose[:3, :3]
            if (
                not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-7)
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4)
                or np.linalg.det(rotation) <= 0
            ):
                raise ValueError(f"{name}: camera_to_scene must be a rigid OpenCV camera pose")
            rgb = self._rgb_dir / name
            digest = file_sha256(rgb)
            with Image.open(rgb) as image:
                size = image.size
            K = _rgb_intrinsics(record, self._metadata, size)
            K.setflags(write=False)
            self._views[frame_id] = CalibratedView(
                frame_id, name, "train", rgb, size, K, pose, digest
            )
        return self._views[frame_id]

    def select_views(
        self, names: Sequence[str] | None = None, *, viewnum: int | None = None
    ) -> tuple[CalibratedView, ...]:
        """Resolve views in request order, or in the official training order when omitted."""
        if viewnum is not None and names is not None:
            raise ValueError("Choose either explicit filenames or a training-view limit")
        requested = list(self.frame_ids if names is None else names)
        if viewnum is not None:
            requested = sample_training_names(requested, viewnum)
        if (
            not requested
            or len(set(requested)) != len(requested)
            or set(requested) - self.frame_ids.keys()
        ):
            raise ValueError(
                "Requested views must be unique filenames in the official training split"
            )
        return tuple(self.view(self.frame_ids[name]) for name in requested)


def _overlay(stage: Path, frame: dict, destination: Path) -> None:
    image = cv2.imread(frame["rgb_reference"])
    depth = cv2.imread(str(stage / frame["depth"]), cv2.IMREAD_UNCHANGED)
    if image is None or depth is None or image.shape[:2] != depth.shape:
        raise ValueError(f"{frame['original_name']}: cannot match RGB and depth for preview")
    color = cv2.applyColorMap(np.uint8(np.clip(depth / 10000, 0, 1) * 255), cv2.COLORMAP_TURBO)
    valid = depth > 0
    image[valid] = cv2.addWeighted(image, 0.5, color, 0.5, 0)[valid]
    temporary = destination.with_suffix(".partial.jpg")
    if not cv2.imwrite(str(temporary), image):
        raise OSError(f"Cannot write {temporary}")
    temporary.replace(destination)


def _project_depth(
    scene: ScanNetPPScene,
    selected: tuple[CalibratedView, ...],
    run: Path,
    workers: int,
    overlays: bool,
    previous: dict | None,
) -> dict:
    """Render into the public depth directory, using one private checkpoint during a run.

    Content fingerprints and per-PNG hashes guard explicit resume. Completed frame
    records are stored once in the run manifest. The checkpoint survives an interruption.
    """
    frames = [v.boxer_record() for v in selected]
    registration = {
        "source_to_original_world": scene.cloud_to_scene.tolist(),
        "original_points": scene.point_count,
    }
    # The upstream exporter also checks mtimes while rendering. Supply real source paths;
    # the verified, in-memory camera records already include pixel-center scaling.
    entry = dict(
        scene=scene.scene_id,
        point_cloud=str(scene.point_cloud),
        registration=str(scene.root / "pi3/manifest.json"),
        frames=str(scene.root / "dslr/nerfstudio/transforms_undistorted.json"),
        expected_frames=len(frames),
    )
    with (
        TemporaryDirectory(prefix="games-depth-") as cache,
        work_progress("Projecting camera depth", len(frames), "views") as update,
    ):
        boxer.export_scene(
            entry,
            run.parent,
            boxer.load_rasterizer(cache),
            workers,
            output_folder=run,
            observations=(frames, registration),
            verbose=False,
            on_frame=update,
            previous_run={**previous, "scene": scene.scene_id} if previous else None,
        )
    progress = run / ".depth-progress.json"
    details = json.loads(progress.read_text()) if progress.exists() else previous
    rows = details["frames"]
    if not (run / "preview.jpg").is_file():
        boxer.preview(run, rows, scene.root)
    if overlays:
        dest = run / "overlays"
        dest.mkdir(exist_ok=True)
        for row in rows:
            _overlay(run, row, dest / (Path(row["original_name"]).stem + ".jpg"))
    return {
        k: details[k]
        for k in (
            "frames",
            "configuration",
            "input_point_count",
            "mean_coverage",
            "min_coverage",
            "finished_at",
        )
    }


class SceneDepthProjector:
    """Project a read-only scene package with the pinned Boxer CPU rasterizer on Linux."""

    def __init__(self, scene: Path | ScanNetPPScene):
        self._loaded = scene if isinstance(scene, ScanNetPPScene) else None
        self.scene = scene.root if isinstance(scene, ScanNetPPScene) else Path(scene).resolve()

    def export(
        self,
        output_root: Path = Path("outputs"),
        *,
        views: Sequence[str] | None = None,
        viewnum: int | None = None,
        resume: bool = False,
        workers: int = 2,
        overlays: bool = False,
    ) -> Path:
        """Write uint16 camera-Z depth in mm. Return the run manifest after PNG verification.

        Select views by exact RGB filename. Resume requires the same scene, selected
        views and matching input contents. Empty projections and out-of-range depth fail.
        """
        if not __debug__:
            raise RuntimeError("The Boxer reference exporter requires Python assertions enabled")
        if not 1 <= workers <= 8:
            raise ValueError("workers must be between 1 and 8")
        run = (Path(output_root) / self.scene.name / "scene_parsing/observations").resolve()
        if self.scene == run or self.scene in run.parents or run in self.scene.parents:
            raise ValueError(f"Run directory must be separate from scene inputs: {run}")
        if not resume:
            run.mkdir(parents=True, exist_ok=False)
        target = run / "manifest.json"
        request = {"scene": str(self.scene), "views": None if views is None else list(views)}
        if viewnum is not None:
            request["viewnum"] = viewnum
        with _lock_run(run):
            if resume:
                state = json.loads(target.read_text())
                if state.get("operation") != "project_depth" or state.get("output_format") != 2:
                    raise ValueError(f"{target}: unsupported depth run format; start a new run")
                if state.get("request") != request or state["scene_id"] != self.scene.name:
                    raise ValueError(f"{target}: scene or view selection changed; start a new run")
            else:
                state = {
                    "scene_id": self.scene.name,
                    "request": request,
                    "output_format": 2,
                    "status": "running",
                    "stage": "scene_parsing",
                    "operation": "project_depth",
                }
                boxer.save_json(target, state)
            # Check provenance before touching an existing successful run.
            try:
                scene = self._loaded or ScanNetPPScene.load(self.scene)
                selected = scene.select_views(request["views"], viewnum=viewnum)
                if len({Path(v.name).stem for v in selected}) != len(selected):
                    raise ValueError("Requested views produce duplicate depth filenames")
                hashes = dict(scene.source_sha256)
                hashes.update((v.rgb_path, v.rgb_sha256) for v in selected)
                if self._loaded is not None:
                    for path, expected in hashes.items():
                        if file_sha256(path) != expected:
                            raise ValueError(f"Source changed since scene load: {path}")
                provenance = {
                    "source_sha256": {str(path): digest for path, digest in hashes.items()},
                    "cloud_coordinates": scene.cloud_coordinates,
                    "dslr_world_to_dataset": scene.dslr_to_scene.tolist(),
                    "geometry_input_views": dict(scene.geometry_input_views),
                    "observation_split": "train",
                }
            except Exception as error:
                if state["status"] != "complete":
                    state.update(status="failed", error=str(error))
                    boxer.save_json(target, state)
                raise
            implementation = {
                "boxer_exporter_sha256": file_sha256(Path(boxer.__file__)),
                "boxer_kernel_sha256": file_sha256(boxer.REPO / "utils/depth_projection.cpp"),
            }
            if "implementation" in state and state["implementation"] != implementation:
                raise ValueError(f"{target}: depth implementation changed; start a new run")
            if "inputs" in state and provenance != state["inputs"]:
                raise ValueError(f"{target}: input contents changed; start a new run")
            previous_run = dict(state) if "configuration" in state else None
            state.pop("error", None)
            state.update(
                status="running",
                inputs=provenance,
                implementation=implementation,
                workers=workers,
            )
            boxer.save_json(target, state)
            try:
                details = _project_depth(scene, selected, run, workers, overlays, previous_run)
                state.update(details, frame_count=len(details["frames"]), preview="preview.jpg")
                for filename, expected in hashes.items():
                    if file_sha256(filename) != expected:
                        raise ValueError(f"Source changed during export: {filename}")
                state["status"] = "complete"
            except KeyboardInterrupt:
                state.update(status="interrupted")
                raise
            except Exception as error:
                state.update(status="failed", error=str(error))
                raise
            finally:
                boxer.save_json(target, state)
            (run / ".depth-progress.json").unlink(missing_ok=True)
        return target


def main() -> int:
    """Run the public depth exporter; return a nonzero exit code with the scene on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="ScanNet++ scene directory containing pi3/")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--viewnum", type=int, help="Maximum number of training views")
    selection.add_argument(
        "--views", nargs="+", metavar="FILENAME", help="Default: all official training views"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overlays", action="store_true", help="Save RGB/depth overlay JPEGs")
    args = parser.parse_args()
    try:
        print(
            f"[{args.scene.name}] {'Verifying' if args.resume else 'Projecting'} depth for the selected views",
            flush=True,
        )
        manifest = SceneDepthProjector(args.scene).export(
            args.output_root,
            views=args.views,
            viewnum=args.viewnum,
            resume=args.resume,
            workers=args.workers,
            overlays=args.overlays,
        )
    except Exception as error:
        print(
            f"{args.scene.name}: depth export failed: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1
    print(f"{args.scene.name}: depth export complete. Open {manifest.parent / 'preview.jpg'}")
    return 0

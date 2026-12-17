"""Detect, segment and fuse object instances from calibrated ScanNet++ observations.

Boxer and SAM 3 use the active Python environment by default. The exported instance
clouds and oriented boxes use metric dataset coordinates. Dense labels follow the vertex
order of the input Pi3X PLY, with zero reserved for points lacking sufficient evidence.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from games_boxer.scripts.export_pi3_depth_maps import REPO as BOXER_ROOT
from games_boxer.scripts.export_pi3_depth_maps import save_json
from plyfile import PlyData, PlyElement

from utils import object_name
from utils.load_model_config import load_model_config
from utils.measure_runtime import work_progress
from utils.store_artifacts import file_sha256
from utils.store_artifacts import lock_directory as _lock_run

from .prepare_observations import ScanNetPPScene

_WEIGHTS = (
    "boxernet_hw960in2x6d768-c88128f8.ckpt",
    "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
    "owlv2-base-patch16-ensemble.pt",
)


# Read the native worker progress records; keep model diagnostics in the per-step log.
_VIEW_PROGRESS = {
    "detect": ("Boxer box detection", re.compile(r"^BoxerNet:.*?\|\s*(\d+)/(\d+)\s*\[")),
    "segment": ("SAM 3 mask segmentation", re.compile(r"^(\d+)/(\d+) frame=")),
    "vote": ("Multi-view instance fusion", re.compile(r"^Votes (\d+)/(\d+):")),
}


def _run_worker(cmd, *, name, views, env, cwd, stdout):
    """Stream the worker's real frame counts and retain its diagnostic output on failure."""
    if name not in _VIEW_PROGRESS:
        return subprocess.run(
            cmd, env=env, cwd=cwd, stdout=stdout, stderr=subprocess.STDOUT
        ).returncode
    label, pattern = _VIEW_PROGRESS[name]
    with (
        work_progress(label, views, "views") as update,
        subprocess.Popen(
            cmd,
            env=env,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as process,
    ):
        try:
            for line in process.stdout:
                stdout.write(line)
                match = pattern.match(line)
                if match and int(match[2]) == views:
                    update(int(match[1]))
            return process.wait()
        except BaseException:
            process.kill()
            raise


class BoxerInstanceSegmenter:
    """Bind the lab Boxer detector and official SAM 3 image model to local runtimes.

    Supply Python executables from the prepared model environments, a local Boxer weights
    directory, the SAM 3 source checkout and its image checkpoint. Construction validates
    those paths without importing model packages or initializing CUDA.
    """

    def __init__(
        self,
        *,
        boxer_python: Path,
        boxer_checkpoints: Path,
        sam3_root: Path,
        sam3_checkpoint: Path,
        sam3_python: Path | None = None,
    ):
        # Resolving a venv interpreter symlink would discard its environment.
        self.boxer_python = Path(boxer_python).absolute()
        self.sam_python = Path(sam3_python or boxer_python).absolute()
        self.weights = Path(boxer_checkpoints).resolve()
        self.sam_root = Path(sam3_root).resolve()
        self.checkpoint = Path(sam3_checkpoint).resolve()
        for exe in (self.boxer_python, self.sam_python):
            if not exe.is_file() or not os.access(exe, os.X_OK):
                raise ValueError(f"Expected an executable model Python: {exe}")
        for path in (
            self.checkpoint,
            self.sam_root / "sam3/__init__.py",
            self.sam_root / "sam3/model_builder.py",
            self.sam_root / "sam3/assets/bpe_simple_vocab_16e6.txt.gz",
            *(self.weights / name for name in _WEIGHTS),
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

    def export(
        self,
        scene_root: Path,
        output_root: Path = Path("outputs"),
        *,
        viewnum: int | None = None,
        keep_intermediates: bool = False,
        resume: bool = False,
    ) -> Path:
        """Process the selected official training views and return a verified run manifest.

        Each invocation claims a fresh directory. Default runs release the private working files
        and retain a failing child’s log on error. keep_intermediates preserves the debug tree.
        The registered raw PLY and the read-only RGB files remain the sources of record.
        """
        scene_root = Path(scene_root).resolve()
        run = (Path(output_root) / scene_root.name / "scene_parsing/evidence/instances").resolve()
        if run == scene_root or scene_root in run.parents or run in scene_root.parents:
            raise ValueError(f"Run directory must be separate from scene inputs: {run}")
        run.mkdir(parents=True, exist_ok=True)
        with _lock_run(run):
            manifest = run / "manifest.json"
            if manifest.exists():
                previous = json.loads(manifest.read_text())
                if not resume or previous["status"] == "complete":
                    raise FileExistsError(manifest)
                if (
                    previous["scene_id"] != scene_root.name
                    or previous["operation"] != "segment_instances"
                    or previous.get("viewnum") != viewnum
                ):
                    raise ValueError(
                        "Instance output belongs to a different operation or view selection"
                    )
                # A killed publisher may have renamed only some of its staged products.
                for name in ("clouds", "masks", ".work", "debug"):
                    if (run / name).is_dir():
                        shutil.rmtree(run / name)
                for name in (
                    "scene.ply",
                    "segmentation.jpg",
                    "surface.ply",
                    "surface_labels.npy",
                    "point_labels.npy",
                    "failure.log",
                ):
                    (run / name).unlink(missing_ok=True)
            elif any(run.iterdir()):
                raise FileExistsError(f"Expected an empty instance directory: {run}")
            return self._segment(scene_root, run, keep_intermediates, viewnum)

    def _segment(
        self, scene_root: Path, run: Path, keep_intermediates: bool, viewnum: int | None
    ) -> Path:
        manifest = run / "manifest.json"
        stage = run / ("debug" if keep_intermediates else ".work")
        logs = stage / "logs"
        logs.mkdir(parents=True)
        state = dict(
            scene_id=scene_root.name,
            stage="scene_parsing",
            operation="segment_instances",
            viewnum=viewnum,
            status="running",
        )
        save_json(manifest, state)
        try:
            scene = ScanNetPPScene.load(scene_root)
            vendor = BOXER_ROOT
            frames = self._prepare_inputs(
                scene, stage, vendor, state, keep_intermediates=keep_intermediates
            )
            prep = stage / "preparation"
            cache = prep / "boxer_checkpoints"
            env = dict(os.environ, GAMES_BOXER_CHECKPOINTS=str(cache), PYTHONDONTWRITEBYTECODE="1")
            env.pop("PYTHONOPTIMIZE", None)
            env.pop("PYTHONPATH", None)

            def execute(name, script, *args, python=self.boxer_python):
                """Record the exact child invocation before starting it and retain stderr on failure."""
                cmd = list(map(str, [python, "-Bu", script, *args]))
                state["current_step"] = name
                if keep_intermediates:
                    state.setdefault("commands", {})[name] = cmd
                save_json(manifest, state)
                log = logs / f"{name}.log"
                phases = {
                    "prepare_cloud": "Preparing the Boxer point cloud",
                    "base_bounds": "Consolidating 3D instances",
                    "export_instances": "Exporting instance clouds and boxes",
                }
                if name not in _VIEW_PROGRESS and (name in phases or keep_intermediates):
                    print(f"  {phases.get(name, name)}", file=sys.stderr, flush=True)
                with log.open("w") as stream:
                    returncode = _run_worker(
                        cmd,
                        name=name,
                        views=len(frames),
                        env=env,
                        cwd=stage,
                        stdout=stream,
                    )
                if returncode:
                    if not keep_intermediates:
                        log = log.replace(run / "failure.log")
                    raise RuntimeError(f"{name} exited with status {returncode}. See {log}")

            masks = self._segment_views(scene, frames, stage, vendor, execute)
            geometry = fuse_instance_geometry(
                scene, stage, vendor, masks, execute, keep_intermediates=keep_intermediates
            )
            state["current_step"] = "publish_instances"
            published = stage / "publish"
            published.mkdir()
            result = publish_instance_results(geometry, masks, frames, scene.point_count, published)
            for filename, digest in state["source_sha256"].items():
                if file_sha256(Path(filename)) != digest:
                    raise ValueError(f"Source changed during segmentation: {filename}")
            result["products"] = {
                str(p.relative_to(published)): file_sha256(p)
                for p in published.rglob("*")
                if p.is_file()
            }
            completed = []
            try:
                for child in published.iterdir():
                    completed.append(child.replace(run / child.name))
                published.rmdir()
                state.update(result)
                state.pop("current_step", None)
                state["status"] = "complete"
                save_json(manifest, state)
            except BaseException:
                published.mkdir(exist_ok=True)
                for child in completed:
                    child.replace(published / child.name)
                for field in result:
                    state.pop(field, None)
                raise
        except KeyboardInterrupt:
            state.update(status="interrupted")
            raise
        except Exception as error:
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            if state["status"] != "complete":
                save_json(manifest, state)
            if not keep_intermediates:
                shutil.rmtree(stage)
        return manifest

    def _prepare_inputs(
        self,
        scene: ScanNetPPScene,
        stage: Path,
        vendor: Path,
        state: dict,
        *,
        keep_intermediates: bool,
    ) -> list[dict]:
        """Write native frame/registration records and fingerprint observations, code and models.

        Each run gets its own OWLv2 cache directory. The supplied model weights are accessed
        through links so that creating a missing text embedding never writes to a checkout.
        """
        views = scene.select_views(viewnum=state["viewnum"])
        frames = [v.boxer_record() for v in views]
        prep = stage / "preparation"
        prep.mkdir()
        save_json(prep / "frames.json", frames)
        reg = prep / "registration.json"
        save_json(
            reg,
            dict(
                original_points=scene.point_count,
                source_to_original_world=scene.cloud_to_scene.tolist(),
            ),
        )
        cache = prep / "boxer_checkpoints"
        cache.mkdir()
        checkpoints = [self.weights / name for name in _WEIGHTS]
        for path in [
            *checkpoints,
            *sorted(self.weights.glob("owlv2-base-patch16-ensemble_textemb_*.pt")),
        ]:
            (cache / path.name).symlink_to(path)
        source_hashes = {str(p): h for p, h in scene.source_sha256.items()}
        source_hashes.update({str(v.rgb_path): v.rgb_sha256 for v in views})
        if keep_intermediates:
            for name in ("dslr/train_test_lists.json", "dslr/nerfstudio/transforms.json"):
                source_hashes[str(scene.root / name)] = file_sha256(scene.root / name)
        state["model_source"] = {"boxer_fork_revision": "6464e1ace3af8e1ec7bf143c22890b9a10af1fe9"}
        state["games_implementation_sha256"] = {
            p.name: file_sha256(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("process_instance_geometry.py"),
                Path(__file__).with_name("prepare_observations.py"),
            )
        }
        state.update(
            source_sha256=source_hashes,
            source_scene=str(scene.root),
            source_cloud=str(scene.point_cloud),
            cloud_to_scene=scene.cloud_to_scene.tolist(),
            geometry_input_views=dict(scene.geometry_input_views),
            observation_split="train",
            models={
                "boxer_python": str(self.boxer_python),
                "sam3_python": str(self.sam_python),
                "sam3_root": str(self.sam_root),
                "weights_sha256": {
                    str(p.resolve()): file_sha256(p)
                    for p in [self.checkpoint, *sorted(cache.iterdir())]
                },
                "sam3_sources_sha256": {
                    str(p.relative_to(self.sam_root)): file_sha256(p)
                    for p in sorted((self.sam_root / "sam3").rglob("*.py"))
                },
                "bpe_sha256": file_sha256(
                    self.sam_root / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
                ),
            },
            implementation_sha256={
                str(p.relative_to(vendor)): file_sha256(p)
                for p in sorted(vendor.rglob("*"))
                if p.suffix in {".py", ".csv", ".cpp"}
            },
        )
        return frames

    def _segment_views(
        self, scene: ScanNetPPScene, frames: list[dict], stage: Path, vendor: Path, execute
    ) -> Path:
        """Detect boxes and return the verified directory of native RGB-resolution masks."""
        prep = stage / "preparation"
        worker = Path(__file__).with_name("process_instance_geometry.py")
        cloud = prep / "working_1cm.ply"
        execute(
            "prepare_cloud", worker, "prepare", scene.point_cloud, prep / "registration.json", cloud
        )
        boxes = stage / "boxer" / scene.scene_id
        execute(
            "detect",
            vendor / "run_boxer.py",
            "--input",
            scene.root,
            "--rgbd_dir",
            prep,
            "--point_cloud",
            cloud,
            "--start_n",
            "1",
            "--skip_n",
            "1",
            "--max_n",
            len(frames),
            "--fuse",
            "--class-aware-fusion",
            "--skip_viz",
            "--output_dir",
            boxes.parent,
        )
        scripts = vendor / "scripts"
        masks = stage / "sam3"
        execute(
            "segment",
            scripts / "sam3_box_masks.py",
            "--sam3-root",
            self.sam_root,
            "--checkpoint",
            self.checkpoint,
            "--rgbd-dir",
            prep,
            "--detections",
            boxes / "owl_2dbbs.csv",
            "--output",
            masks,
            "--batch-size",
            "4",
            "--device",
            "cuda",
            python=self.sam_python,
        )
        _check_mask_prompts(frames, boxes / "owl_2dbbs.csv", masks / "masks")

        return masks / "masks"


def _check_mask_prompts(frames: list[dict], detections: Path, masks: Path) -> None:
    """Match each packed SAM mask to its native-resolution Boxer prompt before voting.

    Frame timestamps are global frame indices in 100 ms units. Row order, pixel scaling
    and clipping must agree, including frames with zero detections.
    """
    rows = defaultdict(list)
    with detections.open() as stream:
        for row in csv.DictReader(stream):
            rows[int(row["time_ns"])].append(row)
    for frame in frames:
        index = frame["frame_index"]
        width, height = frame["image_size"]
        expected = rows.pop(index * 100_000_000, [])
        path = masks / f"frame_{index:05d}.npz"
        with np.load(path, allow_pickle=False) as mask:
            size = (int(mask["width"]), int(mask["height"]))
            if (
                int(mask["frame_index"]) != index
                or size != (width, height)
                or mask["labels"].tolist() != [row["name"] for row in expected]
                or mask["masks_packed"].shape != (len(expected), (height * width + 7) // 8)
            ):
                raise ValueError(f"Mask identity or dimensions disagree with detections: {path}")
            boxes = np.asarray(
                [[float(row[k]) for k in ("x1", "y1", "x2", "y2")] for row in expected],
                dtype=np.float32,
            ).reshape(-1, 4)
            scales = np.asarray(
                [
                    [width / int(row["img_width"]), height / int(row["img_height"])]
                    for row in expected
                ]
            ).reshape(-1, 2)
            target = np.clip(
                boxes * np.tile(scales, 2), 0, [width - 1, height - 1, width - 1, height - 1]
            )
            actual = mask["boxes"]
            if actual.shape != target.shape or not np.allclose(
                actual, target, rtol=1e-6, atol=2e-4
            ):
                raise ValueError(f"SAM prompt coordinates disagree with detections: {path}")
    if rows:
        raise ValueError(f"Detection timestamps outside the selected views: {sorted(rows)}")


def main() -> int:
    """Parse local model paths and report the completed scene run or the failing operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument(
        "--config", type=Path, help="Model paths (default: games.json in the working directory)"
    )
    for name in ("boxer-python", "boxer-checkpoints", "sam3-root", "sam3-checkpoint"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--viewnum", type=int, help="Maximum number of training views")
    parser.add_argument("--sam3-python", type=Path, help="Defaults to --boxer-python")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Keep Boxer diagnostics and the ScanNet++ compatibility export under debug/",
    )
    args = parser.parse_args()
    try:
        load_model_config(args)
        if not all((args.boxer_checkpoints, args.sam3_root, args.sam3_checkpoint)):
            parser.error("Set Boxer and SAM 3 paths in games.json or pass their CLI options")
        segmenter = BoxerInstanceSegmenter(
            boxer_python=args.boxer_python,
            boxer_checkpoints=args.boxer_checkpoints,
            sam3_root=args.sam3_root,
            sam3_checkpoint=args.sam3_checkpoint,
            sam3_python=args.sam3_python,
        )
        manifest = segmenter.export(
            args.scene,
            args.output_root,
            viewnum=args.viewnum,
            keep_intermediates=args.keep_intermediates,
        )
        print(f"Open {manifest.parent / 'scene.ply'} or {manifest.parent / 'segmentation.jpg'}")
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


@dataclass(frozen=True)
class FusedInstanceGeometry:
    """Files consumed by publication after the final Boxer identity pass."""

    scene_dir: Path
    working_cloud: Path
    working_labels: Path


def fuse_instance_geometry(
    scene: ScanNetPPScene,
    stage: Path,
    vendor: Path,
    masks: Path,
    execute,
    *,
    keep_intermediates: bool,
) -> FusedInstanceGeometry:
    """Vote in the working cloud, then reconcile identities in the original ScanNet++ order.

    Each identity pass consumes bounds expanded by the preceding dense export. Temporary
    datasets supply those bounds and the next pass's mesh. Return the dense export,
    working point cloud and point labels needed to publish the final scene.
    """
    from games_boxer.scripts.export_pi3_depth_maps import save_json

    prep = stage / "preparation"
    reg, cloud = prep / "registration.json", prep / "working_1cm.ply"
    boxes = stage / "boxer" / scene.scene_id
    scripts = vendor / "scripts"
    worker = Path(__file__).with_name("process_instance_geometry.py")
    base, identity, final = [stage / name for name in ("base", "identity", "final")]
    for folder in (identity, final):
        folder.mkdir()
        for resource in (prep, boxes.parent):
            (folder / resource.name).symlink_to(
                Path("..") / resource.name, target_is_directory=True
            )
    execute(
        "vote",
        scripts / "fuse_sam3_instances.py",
        "--point-cloud",
        cloud,
        "--rgbd-dir",
        prep,
        "--raw-boxes",
        boxes / "boxer_3dbbs.csv",
        "--fused-boxes",
        boxes / "boxer_3dbbs_fused.csv",
        "--mask-dir",
        masks,
        "--output",
        base / "run",
        "--background-cleanup",
        "--bbox-orientation",
        "boxer",
    )

    def export_geometry(name, folder, dataset, mode, mesh=None):
        """Extend working boxes to observed dense and mesh points before the next identity pass."""
        execute(
            name,
            scripts / "export_scannetpp_instances.py",
            "--run",
            folder / "run",
            "--original-point-cloud",
            scene.point_cloud,
            "--registration",
            reg,
            "--rgbd-dir",
            prep,
            "--source-scene",
            scene.root,
            "--scene-id",
            scene.scene_id,
            "--output",
            dataset,
            *(["--geometry-output", mode] if mode else []),
            *(["--reuse-mesh", mesh] if mesh is not None else []),
        )
        return dataset / "data" / scene.scene_id

    def export_intermediate_bounds(name, folder, mesh=None):
        # Only bounds and mesh feed the next pass. Keep reusable paths valid after the
        # temporary dense export is released (including the identity cleanup signature).
        with TemporaryDirectory(dir=folder, prefix="dense-") as scratch:
            exported = export_geometry(name, folder, Path(scratch), "bounds", mesh)
            retained = folder / "run/mesh.ply"
            (exported / "scans/mesh_aligned_0.05.ply").replace(retained)
            metadata_path = folder / "run/instances.json"
            metadata = json.loads(metadata_path.read_text())
            metadata.pop("dataset")
            for obj in metadata["objects"]:
                obj.pop("point_cloud")
            save_json(metadata_path, metadata)
        return retained

    mesh = export_intermediate_bounds("base_bounds", base)
    execute("consolidate", worker, "consolidate", vendor, base, identity)
    mesh = export_intermediate_bounds("identity_bounds", identity, mesh)
    execute("clean", worker, "clean", vendor, identity, final)
    dataset = final / "run/dataset"
    mode = None if keep_intermediates else "instances"
    scene_dir = export_geometry("export_instances", final, dataset, mode, mesh)
    return FusedInstanceGeometry(scene_dir, cloud, final / "run/working_instance_ids.npy")


def _verify_instance_index(scene_dir: Path, point_count: int) -> dict:
    """Check contiguous IDs and dense counts, including points assigned to the background.

    Read labels in blocks and return the manifest metadata only after the counts agree.
    """
    index = scene_dir / "instance_manifest.json"
    info = json.loads(index.read_text())
    labels = np.load(scene_dir / "scans/pc_instance_ids.npy", mmap_mode="r")
    expected = np.array(
        [info["dense_unassigned_points"], *[o["dense_point_count"] for o in info["objects"]]]
    )
    if (
        info["dense_point_count"] != point_count
        or info["instance_count"] != len(info["objects"])
        or labels.shape != (point_count,)
        or labels.dtype != np.uint32
        or [o["id"] for o in info["objects"]] != list(range(1, len(expected)))
    ):
        raise ValueError(f"Invalid instance IDs or dense point indexing: {index}")
    # Count in blocks to avoid a full int64 copy of the raw point index.
    counts = np.zeros(len(expected), np.int64)
    for start in range(0, len(labels), 1_000_000):
        block = labels[start : start + 1_000_000]
        if block.max() >= len(expected):
            raise ValueError(f"Unknown instance ID in dense labels: {index}")
        counts += np.bincount(block, minlength=len(expected))
    if not np.array_equal(counts, expected):
        raise ValueError(f"Dense label counts disagree with instance manifest: {index}")
    return info


def instance_color(key: str) -> tuple[int, int, int]:
    """Assign a stable, visible RGB color to an instance or prompt label."""
    return tuple(60 + byte % 180 for byte in hashlib.sha256(key.encode()).digest()[:3])


def _scene_preview(geometry: FusedInstanceGeometry, destination: Path, objects: list[dict]) -> None:
    """Sample the registered working PLY in scene coordinates and color by final instance ID.

    Unassigned points provide gray room context. The preview includes the eight corners
    and twelve edges of each measured box; the individual PLYs retain full density and RGB.
    """
    cloud = PlyData.read(geometry.working_cloud)["vertex"].data
    ids = np.load(geometry.working_labels, mmap_mode="r")
    if ids.shape != (len(cloud),):
        raise ValueError("Working labels and preview cloud must index the same points")
    sample = np.linspace(0, len(cloud) - 1, min(len(cloud), 150000), dtype=int)
    dtype = [(a, "f4") for a in "xyz"] + [(a, "u1") for a in ("red", "green", "blue")]
    vertices = np.empty(len(sample) + 8 * len(objects), dtype=dtype)
    colors = np.array(
        [(150, 150, 150), *[instance_color(str(o["id"])) for o in objects]], dtype=np.uint8
    )
    for axis in "xyz":
        vertices[axis][: len(sample)] = cloud[axis][sample]
    for channel, name in enumerate(("red", "green", "blue")):
        vertices[name][: len(sample)] = colors[ids[sample], channel]
    signs = np.array([[1 if i & bit else -1 for bit in (1, 2, 4)] for i in range(8)])
    edges = []
    for pos, obj in enumerate(objects):
        start = len(sample) + pos * 8
        box = obj["obb"]
        corners = (signs * np.asarray(box["axesLengths"]) / 2) @ np.reshape(
            box["normalizedAxes"], (3, 3)
        ) + box["centroid"]
        for a, xyz in zip("xyz", corners.T):
            vertices[a][start : start + 8] = xyz
        for name, value in zip(("red", "green", "blue"), colors[obj["id"]]):
            vertices[name][start : start + 8] = value
        edges.extend(
            (start + i, start + (i | bit)) for i in range(8) for bit in (1, 2, 4) if not i & bit
        )
    links = np.array(edges, dtype=[("vertex1", "i4"), ("vertex2", "i4")])
    PlyData(
        [PlyElement.describe(vertices, "vertex"), PlyElement.describe(links, "edge")], text=False
    ).write(destination)


def _mask_preview(frames: list[dict], masks: Path, destination: Path) -> None:
    """Overlay SAM masks on up to four native RGB views; higher mask quality wins overlaps.

    Resize each image and its masks together for the contact sheet. The lossless packed
    archives published beside it preserve full resolution and all overlapping prompts.
    """
    tiles = []
    for idx in np.linspace(0, len(frames) - 1, min(4, len(frames)), dtype=int):
        frame = frames[idx]
        rgb = cv2.imread(frame["image"])
        if rgb is None:
            raise ValueError(f"Cannot read observation: {frame['image']}")
        w, h = frame["image_size"]
        width, height = 480, max(1, round(480 * h / w))
        tile = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        with np.load(masks / f"frame_{frame['frame_index']:05d}.npz", allow_pickle=False) as data:
            packed = data["masks_packed"]
            base = tile.copy()
            for i in np.argsort(data["scores"], kind="stable"):
                mask = np.unpackbits(packed[i], count=w * h).reshape(h, w)
                selected = cv2.resize(
                    mask, (width, height), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                color = np.array(instance_color(str(data["labels"][i]))[::-1])
                tile[selected] = (base[selected] * 0.45 + color * 0.55).astype(np.uint8)
        cv2.putText(
            tile,
            frame["original_name"],
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            frame["original_name"],
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    tile_height = max(t.shape[0] for t in tiles)
    cols = min(len(tiles), 2)
    canvas = np.zeros((tile_height * ((len(tiles) + cols - 1) // cols), 480 * cols, 3), np.uint8)
    for i, tile in enumerate(tiles):
        y = tile_height * (i // cols)
        x = 480 * (i % cols)
        canvas[y : y + tile.shape[0], x : x + 480] = tile
    if not cv2.imwrite(str(destination), canvas):
        raise OSError(f"Could not write preview: {destination}")


def publish_instance_results(
    geometry: FusedInstanceGeometry,
    source_masks: Path,
    frames: list[dict],
    point_count: int,
    output: Path,
) -> dict:
    """Stage portable outputs and return the fields for a single run manifest.

    Link already-verified data within the run filesystem. Removing the private workspace
    after publication leaves the public files intact without copying dense geometry.
    """
    scene_dir = geometry.scene_dir
    info = _verify_instance_index(scene_dir, point_count)
    objects = info["objects"]
    (output / "clouds").mkdir()
    for obj in objects:
        path = Path(obj["point_cloud"])
        if path.is_absolute() or path.parts[:1] != ("instances",) or len(path.parts) != 2:
            raise ValueError(f"Unexpected instance cloud path: {path}")
        vertices = PlyData.read(scene_dir / path)["vertex"]
        if len(vertices) != obj["dense_point_count"]:
            raise ValueError(f"Instance PLY count disagrees with dense labels: {path}")
        published = Path("clouds") / (object_name(obj["label"], obj["id"]) + ".ply")
        os.link(scene_dir / path, output / published)
        obj["point_cloud"] = str(published)
    os.link(scene_dir / "scans/pc_instance_ids.npy", output / "point_labels.npy")
    os.link(scene_dir / "scans/mesh_aligned_0.05.ply", output / "surface.ply")
    labels_path = scene_dir / "scans/surface_instance_ids.npy"
    labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
    vertices = PlyData.read(output / "surface.ply")["vertex"]
    if labels.dtype != np.uint32 or labels.shape != (len(vertices),):
        raise ValueError("Surface labels must index the vertices of the published mesh")
    if set(np.unique(labels)) - {0} != {obj["id"] for obj in objects}:
        raise ValueError("Surface instance IDs disagree with the instance inventory")
    os.link(labels_path, output / "surface_labels.npy")
    masks = output / "masks"
    masks.mkdir()
    views = []
    for frame in frames:
        name = f"frame_{frame['frame_index']:05d}.npz"
        os.link(source_masks / name, masks / name)
        views.append(
            {"frame_id": frame["frame_index"], "rgb": frame["image"], "masks": f"masks/{name}"}
        )
    _scene_preview(geometry, output / "scene.ply", objects)
    _mask_preview(frames, masks, output / "segmentation.jpg")
    return dict(
        scene_preview="scene.ply",
        surface_mesh="surface.ply",
        surface_labels="surface_labels.npy",
        mask_preview="segmentation.jpg",
        dense_labels="point_labels.npy",
        instance_count=len(objects),
        dense_points=info["dense_point_count"],
        semantic_classes=info["semantic_classes"],
        frames=views,
        objects=[
            {
                k: o[k]
                for k in (
                    "id",
                    "label",
                    "semantic_id",
                    "point_cloud",
                    "obb",
                    "dense_point_count",
                    "source_candidate_ids",
                )
            }
            for o in objects
        ],
    )


if __name__ == "__main__":
    raise SystemExit(main())

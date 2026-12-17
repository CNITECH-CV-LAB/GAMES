"""Load prepared, undistorted ScanNet++ DSLR images and aligned mesh vertices.

The preparation manifest must supply PINHOLE intrinsics and OpenCV
camera-to-world poses in the mesh's original Z-up coordinate system.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from loaders.base_loader import BaseLoader
from utils.tw.obb import ObbTW
from utils.tw.pose import PoseTW


def visible_mesh_points(points, camera_to_world, K, width, height, max_points):
    """Keep nearest mesh vertices per 2x2 image cell, then sample uniformly.

    Visibility filtering prevents back walls from contributing depth through
    foreground furniture. Returned points retain the original mesh coordinates.
    """
    camera = (points - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
    depth = camera[:, 2]
    valid = np.isfinite(camera).all(axis=1) & (depth > 0.1)
    indices = np.flatnonzero(valid)
    uv = camera[valid] @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    inside = (
        (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    )
    indices, uv = indices[inside], uv[inside]
    if not len(indices):
        return np.empty((0, 3), dtype=np.float32)
    cells = np.floor(uv / 2).astype(np.int64)
    pixel_ids = cells[:, 1] * ((width + 1) // 2) + cells[:, 0]
    order = np.lexsort((depth[indices], pixel_ids))
    sorted_ids = pixel_ids[order]
    first = np.r_[True, sorted_ids[1:] != sorted_ids[:-1]]
    indices = indices[order[first]]
    if len(indices) > max_points:
        indices = indices[np.linspace(0, len(indices) - 1, max_points, dtype=int)]
    return np.ascontiguousarray(points[indices], dtype=np.float32)


class ScanNetPPLoader(BaseLoader):
    """Read a prepared frames.json without using semantic annotations or depth."""

    camera = "dslr_undistorted"
    device_name = "ScanNet++ DSLR"

    def __init__(
        self,
        scene_dir,
        rgbd_dir,
        point_cloud=None,
        skip_frames=1,
        max_frames=None,
        start_frame=1,
        max_points=30000,
    ):
        from plyfile import PlyData

        if skip_frames < 1 or start_frame < 1 or max_points < 1:
            raise ValueError("skip_frames, start_frame and max_points must be positive")
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive")
        self.scene_dir = Path(scene_dir).expanduser().resolve()
        self.rgbd_dir = Path(rgbd_dir).expanduser().resolve()
        self.point_cloud = (
            Path(point_cloud).expanduser().resolve()
            if point_cloud
            else self.scene_dir / "scans" / "mesh_aligned_0.05.ply"
        )
        self.resize = None
        self.max_points = max_points
        self.index = 0
        self.sem_id_to_name = {}

        manifest = json.loads((self.rgbd_dir / "frames.json").read_text())
        if isinstance(manifest, dict):
            manifest = manifest["frames"]
        self.frames = manifest[start_frame - 1 :: skip_frames]
        if max_frames is not None:
            self.frames = self.frames[:max_frames]
        if not self.frames:
            raise ValueError("No frames selected from the undistorted manifest")
        for frame in self.frames:
            if frame.get("model") != "PINHOLE" or len(frame.get("D", [])):
                raise ValueError("Expected already-undistorted PINHOLE images")
            pose = np.asarray(frame["camera_to_world_cv_source_z_up"], dtype=float)
            if (
                pose.shape != (4, 4)
                or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)
            ):
                raise ValueError("Invalid Z-up camera-to-world pose")
            if not self.image_path(frame).is_file():
                raise FileNotFoundError(self.image_path(frame))

        vertices = PlyData.read(str(self.point_cloud))["vertex"]
        self.points = np.column_stack([vertices[name] for name in ("x", "y", "z")])
        self.points = np.ascontiguousarray(
            self.points[np.isfinite(self.points).all(axis=1)], dtype=np.float32
        )
        if not len(self.points):
            raise ValueError("Point cloud contains no finite vertices")
        self.length = len(self.frames)
        print(
            f"ScanNetPPLoader: {self.scene_dir.name}, {self.length} undistorted frames, "
            f"{len(self.points):,} mesh vertices, Z-up world coordinates"
        )
        self._init_prefetch()

    def image_path(self, frame):
        # The preparation manifest records both the original filename and its
        # capture-stage renamed file; use the latter when present.
        if frame.get("capture_image"):
            return self.rgbd_dir / "image" / frame["capture_image"]
        return self.rgbd_dir / frame["image"]

    def load(self, idx):
        frame = self.frames[idx]
        image_path = self.image_path(frame)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        if frame.get("image_size") != [width, height]:
            raise ValueError(f"Image size differs from manifest: {image_path}")
        K = np.asarray(frame["K"], dtype=np.float64).copy()
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or K[0, 0] <= 0
            or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1])
            or not np.allclose([K[0, 1], K[1, 0]], 0)
        ):
            raise ValueError(f"Invalid PINHOLE intrinsics: {image_path}")
        if self.resize is not None:
            target_h = target_w = self.resize
            sx, sy = target_w / width, target_h / height
            K[0, 0] *= sx
            K[1, 1] *= sy
            K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
            K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
            image = cv2.resize(
                image, (target_w, target_h), interpolation=cv2.INTER_AREA
            )
            height, width = target_h, target_w
        # extrinsic/*.npy in this preparation uses USD Y-up. The manifest also
        # provides the original mesh Z-up pose, which is the required one here.
        pose = np.asarray(frame["camera_to_world_cv_source_z_up"], dtype=np.float64)
        points = visible_mesh_points(
            self.points, pose, K, width, height, self.max_points
        )
        if not len(points):
            raise ValueError(f"No mesh vertices project into {image_path}")
        camera = self.pinhole_from_K(
            width,
            height,
            K[0, 0],
            K[1, 1],
            K[0, 2],
            K[1, 2],
            valid_radius=(width, height),
        ).float()
        return {
            "img0": self.img_to_tensor(image),
            "cam0": camera,
            "T_world_rig0": PoseTW.from_Rt(
                torch.from_numpy(pose[:3, :3].copy()).float(),
                torch.from_numpy(pose[:3, 3].copy()).float(),
            ),
            "sdp_w": torch.from_numpy(points),
            "time_ns0": int(frame["frame_index"]) * 100_000_000,
            "bb2d0": torch.zeros(0, 4),
            "obbs": ObbTW(torch.zeros(0, 165)),
            "gt_labels": [],
            "source_image": str(image_path),
            "original_name": frame["original_name"],
        }

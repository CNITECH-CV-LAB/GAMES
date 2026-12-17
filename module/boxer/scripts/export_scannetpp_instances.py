"""Export SAM3 point instances as a ScanNet++-style DSLR/scans scene."""

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from utils.instance_segmentation import expand_obb_to_points


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def export_cameras(rgbd, source_scene, destination):
    frames = json.loads((rgbd / "frames.json").read_text())
    dslr = destination / "dslr"
    if (source_scene / "conversion.json").is_file() and rgbd.resolve() == (
        source_scene / "dslr"
    ).resolve():
        # The BlocksExchange converter has already produced a calibrated DSLR
        # tree, including distinct COLMAP and OpenCV pixel-center conventions.
        for name in (
            "colmap",
            "nerfstudio",
            "resized_undistorted_images",
            "resized_images",
        ):
            shutil.copytree(rgbd / name, dslr / name, dirs_exist_ok=True)
        for name in ("frames.json", "train_test_lists.json"):
            shutil.copy2(rgbd / name, dslr / name)
        return frames
    images = dslr / "resized_undistorted_images"
    masks = dslr / "resized_undistorted_masks"
    colmap = dslr / "colmap"
    nerfstudio = dslr / "nerfstudio"
    for directory in (images, masks, colmap, nerfstudio):
        directory.mkdir(parents=True, exist_ok=True)
    split = json.loads((source_scene / "dslr/train_test_lists.json").read_text())
    names = {frame["original_name"] for frame in frames}
    train = [name for name in split["train"] if name in names]
    test = [name for name in split["test"] if name in names]
    assert set(train) | set(test) == names and not (set(train) & set(test))
    original_ns = json.loads(
        (source_scene / "dslr/nerfstudio/transforms.json").read_text()
    )
    bad = {
        frame["file_path"]: frame.get("is_bad", False)
        for frame in original_ns["frames"] + original_ns.get("test_frames", [])
    }
    camera_lines, image_lines, cameras = [], [], {}
    normalized_frames, ns_frames = [], {}
    for frame in frames:
        name = frame["original_name"]
        path = (
            rgbd / "image" / frame["capture_image"]
            if frame.get("capture_image")
            else rgbd / frame["image"]
        )
        shutil.copy2(path, images / name)
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        # ScanNet++ anonymization masks: 0 is invalid, 255 is valid.
        magenta = (
            (image[:, :, 2] > 220) & (image[:, :, 0] > 220) & (image[:, :, 1] < 80)
        )
        mask_name = Path(name).stem + ".png"
        assert cv2.imwrite(str(masks / mask_name), (~magenta).astype(np.uint8) * 255)
        K = np.asarray(frame["K"], dtype=float)
        pose = np.asarray(frame["camera_to_world_cv_source_z_up"], dtype=float)
        camera_key = (width, height, *K.reshape(-1).tolist())
        if camera_key not in cameras:
            camera_id = len(cameras) + 1
            cameras[camera_key] = camera_id
            camera_lines.append(
                f"{camera_id} PINHOLE {width} {height} "
                f"{K[0, 0]:.17g} {K[1, 1]:.17g} {K[0, 2]:.17g} {K[1, 2]:.17g}"
            )
        camera_id = cameras[camera_key]
        world_to_camera = np.linalg.inv(pose)
        quaternion = Rotation.from_matrix(world_to_camera[:3, :3]).as_quat()
        q = np.r_[quaternion[3], quaternion[:3]]
        image_id = int(frame.get("colmap_image_id", frame["frame_index"] + 1))
        values = [*q, *world_to_camera[:3, 3]]
        image_lines.extend(
            [
                f"{image_id} "
                + " ".join(f"{v:.17g}" for v in values)
                + f" {camera_id} {name}",
                "",
            ]
        )
        normalized_frames.append(
            {
                "frame_index": frame["frame_index"],
                "original_name": name,
                "colmap_image_id": image_id,
                "camera_id": camera_id,
                "image": "resized_undistorted_images/" + name,
                "image_size": [width, height],
                "model": "PINHOLE",
                "K": K.tolist(),
                "D": [],
                "camera_to_world_cv_source_z_up": pose.tolist(),
            }
        )
        gl_pose = pose @ np.diag([1, -1, -1, 1])
        ns_frames[name] = {
            "file_path": name,
            "transform_matrix": gl_pose.tolist(),
            "mask_path": mask_name,
            "is_bad": bad.get(name, False),
            "fl_x": float(K[0, 0]),
            "fl_y": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
            "w": width,
            "h": height,
        }
    (colmap / "cameras.txt").write_text(
        "# Undistorted PINHOLE cameras; original metric world.\n"
        + "\n".join(camera_lines)
        + "\n"
    )
    (colmap / "images.txt").write_text(
        "# World-to-camera poses; empty feature observations.\n"
        + "\n".join(image_lines)
        + "\n"
    )
    (colmap / "points3D.txt").write_text(
        "# No SfM feature tracks exported; geometry is in scans/.\n"
    )
    K = np.asarray(frames[0]["K"])
    width, height = frames[0]["image_size"]
    ns = {
        "camera_model": "OPENCV",
        "fl_x": float(K[0, 0]),
        "fl_y": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "w": width,
        "h": height,
        "k1": 0.0,
        "k2": 0.0,
        "k3": 0.0,
        "k4": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "has_mask": True,
        "frames": [ns_frames[name] for name in train],
        "test_frames": [ns_frames[name] for name in test],
        "world_coordinate_system": "original aligned scene Z-up",
        "camera_coordinate_system": (
            "OpenGL; original OpenCV poses right-multiplied by diag(1,-1,-1,1)"
        ),
    }
    save_json(nerfstudio / "transforms_undistorted.json", ns)
    save_json(dslr / "frames.json", normalized_frames)
    save_json(
        dslr / "train_test_lists.json",
        {"train": train, "test": test, "has_masks": True},
    )
    return frames


def colored_records(points, colors, normals=None, labels=None, instance_ids=None):
    dtype = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    if labels is not None:
        dtype.extend([("label", "<i4"), ("instance_id", "<i4")])
    result = np.empty(len(points), dtype=dtype)
    for axis, name in enumerate("xyz"):
        result[name] = points[:, axis]
        result["n" + name] = normals[:, axis] if normals is not None else 0
    for axis, name in enumerate(("red", "green", "blue")):
        result[name] = colors[:, axis]
    if labels is not None:
        result["label"] = labels
        result["instance_id"] = np.where(
            instance_ids > 0, instance_ids.astype(np.int32), -1
        )
    return result


def scene_mesh_arrays(points, colors, frames, existing_mesh=None):
    """Reuse existing geometry during relabeling, or reconstruct it once."""
    if existing_mesh is not None:
        mesh = PlyData.read(str(existing_mesh))
        vertices = mesh["vertex"]
        return (
            np.column_stack([vertices[a] for a in "xyz"]),
            np.column_stack([vertices[a] for a in ("red", "green", "blue")]),
            np.column_stack([vertices[a] for a in ("nx", "ny", "nz")]),
            np.stack(mesh["face"]["vertex_indices"]).astype(np.int32),
        )

    import open3d as o3d

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points.astype(float))
    pc.colors = o3d.utility.Vector3dVector(colors.astype(float) / 255)
    pc = pc.voxel_down_sample(0.02)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=40))
    camera_centers = np.array(
        [np.array(f["camera_to_world_cv_source_z_up"])[:3, 3] for f in frames]
    )
    _, camera_index = cKDTree(camera_centers).query(np.asarray(pc.points))
    normals = np.asarray(pc.normals)
    towards_camera = camera_centers[camera_index] - np.asarray(pc.points)
    normals[(normals * towards_camera).sum(axis=1) < 0] *= -1
    pc.normals = o3d.utility.Vector3dVector(normals)
    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pc, depth=9, scale=1.05, n_threads=8
    )
    mesh.remove_vertices_by_mask(np.asarray(density) < np.quantile(density, 0.02))
    mesh = mesh.crop(pc.get_axis_aligned_bounding_box())
    target_faces = min(len(mesh.triangles), max(200000, int(len(mesh.triangles) * 0.2)))
    mesh = mesh.simplify_quadric_decimation(target_faces)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.compute_vertex_normals()
    return (
        np.asarray(mesh.vertices).copy(),
        np.clip(np.asarray(mesh.vertex_colors) * 255, 0, 255).astype(np.uint8),
        np.asarray(mesh.vertex_normals).copy(),
        np.asarray(mesh.triangles, dtype=np.int32).copy(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--original-point-cloud", required=True, type=Path)
    parser.add_argument("--registration", required=True, type=Path)
    parser.add_argument("--rgbd-dir", required=True, type=Path)
    parser.add_argument("--source-scene", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scene-id", default="67d702f2e8")
    parser.add_argument("--reuse-mesh", type=Path)
    parser.add_argument("--geometry-output", choices=("bounds", "instances"),
                        help="Write only geometry needed for a GAMES identity pass or instance export")
    args = parser.parse_args()
    dataset = args.output
    scene = dataset / "data" / args.scene_id
    scans, instance_dir = scene / "scans", scene / "instances"
    scans.mkdir(parents=True, exist_ok=True)
    instance_dir.mkdir(exist_ok=True)
    metadata = json.loads((args.run / "instances.json").read_text())
    objects = metadata["objects"]
    labels = sorted({obj["label"] for obj in objects})
    semantic_lookup = np.full(len(objects) + 1, -100, dtype=np.int32)
    for obj in objects:
        obj["semantic_id"] = labels.index(obj["label"])
        semantic_lookup[obj["id"]] = obj["semantic_id"]
    vertices = PlyData.read(metadata["working_point_cloud"])["vertex"]
    points = np.column_stack([vertices[a] for a in "xyz"]).astype(np.float32)
    colors = np.column_stack([vertices[a] for a in ("red", "green", "blue")])
    instance_ids = np.load(args.run / "working_instance_ids.npy")
    assert len(instance_ids) == len(points)
    tree = cKDTree(points)
    transform = np.asarray(
        json.loads(args.registration.read_text())["source_to_original_world"]
    )
    rotation = transform[:3, :3] / np.cbrt(np.linalg.det(transform[:3, :3]))
    raw = PlyData.read(str(args.original_point_cloud))["vertex"]
    dense_ids = np.lib.format.open_memmap(
        scans / "pc_instance_ids.npy", mode="w+", dtype=np.uint32, shape=(len(raw),)
    )
    counts = np.zeros(len(objects) + 1, dtype=np.int64)
    anonymized = []
    print(f"Propagating labels to all {len(raw):,} original points...", flush=True)
    dtype = colored_records(
        np.zeros((0, 3)), np.zeros((0, 3)), labels=np.zeros(0), instance_ids=np.zeros(0)
    ).dtype
    types = {"f": "float", "u": "uchar", "i": "int"}
    with (scans / "pc_aligned.ply").open("wb") as file:
        header = (
            "ply\nformat binary_little_endian 1.0\nelement vertex "
            + str(len(raw))
            + "\n"
        )
        for name in dtype.names:
            header += f"property {types[dtype[name].kind]} {name}\n"
        file.write((header + "end_header\n").encode())
        for offset in range(0, len(raw), 500000):
            block = raw.data[offset : offset + 500000]
            p = np.column_stack([block[a] for a in "xyz"]).astype(np.float64)
            p = p @ transform[:3, :3].T + transform[:3, 3]
            finite = np.isfinite(p).all(axis=1)
            nearest = np.full(len(p), len(points), dtype=np.int64)
            distance = np.full(len(p), np.inf)
            distance[finite], nearest[finite] = tree.query(
                p[finite], workers=4, distance_upper_bound=0.025
            )
            ids = np.zeros(len(p), dtype=np.uint32)
            valid = nearest < len(points)
            ids[valid] = instance_ids[nearest[valid]]
            dense_ids[offset : offset + len(block)] = ids
            counts += np.bincount(ids, minlength=len(counts))
            rgb = np.column_stack([block[a] for a in ("red", "green", "blue")])
            normals = None
            if all(axis in block.dtype.names for axis in ("nx", "ny", "nz")):
                normals = np.column_stack([block[a] for a in ("nx", "ny", "nz")])
                normals = normals @ rotation.T
                length = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = np.divide(
                    normals, length, out=np.zeros_like(normals), where=length > 0
                )
            records = colored_records(p, rgb, normals, semantic_lookup[ids], ids)
            records.tofile(file)
            if not args.geometry_output:
                pink = (rgb[:, 0] > 220) & (rgb[:, 2] > 220) & (rgb[:, 1] < 80)
                anonymized.append(np.flatnonzero(pink) + offset)
            if offset % 2500000 == 0:
                print(f"Dense export: {offset + len(block):,}/{len(raw):,}", flush=True)
    dense_ids.flush()
    if not args.geometry_output:
        np.savetxt(scans / "pc_aligned_mask.txt", np.concatenate(anonymized), fmt="%d")
    del raw
    dense = PlyData.read(str(scans / "pc_aligned.ply"))["vertex"]
    for obj in objects:
        selected = dense.data[dense_ids == obj["id"]]
        # Dense nearest-neighbor propagation can extend a few centimeters past
        # the working samples. Expand the frame without changing its rotation.
        obj["obb"] = expand_obb_to_points(
            obj["obb"], np.column_stack([selected[axis] for axis in "xyz"])
        )
        obj["obb_point_scope"] = "assigned working and dense points"
        name = (
            f"{obj['id']:04d}_"
            + re.sub(r"[^a-zA-Z0-9_-]+", "_", obj["label"])[:64]
            + ".ply"
        )
        if args.geometry_output != "bounds":
            PlyData([PlyElement.describe(selected, "vertex")], text=False).write(
                str(instance_dir / name)
            )
        obj.update(
            dense_point_count=int(counts[obj["id"]]), point_cloud="instances/" + name
        )
    print(
        "Dense instance point clouds exported; preparing the scene mesh...",
        flush=True,
    )

    frames = json.loads((args.rgbd_dir / "frames.json").read_text())
    mp, mc, mn, faces = scene_mesh_arrays(
        points, colors, frames, existing_mesh=args.reuse_mesh
    )
    distance, nearest = tree.query(mp, workers=4, distance_upper_bound=0.04)
    mesh_ids = np.zeros(len(mp), dtype=np.uint32)
    valid = nearest < len(points)
    mesh_ids[valid] = instance_ids[nearest[valid]]
    # Preserve tiny observed instances if mesh simplification removed their
    # surfaces: these additional measured vertices have no fabricated faces.
    for obj in objects:
        if np.count_nonzero(mesh_ids == obj["id"]) >= 3:
            continue
        ids = np.flatnonzero(instance_ids == obj["id"])
        ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), 50), dtype=int)]
        mp = np.vstack([mp, points[ids]])
        mc = np.vstack([mc, colors[ids]])
        mn = np.vstack([mn, np.zeros((len(ids), 3))])
        mesh_ids = np.r_[mesh_ids, np.full(len(ids), obj["id"], dtype=np.uint32)]
    face_records = np.empty(len(faces), dtype=[("vertex_indices", "<i4", (3,))])
    face_records["vertex_indices"] = faces
    face_element = PlyElement.describe(face_records, "face")
    base_vertices = colored_records(mp, mc, mn)
    PlyData(
        [PlyElement.describe(base_vertices, "vertex"), face_element], text=False
    ).write(str(scans / "mesh_aligned_0.05.ply"))
    if args.geometry_output != "bounds":
        np.save(scans / "surface_instance_ids.npy", mesh_ids)
    if not args.geometry_output:
        semantic_vertices = colored_records(mp, mc, mn, semantic_lookup[mesh_ids], mesh_ids)
        PlyData(
            [PlyElement.describe(semantic_vertices, "vertex"), face_element], text=False
        ).write(str(scans / "mesh_aligned_0.05_semantic.ply"))
        np.savetxt(
            scans / "mesh_aligned_0.05_mask.txt",
            np.flatnonzero((mc[:, 0] > 220) & (mc[:, 2] > 220) & (mc[:, 1] < 80)),
            fmt="%d",
        )
        save_json(
            scans / "segments.json",
            {"sceneId": args.scene_id, "segIndices": mesh_ids.tolist()},
        )
    groups = []
    for index, obj in enumerate(objects):
        obj["obb"] = expand_obb_to_points(obj["obb"], mp[mesh_ids == obj["id"]])
        obj["obb_point_scope"] = "assigned working, dense and mesh points"
        groups.append(
            {
                "id": obj["id"],
                "objectId": obj["id"],
                "label": obj["label"],
                "segments": [obj["id"]],
                "obb": obj["obb"],
                "dominantNormal": obj["obb"]["normalizedAxes"][6:9],
                "partId": obj["id"],
                "index": index,
            }
        )
        obj["mesh_vertex_count"] = int(np.count_nonzero(mesh_ids == obj["id"]))
    if not args.geometry_output:
        save_json(
            scans / "segments_anno.json",
            {
                "sceneId": args.scene_id,
                "appId": "boxer-sam3-auto",
                "annId": 1,
                "segGroups": groups,
                "annotation_source": "automatic SAM3 masks; not human ground truth",
            },
        )
        export_cameras(args.rgbd_dir, args.source_scene, scene)
        (dataset / "metadata").mkdir(exist_ok=True)
        (dataset / "split").mkdir(exist_ok=True)
        for name in ("semantic_classes.txt", "instance_classes.txt"):
            (dataset / "metadata" / name).write_text("\n".join(labels) + "\n")
        save_json(dataset / "metadata/scene_types.json", {args.scene_id: "office"})
        (dataset / "split/nvs_sem_train.txt").write_text(args.scene_id + "\n")
        (dataset / "split/nvs_sem_val.txt").write_text("")
    metadata.update(
        dense_point_count=len(dense),
        dense_assigned_points=int(counts[1:].sum()),
        dense_unassigned_points=int(counts[0]),
        mesh_vertices=len(mp),
        mesh_triangles=len(faces),
        dataset=str(dataset.resolve()),
        scene_id=args.scene_id,
        semantic_classes=labels,
        objects=objects,
    )
    save_json(scene / "instance_manifest.json", metadata)
    save_json(args.run / "instances.json", metadata)
    if args.geometry_output:
        return
    provenance = {
        "source_point_cloud": str(args.original_point_cloud.resolve()),
        "registration": json.loads(args.registration.read_text()),
        "camera_manifest_sha256": hashlib.sha256(
            (args.rgbd_dir / "frames.json").read_bytes()
        ).hexdigest(),
        "original_images_and_camera_poses_unchanged": True,
        "bounding_boxes": {
            "orientation": metadata.get("bbox_orientation", "pca"),
            "extent_source": "assigned working, dense and mesh points",
            "fused_boxes_source": metadata.get("fused_boxes_source"),
            "fused_boxes_sha256": metadata.get("fused_boxes_sha256"),
        },
        "mesh_method": (
            f"Reused geometry: {args.reuse_mesh}"
            if args.reuse_mesh
            else "Poisson depth 9 from 2 cm samples; density trim; quadric decimation"
        ),
        "dense_label_method": (
            "nearest 1 cm working point within 2.5 cm; "
            "unsupported points remain unassigned"
        ),
        "segment_id_zero": "unassigned",
        "semantic_label_minus_100": "unlabeled",
        "semantic_class_table": (
            "custom predicted labels, not official ScanNet++ benchmark class IDs"
        ),
        "available_modalities": ["scans", "undistorted_dslr"],
    }
    save_json(scene / "provenance.json", provenance)
    (dataset / "README.md").write_text(
        """# SAM3 instance segmentation in ScanNet++ structure

This is an automatically annotated DSLR/scans subset, not human ground truth.
The semantic class table contains predicted open-vocabulary labels.

- `data/<scene>/scans/pc_aligned.ply`: all original points, transformed into
  the original camera world. `label=-100`, `instance_id=-1` mean unassigned.
- `scans/pc_instance_ids.npy`: dense IDs in source order; 0 means unassigned.
- `scans/mesh_aligned_0.05*.ply`: reconstructed and simplified mesh. Its name
  follows ScanNet++ conventions and does not imply original scanner geometry.
  Tiny measured instances may include isolated vertices.
- `scans/segments.json`: one segment ID per reconstructed mesh vertex.
- `scans/segments_anno.json`: groups, categories and upright boxes.
- `instances/*.ply`: individual dense instance point clouds.
- `dslr/resized_undistorted_images/`: all calibrated images, without re-encoding.
- `dslr/colmap/`: PINHOLE intrinsics and original poses, without feature tracks.
- `dslr/nerfstudio/transforms_undistorted.json`: OpenGL camera-axis poses.
- `metadata/`, `split/`: custom categories and preserved image train/test split.

iPhone, panorama and laser-scanner poses are not synthesized.
See `provenance.json` and `instance_manifest.json` for processing details.
"""
    )
    print(
        json.dumps(
            {
                key: metadata[key]
                for key in (
                    "instance_count",
                    "dense_point_count",
                    "dense_assigned_points",
                    "dense_unassigned_points",
                    "mesh_vertices",
                    "mesh_triangles",
                    "dataset",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

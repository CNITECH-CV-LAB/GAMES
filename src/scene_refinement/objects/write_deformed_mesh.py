"""Read and update native static GLB geometry, preserving topology, UVs and embedded textures."""

import copy
import hashlib
import json
import struct
from pathlib import Path

import numpy as np


class TexturedMesh:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        if len(raw) < 28 or struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
            raise ValueError("Expected a complete GLB 2.0 file")
        size, kind = struct.unpack_from("<II", raw, 12)
        if kind != 0x4E4F534A:
            raise ValueError("Missing JSON chunk")
        self.document = json.loads(raw[20 : 20 + size])
        offset = 20 + size
        length, kind = struct.unpack_from("<II", raw, offset)
        if kind != 0x004E4942 or offset + 8 + length != len(raw):
            raise ValueError("Expected one JSON and one BIN chunk")
        self.binary = bytes(raw[offset + 8 :])
        doc = self.document
        if doc.get("animations") or doc.get("skins") or doc.get("extensionsRequired"):
            raise ValueError("Animations, skins or required extensions are unsupported")
        if len(doc.get("buffers", [])) != 1 or "uri" in doc["buffers"][0]:
            raise ValueError("Expected one embedded buffer")
        if any("uri" in image for image in doc.get("images", [])):
            raise ValueError("Expected embedded textures")
        mesh_ids = []
        for node in doc.get("nodes", []):
            if any(
                key in node
                for key in ("matrix", "translation", "rotation", "scale", "skin", "weights")
            ):
                raise ValueError("Node transforms require explicit normalization")
            if "mesh" in node:
                mesh_ids.append(node["mesh"])
        if sorted(mesh_ids) != list(range(len(doc.get("meshes", [])))):
            raise ValueError("Instanced or unreferenced meshes are unsupported")
        self.primitives = []
        positions_seen = set()
        for mesh in doc.get("meshes", []):
            for primitive in mesh["primitives"]:
                if (
                    primitive.get("mode", 4) != 4
                    or primitive.get("targets")
                    or primitive.get("extensions")
                ):
                    raise ValueError("Expected static triangle primitives")
                attributes = primitive["attributes"]
                index = attributes["POSITION"]
                if index in positions_seen:
                    raise ValueError("Shared POSITION accessors are unsupported")
                positions_seen.add(index)
                vertices = self.array(index)
                if (
                    vertices.ndim != 2
                    or vertices.shape[1] != 3
                    or vertices.dtype != np.dtype("<f4")
                ):
                    raise ValueError("POSITION must be float32 VEC3")
                if not np.isfinite(vertices).all():
                    raise ValueError("Non-finite vertex coordinates")
                indices = (
                    self.array(primitive["indices"]).reshape(-1)
                    if "indices" in primitive
                    else np.arange(len(vertices))
                )
                if (
                    indices.dtype.kind not in "iu"
                    or len(indices) % 3
                    or np.any(indices >= len(vertices))
                    or np.any(indices < 0)
                ):
                    raise ValueError("Invalid triangle indices")
                faces = indices.reshape(-1, 3).astype(np.int64)
                self.primitives.append((attributes, vertices.astype(float), faces))
        if not self.primitives:
            raise ValueError("No triangle meshes")
        all_vertices = np.concatenate([item[1] for item in self.primitives])
        self.center = (all_vertices.min(0) + all_vertices.max(0)) / 2
        self.scale = float(np.ptp(all_vertices, axis=0).max())
        if self.scale <= 0:
            raise ValueError("Zero-size model")

    def array(self, index, binary=None):
        accessor = self.document["accessors"][index]
        if "sparse" in accessor or accessor.get("normalized"):
            raise ValueError("Sparse or normalized accessors are unsupported")
        view = self.document["bufferViews"][accessor["bufferView"]]
        if view.get("buffer", 0) != 0 or view.get("extensions"):
            raise ValueError("External or compressed buffer views are unsupported")
        dtype = np.dtype(
            {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]]
        )
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        stride = view.get("byteStride", width * dtype.itemsize)
        count = accessor["count"]
        end = start + max(count - 1, 0) * stride + width * dtype.itemsize
        if (
            count <= 0
            or stride < width * dtype.itemsize
            or end > view.get("byteOffset", 0) + view["byteLength"]
        ):
            raise ValueError("Accessor bounds or stride invalid")
        return np.ndarray(
            (count, width),
            dtype=dtype,
            buffer=self.binary if binary is None else binary,
            offset=start,
            strides=(stride, dtype.itemsize),
        )


def measure_deformation(before, after, faces, jacobian):
    old = before[faces]
    new = after[faces]
    edges = old[:, 1:] - old[:, :1]
    changed = new[:, 1:] - new[:, :1]
    normal = np.cross(edges[:, 0], edges[:, 1])
    area = np.linalg.norm(normal, axis=1)
    length = np.linalg.norm(edges[:, 0], axis=1)
    valid = (area > 1e-12) & (length > 1e-10)
    if not valid.any():
        raise ValueError("No nondegenerate triangles")
    basis_x = edges[valid, 0] / length[valid, None]
    basis_y = np.cross(normal[valid] / area[valid, None], basis_x)
    basis = np.stack((basis_x, basis_y), axis=2)
    local = np.einsum("nki,nkj->nij", basis, edges[valid].transpose(0, 2, 1))
    gradient = changed[valid].transpose(0, 2, 1) @ np.linalg.inv(local)
    stretches = np.linalg.svd(gradient, compute_uv=False)
    new_normal = np.cross(changed[:, 0], changed[:, 1])
    new_area = np.linalg.norm(new_normal, axis=1)
    cosine = np.sum(normal[valid] * new_normal[valid], axis=1) / np.maximum(
        area[valid] * new_area[valid], 1e-30
    )
    old_edges = np.concatenate(
        [old[:, 1] - old[:, 0], old[:, 2] - old[:, 1], old[:, 0] - old[:, 2]]
    )
    new_edges = np.concatenate(
        [new[:, 1] - new[:, 0], new[:, 2] - new[:, 1], new[:, 0] - new[:, 2]]
    )
    lengths = np.linalg.norm(old_edges, axis=1)
    edge_valid = lengths > 1e-10
    ratios = np.linalg.norm(new_edges[edge_valid], axis=1) / lengths[edge_valid]
    return {
        "stretch_min": float(stretches.min()),
        "stretch_max": float(stretches.max()),
        "edge_ratio_min": float(ratios.min()),
        "edge_ratio_max": float(ratios.max()),
        "normal_cosine_min": float(cosine.min()),
        "jacobian_det_min": float(np.linalg.det(jacobian).min()),
        "source_degenerate_faces": int((~valid).sum()),
        "new_degenerate_faces": int((new_area[valid] <= 1e-12).sum()),
        "max_displacement": float(np.linalg.norm(after - before, axis=1).max()),
    }


def write_geometry_candidate(mesh, candidates, destination):
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Refusing to overwrite a mesh")
    if len(candidates) != len(mesh.primitives):
        raise ValueError("Candidate primitive count mismatch")
    data = bytearray(mesh.binary)
    document = copy.deepcopy(mesh.document)
    allowed = np.zeros(len(data), dtype=bool)
    for (attributes, original, _), (vertices, jacobian) in zip(mesh.primitives, candidates):
        if (
            vertices.shape != original.shape
            or jacobian.shape != (len(vertices), 3, 3)
            or not np.isfinite(jacobian).all()
        ):
            raise ValueError("Invalid candidate vertices or Jacobian")
        updates = {"POSITION": vertices}
        if "NORMAL" in attributes:
            normals = mesh.array(attributes["NORMAL"]).astype(float)
            if normals.shape != vertices.shape:
                raise ValueError("Invalid NORMAL attribute dimensions")
            normals = np.linalg.solve(jacobian.transpose(0, 2, 1), normals[..., None])[..., 0]
            updates["NORMAL"] = normals / np.maximum(
                np.linalg.norm(normals, axis=1, keepdims=True), 1e-30
            )
        if "TANGENT" in attributes:
            tangents = mesh.array(attributes["TANGENT"]).astype(float).copy()
            directions = np.einsum("nij,nj->ni", jacobian, tangents[:, :3])
            if "NORMAL" in updates:
                directions -= (directions * updates["NORMAL"]).sum(1)[:, None] * updates["NORMAL"]
            tangents[:, :3] = directions / np.maximum(
                np.linalg.norm(directions, axis=1, keepdims=True), 1e-30
            )
            updates["TANGENT"] = tangents
        for name, values in updates.items():
            index = attributes[name]
            target = mesh.array(index, data)
            if target.dtype != np.dtype("<f4") or not np.isfinite(values).all():
                raise ValueError("Expected finite float32 geometry attributes")
            target[:] = values
            accessor = document["accessors"][index]
            accessor["min"] = target.min(0).tolist()
            accessor["max"] = target.max(0).tolist()
            view = document["bufferViews"][accessor["bufferView"]]
            start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            byte_indices = (
                start
                + np.arange(len(target))[:, None] * target.strides[0]
                + np.arange(target.shape[1] * 4)
            )
            allowed[byte_indices] = True
    edited = {
        a[k] for a, _, _ in mesh.primitives for k in ("POSITION", "NORMAL", "TANGENT") if k in a
    }
    for index in range(len(document["accessors"])):
        if index not in edited and not np.array_equal(mesh.array(index), mesh.array(index, data)):
            raise ValueError("Non-geometric accessor changed")
    for image in document.get("images", []):
        view = document["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        if (
            data[start : start + view["byteLength"]]
            != mesh.binary[start : start + view["byteLength"]]
        ):
            raise ValueError("Texture bytes changed")
    changed_bytes = np.frombuffer(data, dtype="u1") != np.frombuffer(mesh.binary, dtype="u1")
    if np.any(changed_bytes & ~allowed):
        raise ValueError("Binary data outside geometry attributes changed")
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    raw = struct.pack("<4sII", b"glTF", 2, 28 + len(encoded) + len(data))
    raw += struct.pack("<II", len(encoded), 0x4E4F534A) + encoded
    raw += struct.pack("<II", len(data), 0x004E4942) + data
    destination.write_bytes(raw)
    try:
        restored = TexturedMesh(destination)
        if restored.binary != bytes(data) or restored.document != document:
            raise ValueError("GLB readback mismatch")
    except Exception:
        destination.unlink()
        raise
    return {
        "texture_bytes_preserved": True,
        "topology_uv_materials_preserved": True,
        "candidate_sha256": hashlib.sha256(raw).hexdigest(),
        "candidate": str(destination),
    }

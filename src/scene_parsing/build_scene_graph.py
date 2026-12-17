"""Extract room structure and verify geometric support and attachment proposals against observations."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable

import numpy as np
from shapely.geometry import LineString, mapping
from shapely.ops import polygonize, unary_union

from agent.run_visual_session import response, run_codex
from utils.load_model_config import spatiallm_environment
from utils.store_artifacts import file_sha256

SPATIALLM_REVISION = "8913c44d84a450c53e9340b13317f8cf7144a738"


MODEL_REVISION = "b3ae9ad7a8689bc130a242c7f922a8cc290c1b59"


def read_layout(path):
    walls, openings = {}, []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            node = ast.parse(line).body[0]
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                raise ValueError("expected entity assignment")
            call = node.value
            kind = call.func.id
            if kind == "Bbox":
                continue
            if kind not in ("Wall", "Door", "Window") or call.keywords:
                raise ValueError("unsupported entity")
            label = node.targets[0].id
            values = (
                [ast.literal_eval(x) for x in call.args]
                if kind == "Wall"
                else [call.args[0].id, *[ast.literal_eval(x) for x in call.args[1:]]]
            )
            expected = 8 if kind == "Wall" else 6
            if (
                len(values) != expected
                or not np.isfinite(values if kind == "Wall" else values[1:]).all()
            ):
                raise ValueError("invalid numeric parameters")
            if kind == "Wall":
                if label in walls:
                    raise ValueError("duplicate wall")
                walls[label] = dict(
                    id="Wall" + str(int(label.split("_")[1])),
                    start=values[:2],
                    end=values[3:5],
                    bottom_z=values[2],
                    end_z=values[5],
                    height=values[6],
                    thickness=values[7],
                )
            else:
                openings.append(
                    dict(
                        id=label,
                        kind=kind.lower(),
                        wall=values[0],
                        center=values[1:4],
                        width=values[4],
                        height=values[5],
                    )
                )
        except (ValueError, TypeError, SyntaxError, AttributeError, IndexError) as exc:
            raise ValueError(f"{path}:{number}: invalid SpatialLM entity: {exc}") from exc
    if not walls:
        raise ValueError("No walls found; use the metric layout.txt saved by inference.py")
    for opening in openings:
        if opening["wall"] not in walls or min(opening["width"], opening["height"]) <= 0:
            raise ValueError(f"Invalid opening: {opening['id']}")
    return walls, openings


def floor_outline(walls, tolerance):
    # Snap only nearby endpoints, then node all intersections before polygonizing.
    endpoints = np.array([w[key] for w in walls.values() for key in ("start", "end")], float)
    parents = list(range(len(endpoints)))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    for i in range(len(endpoints)):
        for j in range(i):
            if np.linalg.norm(endpoints[i] - endpoints[j]) <= tolerance:
                parents[root(i)] = root(j)
    snapped = np.array(
        [
            endpoints[[j for j in range(len(endpoints)) if root(j) == root(i)]].mean(0)
            for i in range(len(endpoints))
        ]
    )
    lines = [LineString(snapped[i : i + 2]) for i in range(0, len(snapped), 2)]
    cells = list(polygonize(unary_union(lines)))
    if not cells:
        raise ValueError(
            "Wall lines do not enclose a floor. Repair the layout or provide --floor-outline JSON."
        )
    floor = unary_union(cells)
    # Reject dangling walls rather than quietly exporting a partial floor.
    for line in lines:
        if line.difference(floor.buffer(max(tolerance, 1e-6))).length > 1e-5:
            raise ValueError(
                "Some wall lines lie outside closed floor regions; repair layout or use --floor-outline."
            )
    return floor


class RoomStructureExtractor:
    """Run the upstream model in its own environment and parse its metric Z-up layout."""

    @staticmethod
    def parse(layout: Path) -> dict:
        walls, openings = read_layout(layout)
        floor = floor_outline(walls, 0.05)
        bottom = min(w["bottom_z"] for w in walls.values())
        for key, wall in walls.items():
            a, b = np.array(wall["start"]), np.array(wall["end"])
            length = np.linalg.norm(b - a)
            if (
                length <= 1e-6
                or wall["height"] <= 0
                or abs(wall["end_z"] - wall["bottom_z"]) > 1e-4
            ):
                raise ValueError(f"Invalid wall geometry: {key}")
            wall["base_z"] = wall["bottom_z"]
        accepted_openings = []
        for opening in openings:
            wall = walls[opening["wall"]]
            a, b = np.array(wall["start"]), np.array(wall["end"])
            length = np.linalg.norm(b - a)
            along = (b - a) / length
            pos = np.array(opening["center"])
            offset = float((pos[:2] - a) @ along)
            sill = pos[2] - opening["height"] / 2 - wall["base_z"]
            overrun = max(
                abs((pos[:2] - a) @ np.array([-along[1], along[0]])),
                opening["width"] / 2 - offset,
                offset + opening["width"] / 2 - length,
                -sill,
                sill + opening["height"] - wall["height"],
            )
            # Allow for roundoff when a projected edge is exactly 5 cm outside.
            if overrun > 0.05 + 1e-9:
                if opening["kind"] == "window":
                    logging.getLogger(__name__).warning(
                        "Skipping %s: exceeds %s by %.9g m (limit 0.05 m)",
                        opening["id"],
                        opening["wall"],
                        overrun,
                    )
                    continue
                raise ValueError(f"Opening exceeds its host wall: {opening['id']}")
            opening["host"] = wall["id"]
            opening["projected_center"] = [*(a + along * offset).tolist(), float(pos[2])]
            accepted_openings.append(opening)
        return {
            "units": "m",
            "up_axis": "Z",
            "floor_z": bottom,
            "ceiling_z": bottom + max(w["height"] for w in walls.values()),
            "floor": mapping(floor),
            "shell_thickness": 0.001,
            "walls": {w["id"]: w for w in walls.values()},
            "openings": accepted_openings,
        }

    def predict(self, mesh: Path, source: Path, python: Path, weights: Path, output: Path) -> dict:
        """Validate source, then run the official arch/seed-42 entry point on colored surface vertices."""
        source, python = source.resolve(), python.absolute()
        model_digest = file_sha256(weights / "model.safetensors")
        if model_digest != "ed2e1ca161d9ca51342bdee27e801ff7aac4f6ef4b2585f530b7ba657ed8a827":
            raise ValueError(f"Expected SpatialLM1.1-Qwen-0.5B weights at {MODEL_REVISION}")
        if source_digest(source) != SOURCE_DIGEST:
            raise ValueError(f"SpatialLM inference sources differ from {SPATIALLM_REVISION}")
        subprocess.run(
            [
                str(python),
                "-c",
                "import numpy as n; import cumm.tensorview as t; import torch; "
                "assert n.__version__.startswith('1.26.') and torch.cuda.is_available(); t.from_numpy(n.zeros(1,n.int32))",
            ],
            check=True,
        )
        with TemporaryDirectory(dir=output) as work:
            layout = Path(work) / "layout.txt"
            cmd = [
                str(python),
                str(source / "inference.py"),
                "--point_cloud",
                str(mesh.resolve()),
                "--output",
                str(layout),
                "--model_path",
                str(weights.resolve()),
                "--detect_type",
                "arch",
                "--seed",
                "42",
            ]
            log = output / "spatiallm.log"
            with log.open("w") as stream:
                status = subprocess.run(
                    cmd, cwd=source, env=spatiallm_environment(python),
                    stdout=stream, stderr=subprocess.STDOUT,
                )
            if status.returncode:
                raise RuntimeError(f"SpatialLM failed; inspect {log}")
            room = self.parse(layout)
            room["inference"] = {
                "revision": SPATIALLM_REVISION,
                "model_sha256": model_digest,
                "model_revision": MODEL_REVISION,
                "seed": 42,
                "detect_type": "arch",
            }
            layout.replace(output / "layout.txt")
            log.unlink()
            return room


def source_digest(root: Path) -> str:
    paths = [root / "inference.py", *sorted((root / "spatiallm").rglob("*.py"))]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


SOURCE_DIGEST = "8d20a342b4be1b900385cf257c8d85323e7a6d0faba1b18b733346b7be4d33a6"


def floor_height_at(shell: dict[str, Any], x: float, y: float) -> float:
    """Floor height in Z-up coordinates; old constant-height shells remain supported."""
    plane = shell.get("floor_plane")
    if plane:
        a, b, c = plane["coefficients"]
        return float(a * x + b * y + c)
    return float(shell.get("floor_z", 0.0))


def wall_frame(wall: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(start, along-unit, outward-normal-unit, length) for one SHELL wall."""
    start = np.asarray(wall["start"], dtype=float)
    end = np.asarray(wall["end"], dtype=float)
    delta = end - start
    length = float(np.linalg.norm(delta))
    along = delta / length if length > 1e-9 else np.array([1.0, 0.0])
    normal = np.array([along[1], -along[0]])
    return start, along, normal, length


def build_scene_graph(
    shell,
    *,
    scene_id,
    source_entries=(),
    references=None,
    point_clouds=None,
    point_positions=None,
    diagnostics=None,
    confirmed_relations=(),
):
    objects = shell["objects"]
    source_ids = {entry["object_type"]: entry.get("source_instance_id") for entry in source_entries}
    nodes = {}
    identities = [(oid, "wall", "wall") for oid in shell["walls"]]
    identities += [("Floor0", "floor", "floor"), ("Ceiling0", "ceiling", "ceiling")]
    identities += [(oid, "object", obj.get("category", "object")) for oid, obj in objects.items()]
    for oid, kind, category in identities:
        nodes[oid] = {
            "id": oid,
            "type": kind,
            "category": category,
            "level": None if kind == "object" else 1,
            "parent_id": None,
            "relation": None,
            "children": [],
        }
        if kind == "object":
            nodes[oid].update(
                source_instance_id=source_ids.get(oid),
                references=(references or {}).get(oid, {}),
                point_cloud=(point_clouds or {}).get(oid),
            )
    parents = infer_point_cloud_parents(
        shell, point_positions or {}, diagnostics if diagnostics is not None else {}
    )
    confirmed_children = set()
    for confirmation in confirmed_relations:
        if not isinstance(confirmation, dict):
            raise ValueError("Confirmed scene graph relation must be an object")
        child, parent, relation = (confirmation.get(key) for key in ("child", "parent", "relation"))
        if (
            not isinstance(child, str)
            or not isinstance(parent, str)
            or child not in objects
            or parent not in nodes
            or child == parent
        ):
            raise ValueError(f"Invalid confirmed scene graph IDs: {parent} -> {child}")
        if child in confirmed_children or relation not in ("supported", "attached"):
            raise ValueError(f"Duplicate child or invalid confirmed relation: {child}")
        if (
            source_ids.get(child) is None
            or "source_instance_id" not in confirmation
            or confirmation["source_instance_id"] != source_ids.get(child)
        ):
            raise ValueError(f"Confirmed scene graph GT ID mismatch: {child}")
        if not isinstance(confirmation.get("reason"), str) or not confirmation["reason"].strip():
            raise ValueError(f"Confirmed scene graph relation needs a reason: {child}")
        confirmed_children.add(child)
        parents[child] = (parent, relation)
    unresolved = []
    edges = []
    unrooted_by_cycle = set()
    completed = {oid for oid, node in nodes.items() if node["level"] == 1}
    for start in sorted(nodes):
        # Resolve each chain from its known ancestor back to the starting node.
        chain = []
        visiting = set()
        oid = start
        while oid not in completed:
            if oid in visiting:
                # A geometric fallback can point back to a visually confirmed descendant.
                cycle = chain[chain.index(oid) :]
                inferred = set(cycle) - confirmed_children
                if not inferred:
                    raise ValueError(f"Cycle in confirmed scene graph relations: {cycle}")
                cut = min(inferred)
                del parents[cut]
                unrooted_by_cycle.add(cut)
                chain = chain[: chain.index(cut) + 1]
                break
            chain.append(oid)
            visiting.add(oid)
            if oid not in parents:
                break
            oid = parents[oid][0]
        for oid in reversed(chain):
            if oid not in parents:
                reason = (
                    "cyclic_geometric_parent" if oid in unrooted_by_cycle else "no_geometric_parent"
                )
                unresolved.append({"id": oid, "reason": reason})
            else:
                parent, relation = parents[oid]
                level = nodes[parent]["level"]
                if level is None:
                    unresolved.append({"id": oid, "reason": "unresolved_parent_chain"})
                    if parent in unrooted_by_cycle:
                        unrooted_by_cycle.add(oid)
                if level is not None or (oid in confirmed_children and oid in unrooted_by_cycle):
                    nodes[oid].update(parent_id=parent, relation=relation)
                    if level is not None:
                        nodes[oid]["level"] = level + 1
                    nodes[parent]["children"].append(oid)
                    edges.append({"parent": parent, "child": oid, "relation": relation})
            completed.add(oid)
    for oid in confirmed_children:
        if nodes[oid]["parent_id"] is None:
            raise ValueError(f"Confirmed scene graph parent is unresolved: {oid}")
    levels = {}
    for node in nodes.values():
        if node["level"] is not None:
            levels.setdefault(str(node["level"]), []).append(node["id"])
        node["children"].sort()
    return {
        "schema_version": 2,
        "scene_id": scene_id,
        "roots": sorted(n["id"] for n in nodes.values() if n["level"] == 1),
        "levels": levels,
        "nodes": list(nodes.values()),
        "edges": edges,
        "unresolved": unresolved,
    }


def sample_point_cloud_surfaces(points):
    from scipy.spatial import cKDTree

    cells = np.floor(points / 0.015).astype(np.int64)
    _, unique = np.unique(cells, axis=0, return_index=True)
    surface = points[np.sort(unique)]
    if len(surface) < 3:
        return surface, surface[:0]
    tree = cKDTree(surface)
    distances, indices = tree.query(surface, k=min(32, len(surface)))
    neighbours = surface[indices]
    weights = (
        (distances <= 0.08) & (np.abs(neighbours[:, :, 2] - surface[:, None, 2]) <= 0.012)
    ).astype(float)
    counts = weights.sum(axis=1)
    centres = (neighbours * weights[:, :, None]).sum(axis=1) / counts[:, None]
    offsets = (neighbours - centres[:, None]) * weights[:, :, None]
    covariance = np.einsum("nki,nkj->nij", offsets, offsets) / counts[:, None, None]
    values, vectors = np.linalg.eigh(covariance)
    planar = (counts >= 3) & (values[:, 1] > 1e-6) & (values[:, 0] <= 0.15 * values.sum(axis=1))
    horizontal = planar & (np.abs(vectors[:, 2, 0]) >= 0.7)
    return surface, surface[horizontal]


def point_cloud_lower_surface(points):
    ordered = points[np.argsort(points[:, 2], kind="stable")]
    _, first = np.unique(
        np.floor(ordered[:, :2] / 0.03).astype(np.int64), axis=0, return_index=True
    )
    return ordered[first]


def infer_point_cloud_parents(shell, point_positions, diagnostics):
    from scipy.spatial import cKDTree

    objects = shell["objects"]
    if set(point_positions) != set(objects):
        raise ValueError(
            "Scene graph requires segmented world point clouds for every reconstruction target"
        )
    clouds, horizontal, lower, trees, support_trees = {}, {}, {}, {}, {}
    for oid, raw in sorted(point_positions.items()):
        points = np.asarray(raw, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not len(points)
            or not np.isfinite(points).all()
        ):
            raise ValueError(f"Invalid segmented world point cloud for {oid}")
        clouds[oid], horizontal[oid] = sample_point_cloud_surfaces(points)
        lower[oid] = point_cloud_lower_surface(clouds[oid])
        trees[oid] = cKDTree(clouds[oid])
        if len(horizontal[oid]):
            support_trees[oid] = cKDTree(horizontal[oid])
        diagnostics[oid] = {
            "source_points": len(points),
            "sampled_points": len(clouds[oid]),
            "lower_surface_points": len(lower[oid]),
            "horizontal_surface_points": len(horizontal[oid]),
            "candidates": [],
        }
    parents = {}
    for oid, obj in sorted(objects.items()):
        points, bottom = clouds[oid], lower[oid]
        supported, mounted = [], []
        floor_z = np.array([floor_height_at(shell, x, y) for x, y in bottom[:, :2]])
        floor_gap = bottom[:, 2] - floor_z
        lowest_index = min(2, len(floor_gap) - 1)
        lowest_contact = np.partition(floor_gap, lowest_index)[lowest_index]
        floor_band = floor_gap[floor_gap <= lowest_contact + 0.03]
        floor_fraction = float(np.mean(np.abs(floor_band) <= SUPPORT_TOL))
        diagnostics[oid]["floor_candidate_points"] = len(floor_band)
        diagnostics[oid]["floor_contact_fraction"] = floor_fraction
        for parent, tree in support_trees.items():
            if parent == oid or np.min(clouds[parent][:, 2]) >= np.min(points[:, 2]) - 0.01:
                continue
            distance, index = tree.query(
                bottom, k=min(16, len(horizontal[parent])), distance_upper_bound=0.10
            )
            distance, index = (
                np.asarray(distance).reshape(len(bottom), -1),
                np.asarray(index).reshape(len(bottom), -1),
            )
            valid = np.isfinite(distance)
            neighbours = horizontal[parent][np.minimum(index, len(horizontal[parent]) - 1)]
            delta = bottom[:, None] - neighbours
            contact = (
                valid
                & (np.linalg.norm(delta[:, :, :2], axis=2) <= 0.06)
                & (delta[:, :, 2] >= -0.02)
                & (delta[:, :, 2] <= SUPPORT_TOL)
            )
            hits = np.any(contact, axis=1)
            fraction = float(np.mean(hits))
            if not fraction:
                continue
            gap = float(
                np.median(np.min(np.where(contact, np.abs(delta[:, :, 2]), np.inf), axis=1)[hits])
            )
            diagnostics[oid]["candidates"].append(
                {"parent": parent, "relation": "supported", "fraction": fraction, "gap_m": gap}
            )
            if fraction >= SUPPORT_OVERLAP and hits.sum() >= 3:
                supported.append((-fraction, gap, parent))
        if in_category(obj.get("category", ""), ATTACHED_CATEGORIES):
            spread = np.linalg.norm(np.std(points, axis=0))
            for parent, tree in trees.items():
                if parent == oid or np.linalg.norm(np.std(clouds[parent], axis=0)) <= 1.2 * spread:
                    continue
                distances, _ = tree.query(points, distance_upper_bound=ATTACHMENT_GAP)
                fraction = float(np.mean(np.isfinite(distances)))
                if fraction >= ATTACHMENT_OVERLAP and np.count_nonzero(np.isfinite(distances)) >= 3:
                    gap = float(np.median(distances[np.isfinite(distances)]))
                    mounted.append((gap, -fraction, parent))
                    diagnostics[oid]["candidates"].append(
                        {
                            "parent": parent,
                            "relation": "attached",
                            "fraction": fraction,
                            "gap_m": gap,
                        }
                    )
            for wall_id, wall in shell["walls"].items():
                start, along, normal, length = wall_frame(wall)
                offset = points[:, :2] - start
                distance = np.abs(offset @ normal)
                span = offset @ along
                base = float(wall.get("base_z", shell.get("floor_z", 0)))
                contact = (
                    (distance <= ATTACHMENT_GAP)
                    & (span >= 0)
                    & (span <= length)
                    & (points[:, 2] >= base)
                    & (points[:, 2] <= base + wall["height"])
                )
                fraction = float(np.mean(contact))
                if fraction >= ATTACHMENT_OVERLAP and contact.sum() >= 3:
                    gap = float(np.median(distance[contact]))
                    mounted.append((gap, -fraction, wall_id))
                    diagnostics[oid]["candidates"].append(
                        {
                            "parent": wall_id,
                            "relation": "attached",
                            "fraction": fraction,
                            "gap_m": gap,
                        }
                    )
        if mounted:
            parents[oid] = (min(mounted)[2], "attached")
        elif supported:
            parents[oid] = (min(supported)[2], "supported")
        elif (
            floor_fraction >= SUPPORT_OVERLAP
            and np.count_nonzero(np.abs(floor_band) <= SUPPORT_TOL) >= 3
        ):
            parents[oid] = ("Floor0", "supported")
        elif (
            len(points) >= 3
            and np.mean(np.abs(points[:, 2] - shell.get("ceiling_z", 3)) <= CEILING_TOL)
            >= SUPPORT_OVERLAP
        ):
            parents[oid] = ("Ceiling0", "attached")
        diagnostics[oid]["selected_parent"] = parents.get(oid)
    return parents


WALL_MOUNTED = {
    "television",
    "whiteboard",
    "noticeboard",
    "board",
    "socket",
    "switch",
    "radiator",
    "shelf",
    "panel",
    "sign",
    "poster",
    "sensor",
    "dispenser",
    "access_panel",
    "ac",
    "heater",
    "thermostat",
    "vent",
    "mirror",
    "clock",
    "hook",
}


SUPPORT_TOL = 0.08


SUPPORT_OVERLAP = 0.25


CEILING_TOL = 0.15


def category_tokens(category: str) -> set[str]:
    """The categories a name stands for. ``oven_storage_stove`` is an oven AND a storage AND a stove.

    The box merge fuses a counter run into one object and names it after its members, so a scan
    that has been through it carries categories no table in this package was written against.
    Nothing errors — the lookups simply stop matching, silently, and every category rule the merged
    unit should have been subject to switches off for it.
    """
    return {token for token in (category or "").split("_") if token}


def in_category(category: str, table: Iterable[str]) -> bool:
    """Does this category — compound names included — belong to ``table``?"""
    table = set(table)
    return category in table or bool(category_tokens(category) & table)


ATTACHED_CATEGORIES = WALL_MOUNTED | {"magnet", "magnets", "handle"}


ATTACHMENT_GAP = 0.08


ATTACHMENT_OVERLAP = 0.25


class SceneGraphBuilder:
    """Bind each eligible instance to its segmented surface and original RGB-D evidence."""

    def __init__(self, room, objects, instances_path, evidence, depth_path, output):

        from plyfile import PlyData

        index = json.loads(instances_path.read_text())
        root = instances_path.parent
        self.scene_id = index["scene_id"]
        vertices = PlyData.read(root / index["surface_mesh"])["vertex"]
        labels = np.load(root / index["surface_labels"], allow_pickle=False)
        if labels.dtype != np.uint32 or labels.shape != (len(vertices),):
            raise ValueError("Surface vertex labels and surface mesh disagree")
        xyz = np.column_stack([vertices[k] for k in "xyz"])
        frames = {v["frame_index"]: v for v in json.loads(depth_path.read_text())["frames"]}
        self.output = output
        self.shell = {**room, "objects": {}}
        self.entries = []
        self.points = {}
        self.clouds = {}
        self.references = {}
        for obs in evidence["objects"]:
            i = obs["id"]
            oid = str(i)
            row = objects[oid]
            if row["status"] != "ready":
                continue
            self.shell["objects"][oid] = {"category": obs["label"]}
            self.entries.append({"object_type": oid, "source_instance_id": i})
            self.points[oid] = xyz[labels == i]
            self.clouds[oid] = str(
                root / next(o["point_cloud"] for o in index["objects"] if o["id"] == i)
            )
            self.references[oid] = {
                "reference": str(output / "evidence" / row["reference"]),
                "views": [
                    {
                        "frame_id": v["frame_id"],
                        "rgb": v["rgb"],
                        "bbox": v["bbox"],
                        "depth": str(depth_path.parent / frames[v["frame_id"]]["depth"]),
                    }
                    for v in obs["views"]
                ],
            }

    def relative_paths(self, graph: dict, directory: Path) -> dict:
        """Serialize workspace assets relative to the graph file, preserving external RGB paths."""

        def relative(value):
            path = Path(value)
            return os.path.relpath(path, directory) if path.is_relative_to(self.output) else value

        for node in graph["nodes"]:
            if "point_cloud" in node:
                node["point_cloud"] = relative(node["point_cloud"])
            if node.get("references"):
                refs = node["references"].copy()
                refs["reference"] = relative(refs["reference"])
                refs["views"] = [{**v, "depth": relative(v["depth"])} for v in refs["views"]]
                node["references"] = refs
        return graph

    def build(self, confirmations=()):
        """Build one graph, verifying any adopted direct parents against the complete parent chains."""
        return build_scene_graph(
            self.shell,
            scene_id=self.scene_id,
            source_entries=self.entries,
            references=self.references,
            point_clouds=self.clouds,
            point_positions=self.points,
            confirmed_relations=confirmations,
        )


RELATION_SCHEMA = {
    "type": "object",
    "properties": {
        "object_id": {"type": "string"},
        "decision": {"type": "string", "enum": ["confirm", "unresolved"]},
        "parent_id": {"type": ["string", "null"]},
        "relation": {"type": ["string", "null"], "enum": ["supported", "attached", None]},
        "reason": {"type": "string"},
        "evidence_frames": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["object_id", "decision", "parent_id", "relation", "reason", "evidence_frames"],
    "additionalProperties": False,
}


def validate_decision(context, oid, decision):
    if (
        not isinstance(decision, dict)
        or set(decision) != set(RELATION_SCHEMA["required"])
        or decision["object_id"] != oid
        or decision["decision"] not in ("confirm", "unresolved")
        or not isinstance(decision["reason"], str)
        or not decision["reason"].strip()
    ):
        raise ValueError(f"Invalid visual relationship decision: {oid}")
    frames = decision["evidence_frames"]
    available = {view["frame_id"] for view in context["evidence"][oid]}
    if (
        not isinstance(frames, list)
        or not frames
        or any(type(v) is not int for v in frames)
        or len(frames) != len(set(frames))
        or not set(frames) <= available
    ):
        raise ValueError(f"Decision must cite supplied frames: {oid}")
    parent, relation = decision["parent_id"], decision["relation"]
    if decision["decision"] == "unresolved":
        if parent is not None or relation is not None:
            raise ValueError("Unresolved objects cannot specify a parent")
        return None
    if (
        not isinstance(parent, str)
        or parent not in context["nodes"]
        or parent == oid
        or relation not in ("supported", "attached")
        or parent in ("Floor0", "Ceiling0")
        and relation != ("supported" if parent == "Floor0" else "attached")
        or context["nodes"][parent]["type"] == "wall"
        and relation != "attached"
    ):
        raise ValueError(f"Invalid visual parent or relationship: {oid}")
    return {
        "child": oid,
        "parent": parent,
        "relation": relation,
        "source_instance_id": context["nodes"][oid]["source_instance_id"],
        "reason": decision["reason"],
        "reviewed_by": "vlm",
        "evidence": [v for v in context["evidence"][oid] if v["frame_id"] in frames],
    }


RELATION_PROMPT = """Identify this object's direct physical support or attachment using the supplied full RGB views.
The target boxes locate the instance. A category, nearby box, generated reference or current parent
does not establish contact. Depth paths identify paired observations; no depth or point-cloud
measurements are provided. Use an existing stable node ID. Walls, floor and ceiling are level 1,
and each direct support or attachment edge adds one level. For an object on an
internal shelf, identify the bookshelf as its parent. Proximity to a wall does not imply attachment.
Choose unresolved with null parent_id and relation if the parent is missing, hidden or ambiguous.
Keep the immediate parent at any depth. Cite the supplied frame IDs
and explain the visible contact or uncertainty in English. Clear evidence can correct an existing
parent. Return only the requested JSON. Use only the supplied images; do not read files, modify
the scene, generate images, access the network or delegate.
"""


class SceneGraphReviewer:
    """Review direct parents using the original full-size observations and stable graph IDs."""

    def __init__(self, cli: str, model: str, timeout: int, *, usage=None):
        self.cli, self.model, self.timeout = cli, model, timeout
        self.usage = usage

    def review(self, graph: dict, oid: str, views: list[dict]) -> dict:
        nodes = {n["id"]: n for n in graph["nodes"]}
        context = {"nodes": nodes, "evidence": {oid: views}}
        payload = {
            "object": {
                k: nodes[oid].get(k)
                for k in ("id", "category", "source_instance_id", "level", "parent_id", "relation")
            },
            "evidence": views,
            "existing_nodes": [
                {k: n.get(k) for k in ("id", "type", "category", "level", "parent_id")}
                for n in nodes.values()
            ],
        }
        with TemporaryDirectory(prefix="games-relations-") as work:
            images = [Path(v["rgb"]) for v in views]
            events = run_codex(
                self.cli,
                self.model,
                images[0],
                RELATION_PROMPT + json.dumps(payload),
                Path(work),
                self.timeout,
                schema=RELATION_SCHEMA,
                additional_images=images[1:],
                usage=self.usage,
            )
            decision = response(events)
            validate_decision(context, oid, decision)
            return decision

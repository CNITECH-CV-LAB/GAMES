"""Correct bounded support gaps and overlaps while preserving the editable room and its hierarchy."""

from __future__ import annotations

import ast
import inspect
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
from trimesh.collision import CollisionManager

from utils.store_artifacts import clone_editable_file, file_sha256, publish_directory
from utils.store_artifacts import lock_directory as _lock_run
from utils.store_artifacts import read_json as read
from utils.store_artifacts import write_stage_record as write_json
from viewer.write_candidate_summary import write_contact_summary

from .room.check_scene_contacts import (
    disconnected_findings,
    inspect_contacts,
    load_mesh_bodies,
    validate_graph,
    vertical_contacts,
    wall_penetrations,
    z_up_mesh,
)
from .room.rebuild_room import (
    english_blender_command,
    read_shell,
    room_export_boundary,
    verify_exported_bindings,
)
from .room.save_refinement_checkpoint import ignore_browsing_indexes

LIMIT = 0.05
SEPARATION = 0.0002


def finding_key(row):
    return (
        row["kind"],
        row["id"],
        row.get("with") or row.get("wall") or row.get("opening") or row.get("target") or "",
    )


def counts(report):
    return Counter(finding_key(item) for item in report["findings"])


def check_regression(previous, candidate):
    added = counts(candidate) - counts(previous)
    if added:
        kind, name, peer = min(added)
        return f"Introduces {kind} for {name}" + (f" / {peer}." if peer else ".")
    old = {finding_key(row): row for row in previous["findings"]}
    for row in candidate["findings"]:
        prior = old[finding_key(row)]
        for metric in ("penetration_m", "distance_m", "overlap_m"):
            if row.get(metric, 0) > prior.get(metric, 0) + 0.001:
                return f"Increases {metric} for {row['id']}."
    if {finding_key(row) for row in candidate["diagnostics"]} - {
        finding_key(row) for row in previous["diagnostics"]
    }:
        return "Introduces a room-containment finding."
    return None


def to_glb(delta):
    x, y, z = delta
    return np.array([x, z, -y])


class ContactScene:
    """Hold the closed mesh snapshot and evaluate proposed world translations without rebuilding assets."""

    def __init__(self, glb, layout, graph, assets, shell):
        self.layout = layout
        self.rows = {row["id"]: row for row in layout["objects"]}
        original = validate_graph(graph)
        additions = {entry["id"]: entry for entry in assets.get("completion_assets", [])}
        self.expected = {a.get("maps_to_prim") or a["object"] for a in assets["assets"]}
        if self.expected.intersection(additions) or len(additions) != len(
            assets.get("completion_assets", [])
        ):
            raise ValueError("Duplicate completed asset IDs")

        # A previously unbuilt graph ID can be recovered during completion with a reviewed parent.
        nodes = {key: row for key, row in original.items() if key not in additions}

        def include(name, chain):
            if name in nodes:
                return
            if name in chain or name not in self.rows:
                raise ValueError(f"Invalid completion support chain: {name}")
            row = self.rows[name]
            parent = row.get("rests_on") or row.get("attached_to")
            if parent:
                include(parent, chain | {name})
            level = nodes[parent].get("level") if parent else None
            nodes[name] = dict(
                id=name,
                type="object" if name in additions else "background",
                references=original.get(name, {}).get("references", {}),
                level=(level + 1 if level else None) if parent else 1,
                parent_id=parent,
                relation=("attached" if row.get("attached_to") else "supported")
                if parent
                else None,
            )

        for name, entry in additions.items():
            if name not in self.rows:
                raise ValueError(f"Missing completed layout object: {name}")
            row = self.rows[name]
            if entry["parent_id"] != (row.get("rests_on") or row.get("attached_to")) or row.get(
                "support_part"
            ) != entry.get("support_part"):
                raise ValueError(f"Completion support binding changed: {name}")
            include(name, set())
        self.nodes = validate_graph({"nodes": list(nodes.values())})
        self.expected.update(additions)
        self.shell = shell
        self.meshes, self.parts, self.leaves = load_mesh_bodies(glb, layout)
        self.component_cache = {}
        self.parents = {}
        for identity, row in self.rows.items():
            parent = row.get("rests_on") or row.get("attached_to")
            node = self.nodes.get(identity)
            if node and node.get("type") == "object" and node.get("parent_id") != parent:
                raise ValueError(f"Layout and graph disagree on the parent of {identity}")
            self.parents[identity] = parent
        self.chains = {}
        for name in self.rows:
            chain = []
            parent = self.parents[name]
            while parent is not None:
                if parent in chain or parent == name or parent not in self.parents:
                    raise ValueError(f"Broken contact hierarchy at {name}: {parent}")
                chain.append(parent)
                parent = self.parents[parent]
            self.chains[name] = chain

    def shifted(self, name, mesh, offsets):
        delta = offsets.get(name)
        if delta is None:
            return mesh
        moved = mesh.copy()
        moved.apply_translation(to_glb(delta))
        return moved

    def inspect(self, offsets):
        def components(name, child, support):
            relative = np.asarray(offsets.get(name, [0.0, 0.0, 0.0])) - offsets.get(
                self.parents[name], np.zeros(3)
            )
            key = (name, tuple(relative.round(9)))
            if key not in self.component_cache:
                self.component_cache[key] = disconnected_findings(name, child, support)
            return self.component_cache[key]

        return inspect_contacts(
            {n: self.shifted(n, m, offsets) for n, m in self.meshes.items()},
            {(n, p): self.shifted(n, m, offsets) for (n, p), m in self.parts.items()},
            {n: self.shifted(n, m, offsets) for n, m in self.leaves.items()},
            self.layout,
            self.nodes,
            self.expected,
            self.shell,
            component_check=components,
        )

    def propagate(self, offsets, moves):
        """Apply relative changes through every descendant and cap displacement from the original pose."""
        candidate = dict(offsets)
        for name, chain in self.chains.items():
            delta = sum((moves[n] for n in [name, *chain] if n in moves), start=np.zeros(3))
            if np.any(delta):
                total = offsets.get(name, np.zeros(3)) + delta
                if not np.isfinite(total).all() or np.linalg.norm(total) > LIMIT + 1e-9:
                    return None
                candidate[name] = total
        return candidate

    def propose(self, issue, offsets):
        kind, name, peer = finding_key(issue)
        if name not in self.meshes:
            return None, "No supported rigid translation."
        if kind in {"no_downward_support_contact", "limited_bottom_contact"}:
            row = self.rows[name]
            child = z_up_mesh(self.shifted(name, self.meshes[name], offsets))
            part = row.get("support_part")
            support = self.parts[(peer, part)] if part else self.meshes[peer]
            support = z_up_mesh(self.shifted(peer, support, offsets))
            # Probe the actual supporting surface within the full permitted correction range,
            # including shallow sinks hidden below the normal 5 mm acceptance threshold.
            probe = vertical_contacts(
                child,
                support,
                tolerance=0.005,
                sink_tolerance=LIMIT,
                flexible=issue.get("sampling") == "flexible_underside",
            )
            gap = probe["minimum_gap_m"]
            if gap is None:
                return None, "No finite support surface below the target."
            if gap < 0 and not probe["center_over_contact_hull"]:
                return (
                    None,
                    "The sampled underside does not establish a central bearing surface for lifting.",
                )
            return {name: np.array([0, 0, SEPARATION - gap])}, None
        if kind in {"attachment_gap", "background_attachment_gap"}:
            child = self.shifted(name, self.meshes[name], offsets)
            part = self.rows[name].get("support_part")
            surface = self.parts[(peer, part)] if part else self.meshes[peer]
            manager = CollisionManager()
            manager.add_object(peer, self.shifted(peer, surface, offsets))
            distance, data = manager.min_distance_single(child, return_data=True)
            if not 0 < distance <= LIMIT:
                return None, "No supported rigid translation."
            x, z, minus_y = data.point(peer) - data.point("__external")
            return {name: np.array([x, -minus_y, z])}, None
        if kind not in {"object_clash", "wall_clash"}:
            return None, "No supported rigid translation."

        def movable(n):
            if (
                n not in self.expected
                or self.nodes[n].get("relation") != "supported"
                or self.parents[n] is None
            ):
                return False
            box = self.shell["objects"].get(n) or self.rows[n]
            if box.get("category") in {
                "chair",
                "table",
                "desk",
                "sofa",
                "television",
                "office_chair",
            }:
                return True
            # Preserve the upstream fixed-furniture clearance along each finite wall segment.
            angle = np.deg2rad(box.get("yaw", 0))
            x = np.array([np.cos(angle), np.sin(angle)])
            y = np.array([-x[1], x[0]])
            for wall in self.shell["walls"].values():
                start, end = np.asarray(wall["start"][:2]), np.asarray(wall["end"][:2])
                along = end - start
                length = np.linalg.norm(along)
                if length < 1e-6:
                    continue
                along = along / length
                normal = np.array([-along[1], along[0]])
                relative = np.asarray(box["center"][:2]) - start
                radius = (abs(x @ normal) * box["size"][0] + abs(y @ normal) * box["size"][1]) / 2
                if (
                    0 <= relative @ along <= length
                    and abs(relative @ normal) - radius < 0.12 + wall.get("thickness", 0.1) / 2
                ):
                    return False
            return True

        if kind == "wall_clash":
            if not movable(name):
                return None, "No supported rigid translation."
            return {name: np.r_[issue["world_dxdy"], 0.0]}, None
        # Never move a parent sideways to clear its child, or push a whole room fitting to clear trim.
        if peer in self.chains[name] or name in self.chains[peer]:
            return None, "No supported rigid translation."
        a, b = movable(name), movable(peer)
        if not a and not b:
            return None, "No supported rigid translation."
        delta = np.r_[issue["world_dxdy"], 0.0]
        length = np.linalg.norm(delta)
        if length == 0:
            return None, "No supported rigid translation."
        delta *= (length + SEPARATION) / length
        if a and b:
            return {name: delta / 2, peer: -delta / 2}, None
        return ({name: delta} if a else {peer: -delta}), None

    def floor_panel_walls(self, offsets):
        """Find actual wall intersections of independent assets standing directly on a floor."""
        parents = set(self.parents.values())
        panels = {
            n: self.shifted(n, self.meshes[n], offsets)
            for n in sorted(self.expected & self.meshes.keys() - parents)
            if self.nodes[n].get("relation") == "supported"
            and self.rows.get(self.parents[n], {}).get("category") == "floor"
        }
        walls = {n: self.meshes[n] for n in self.shell.get("walls", {}) if n in self.meshes}
        if not panels or not walls:
            return []
        return wall_penetrations({"furniture": panels, "walls": walls}, self.shell, panel_only=True)

    def correct(self, baseline):
        offsets = {}
        accepted = []
        deferred = {}
        current = baseline
        initial_keys = {
            finding_key(r)
            for r in baseline["findings"]
            if r["kind"] != "unsupported_disconnected_member"
        }

        def priority(key):
            return (
                key[0] in ("object_clash", "wall_clash"),
                len(self.chains.get(key[1], [])),
                key,
            )

        for key in sorted(initial_keys, key=priority):
            target = next((r for r in current["findings"] if finding_key(r) == key), None)
            if not target:
                continue
            moves, reason = self.propose(target, offsets)
            if moves is None:
                deferred[key] = reason
                continue
            candidate = self.propagate(offsets, moves)
            if candidate is None:
                deferred[key] = "The required total translation exceeds 50 mm."
                continue
            trial = self.inspect(candidate)
            if key in counts(trial):
                deferred[key] = "The translation did not resolve this contact."
                continue
            regression = check_regression(current, trial)
            if regression:
                deferred[key] = regression
                continue
            offsets, current = candidate, trial
            event = {"issue": list(key), "roots": sorted(moves)}
            if key[0] in {"no_downward_support_contact", "limited_bottom_contact"}:
                event["support_gap_m"] = SEPARATION - float(moves[key[1]][2])
            accepted.append(event)
        # Keep the established support and collision solutions. Only try moving
        # a free-standing leaf when its wall-normal thickness makes it a panel.
        for issue in self.floor_panel_walls(offsets):
            key = finding_key(issue)
            _, name, _ = key
            moves = {name: np.r_[issue["world_dxdy"], 0.0]}
            candidate = self.propagate(offsets, moves)
            if candidate is None:
                deferred[key] = "The required total translation exceeds 50 mm."
                continue
            neighbours = CollisionManager()
            for peer, mesh in self.meshes.items():
                if peer not in (name, self.parents[name]):
                    neighbours.add_object(peer, self.shifted(peer, mesh, offsets))
            old_hits = neighbours.in_collision_single(
                self.shifted(name, self.meshes[name], offsets), return_names=True
            )[1]
            new_hits = neighbours.in_collision_single(
                self.shifted(name, self.meshes[name], candidate), return_names=True
            )[1]
            if new_hits - old_hits or new_hits.intersection(self.shell["walls"]):
                deferred[key] = "Wall clearance would retain a wall collision or hit a neighbour."
                continue
            trial = self.inspect(candidate)
            support = trial["support_checks"][name]
            if not support["contact_samples"] or any(
                item["id"] == name and item["kind"] == "limited_bottom_contact"
                for item in trial["findings"]
            ):
                deferred[key] = "The wall clearance would not preserve floor support."
                continue
            regression = check_regression(current, trial)
            if regression:
                deferred[key] = regression
                continue
            offsets, current = candidate, trial
            accepted.append({"issue": list(key), "roots": [name]})
        return offsets, accepted, deferred


def move_room_handles(scene, world_offsets):
    """Apply total world offsets in actual Blender parent order. Bake no mesh or animation data."""
    import bpy
    from mathutils import Vector

    scene.bind_supports()
    handles = {o.get("room_id"): o for o in bpy.context.scene.objects if o.get("room_id")}

    def handle(identity):
        obj = handles.get(identity) or bpy.data.objects.get(identity)
        if obj is None:
            raise ValueError(f"Missing contact handle: {identity}")
        return obj

    objects = {identity: handle(identity) for identity in world_offsets}
    expected = {
        i: o.matrix_world.translation.copy() + Vector(world_offsets[i]) for i, o in objects.items()
    }

    def depth(obj):
        level = 0
        while obj.parent is not None:
            obj = obj.parent
            level += 1
        return level

    for i, o in sorted(objects.items(), key=lambda pair: depth(pair[1])):
        matrix = o.matrix_world.copy()
        matrix.translation = expected[i]
        o.matrix_world = matrix
        bpy.context.view_layer.update()
    scene.index()


# Freeze the standalone helper with the loaded solver, before long-running scene checks.
_ROOM_TRANSLATION_SOURCE = inspect.getsource(move_room_handles)


def corrected_recipe(source, offsets):

    main, export = room_export_boundary(ast.parse(source))
    if "def move_room_handles(" in source:
        raise ValueError("Room already contains contact corrections")
    lines = source.splitlines(keepends=True)
    receiver = export.value.func.value.id
    lines.insert(
        export.lineno - 1,
        " " * export.col_offset + f"move_room_handles({receiver}, {offsets!r})\n",
    )
    lines.insert(main.lineno - 1, _ROOM_TRANSLATION_SOURCE + "\n\n")
    return "".join(lines)


def translate_export(source, destination, rows, offsets):
    """Edit only glTF handle translations; copy the entire binary chunk, including textures, verbatim."""
    from trimesh.transformations import quaternion_matrix

    handles = {row.get("handle") or row["id"]: row["id"] for row in rows}
    with source.open("rb") as src:
        magic, version, total = struct.unpack("<4sII", src.read(12))
        length, kind = struct.unpack("<I4s", src.read(8))
        if magic != b"glTF" or version != 2 or kind != b"JSON" or total != source.stat().st_size:
            raise ValueError("Invalid room GLB")
        doc = json.loads(src.read(length))
        nodes = doc["nodes"]
        parents = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
        animated = {
            c["target"].get("node")
            for a in doc.get("animations", [])
            for c in a["channels"]
            if c["target"]["path"] == "translation"
        }
        seen = set()

        def visit(i, parent_basis, inherited):
            n = nodes[i]
            oid = handles.get(n.get("name"))
            if oid is not None:
                seen.add(oid)
            total_delta = to_glb(offsets.get(oid, [0, 0, 0])) if oid is not None else inherited
            change = np.linalg.solve(parent_basis, total_delta - inherited)
            if "matrix" in n:
                matrix = np.array(n["matrix"], dtype=float).reshape(4, 4).T
                basis = matrix[:3, :3]
            else:
                x, y, z, w = n.get("rotation", [0, 0, 0, 1])
                basis = quaternion_matrix([w, x, y, z])[:3, :3] @ np.diag(n.get("scale", [1, 1, 1]))
            if np.any(change):
                if i in animated:
                    raise ValueError(f"Contact handle has animated translation: {oid}")
                if "matrix" in n:
                    matrix[:3, 3] += change
                    n["matrix"] = matrix.T.ravel().tolist()
                else:
                    n["translation"] = (
                        np.asarray(n.get("translation", [0, 0, 0])) + change
                    ).tolist()
            for child in n.get("children", []):
                visit(child, parent_basis @ basis, total_delta)

        for i in range(len(nodes)):
            if i not in parents:
                visit(i, np.eye(3), np.zeros(3))
        if set(offsets) - seen:
            raise ValueError(f"Missing GLB contact handles: {sorted(set(offsets) - seen)}")
        data = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
        data += b" " * (-len(data) % 4)
        with destination.open("wb") as dst:
            dst.write(
                struct.pack(
                    "<4sIII4s",
                    magic,
                    version,
                    total - length + len(data),
                    len(data),
                    kind,
                )
            )
            dst.write(data)
            shutil.copyfileobj(src, dst)
    verify_exported_bindings(source, destination)


def contact_views(meshes, offsets, observations):
    """Choose up to two complementary room views of visible, directly adjusted objects."""
    from PIL import Image

    samples = {}
    for name in offsets:
        vertices = meshes[name].vertices
        pts = vertices[np.linspace(0, len(vertices) - 1, min(512, len(vertices)), dtype=int)]
        samples[name] = np.column_stack((pts[:, 0], -pts[:, 2], pts[:, 1]))
    if not samples:
        return []

    candidates = []
    for view in read(observations)["frames"]:
        pose = np.asarray(view["camera_to_world_cv_source_z_up"])
        intrinsic = np.asarray(view["K"])
        size = np.asarray(view["image_size"])
        depth = None
        targets = []
        for name, points in samples.items():
            cam = (points - pose[:3, 3]) @ pose[:3, :3]
            shifted = cam + np.asarray(offsets[name]) @ pose[:3, :3]
            if min(cam[:, 2].min(), shifted[:, 2].min()) <= 0.03:
                continue
            pixels = cam @ intrinsic.T
            uv = pixels[:, :2] / pixels[:, 2:]
            inside = ((uv >= 0) & (uv < size)).all(axis=1)
            if inside.mean() < 0.9:
                continue
            after = shifted @ intrinsic.T
            uv_after = after[:, :2] / after[:, 2:]
            box = np.quantile(np.vstack((uv, uv_after)) / size, [0.02, 0.98], axis=0)
            extent = box[1] - box[0]
            if extent.max() > 0.67 or extent.max() < 0.05:
                continue
            if depth is None:
                with Image.open(observations.parent / view["depth"]) as img:
                    depth = np.asarray(img).astype(np.float32) * 0.001
            x, y = uv[inside].astype(int).T
            visible = ((depth[y, x] > 0) & (cam[inside, 2] <= depth[y, x] + 0.07)).mean()
            if visible < 0.15:
                continue
            shift = np.linalg.norm(uv_after - uv, axis=1).mean()
            score = visible * min(np.sqrt(extent.prod()), 0.3) * np.sqrt(min(shift, 18))
            pad = np.maximum(0.012, extent * 0.10)
            bounds = np.clip([box[0] - pad, box[1] + pad], 0, 1)
            targets.append((score, name, bounds))
        if targets:
            candidates.append((view["frame_index"], pose, sorted(targets, key=lambda t: -t[0])))

    selected = []
    used = set()
    cameras = []
    for _ in range(2):
        best_score, best = 0, None
        for frame, pose, targets in candidates:
            if any(
                np.linalg.norm(pose[:3, 3] - c[:3, 3]) < 0.55 and pose[:3, 2] @ c[:3, 2] > 0.9
                for c in cameras
            ):
                continue
            marks, score = [], 0.0
            for weight, name, box in targets:
                if name in used:
                    continue
                # Separate numbered regions so nearby children do not obscure one another.
                if any(
                    (np.minimum(box[1], other[1]) > np.maximum(box[0], other[0])).all()
                    for _, other in marks
                ):
                    continue
                marks.append((name, box))
                score += weight
                if len(marks) == 3:
                    break
            if score > best_score:
                best_score, best = score, (frame, pose, marks)
        if best is None:
            break
        frame, pose, marks = best
        cameras.append(pose)
        used.update(name for name, _ in marks)
        selected.append(
            {
                "frame": frame,
                "targets": [
                    {"id": name, "box": box.round(5).ravel().tolist()} for name, box in marks
                ],
            }
        )
    return selected


def save_contact_views(job, output, views):
    """Save the full, registered before/after renders once per selected camera."""
    from PIL import Image

    result = []
    for view in views:
        frame = view["frame"]
        row = dict(view)
        for version in ("before", "after"):
            filename = f"scene_{frame}_{version}.webp"
            with Image.open(job / "views" / version / f"frame_{frame:05d}/render.png") as source:
                image = source.convert("RGB")
                image.thumbnail((1440, 1440), Image.Resampling.LANCZOS)
                image.save(output / filename, quality=92, method=4)
            row[version] = filename
        result.append(row)
    return result


def summarize(before, after, offsets, scene, accepted, deferred):
    before_counts, after_counts = counts(before), counts(after)
    regression = check_regression(before, after)
    if regression:
        raise ValueError(f"Contact readback: {regression}")
    measured = {
        event["issue"][1]: event["support_gap_m"] for event in accepted if "support_gap_m" in event
    }

    def totals(group):
        result = Counter()
        for (kind, _, _), count in group.items():
            result[kind] += count
        return dict(sorted(result.items()))

    affected = set(offsets) | {
        name for key in before_counts for name in key[1:] if name in scene.rows
    }
    displayed = affected | {parent for name in affected for parent in scene.chains[name]}
    rows = []
    for oid in sorted(displayed, key=lambda n: (len(scene.chains[n]), n)):
        initial = {k: c for k, c in before_counts.items() if k[1] == oid or k[2] == oid}
        remaining = {k: c for k, c in after_counts.items() if k[1] == oid or k[2] == oid}
        rows.append(
            {
                "id": oid,
                "category": scene.rows[oid]["category"],
                "parent": scene.parents[oid],
                "delta_m": list(offsets.get(oid, [0, 0, 0])),
                "before": totals(initial),
                "after": totals(remaining),
                "support_gap_m": [
                    measured.get(oid),
                    after["support_checks"].get(oid, {}).get("minimum_gap_m"),
                ],
            }
        )
    # Keep individual contact pairs traceable. Thousands of disconnected fragments collapse to one count per owner.
    pairs = [
        {
            "kind": k[0],
            "id": k[1],
            "other": k[2],
            "before": v,
            "after": after_counts[k],
            **({"reason": deferred[k]} if after_counts[k] and k in deferred else {}),
        }
        for k, v in sorted(before_counts.items())
    ]
    return {
        "before": totals(before_counts),
        "after": totals(after_counts),
        "objects": rows,
        "pairs": pairs,
        "batches": accepted,
        "checked_objects": len(before["checked_objects"]),
        "limit_m": LIMIT,
        "accepted": after["passed"],
        "quality": "completed" if after["passed"] else "needs_review",
        "moved": len(offsets),
    }


class SceneContactCorrector:
    """Apply bounded, independently verified translations to a completed room."""

    def __init__(self, workspace: Path, blender: str) -> None:
        self.workspace = workspace
        self.stage = workspace / "scene_refinement"
        self.blender = blender

    def run(self, *, preview: bool = False, resume: bool = False) -> Path:
        """Verify the published input, then write the checked candidate in preview or cumulative form."""
        stage = self.stage
        mode = "Resume" if resume else "Start"
        print(f"[Scene refinement · Contacts] {mode} {self.workspace.name}", flush=True)
        with _lock_run(self.workspace):
            state = read(stage / "manifest.json")
            if "objects" not in state["completed"]:
                raise ValueError("Publish object refinement before correcting contacts")
            source = file_sha256(stage / "manifest.json")
            destination = self.workspace / ".contact-preview" if preview else stage
            if "contacts" in state["completed"]:
                if "completion" not in state["completed"] or state["completed"].index(
                    "contacts"
                ) < state["completed"].index("completion"):
                    raise ValueError("Existing contacts were computed before completion")
                if resume:
                    for name, sha in state["products_sha256"].items():
                        if file_sha256(stage / name) != sha:
                            raise ValueError(f"Changed published contact product: {name}")
                    return stage
                raise FileExistsError(
                    "Contact refinement or a downstream stage is already published"
                )
            from .complete_scene_objects import (
                install_completion_assets,
                verified_completion_preview,
            )

            published = (
                "completion" in state["completed"]
                and state.get("completion", {}).get("published") is True
            )
            if not published and not preview:
                raise ValueError("Publish object completion before correcting contacts")
            for name, sha in state["products_sha256"].items():
                if file_sha256(stage / name) != sha:
                    raise ValueError(f"Changed refinement input: {name}")
            job = self.workspace / ".completion-work"
            receipt = None
            if not published:
                from .room.save_refinement_checkpoint import RefinementCheckpoints

                checkpoint = None
                saved = self.stage / "checkpoints/completion/checkpoint.json"
                if saved.is_file() and read(saved)["adoption"] == "candidate":
                    checkpoint = RefinementCheckpoints(self.workspace).preview_input("completion")
                if checkpoint:
                    receipt = file_sha256(checkpoint / "previews/completion/delivery.json")
                else:
                    additions = verified_completion_preview(job, source)
                    receipt = file_sha256(job / "delivery.json")

            if preview and destination.exists():
                if resume:
                    report = read(destination / "previews/contacts/report.json")
                    if report["source_sha256"] != source or report["graph_sha256"] != file_sha256(
                        self.workspace / "scene_parsing/graph.json"
                    ):
                        raise ValueError("Contact preview belongs to a different source")
                    if (
                        report.get("input_step") != "completion"
                        or report.get("completion_receipt") != receipt
                    ):
                        raise ValueError("Contact preview belongs to a different completion result")
                    expected = {
                        name: sha
                        for name, sha in state["products_sha256"].items()
                        if name.startswith("room/")
                    }
                    expected.update(report["verified_files"])
                    for name, sha in expected.items():
                        if file_sha256(destination / name) != sha:
                            raise ValueError(f"Changed contact preview: {name}")
                    write_contact_summary(destination, report)
                    return destination
                raise FileExistsError(f"Contact preview already exists: {destination}")
            if published:
                return self._correct(stage, state, source, destination, preview, receipt)
            if checkpoint:
                return self._correct(checkpoint, state, source, destination, preview, receipt)
            # Use the same editable-room and asset contract as formal completion without promoting a preview.
            with tempfile.TemporaryDirectory(
                prefix=".completed-input-", dir=self.workspace
            ) as path:
                completed = Path(path)
                shutil.copytree(stage / "room", completed / "room", copy_function=os.link)
                for src, dst in (
                    ("build/Room.blend", "room.blend"),
                    ("build/baked.glb", "room.glb"),
                    ("build/room_layout.json", "scene_layout.json"),
                    ("candidate/Room.py", "room/Room.py"),
                ):
                    target = completed / dst
                    if target.exists():
                        target.unlink()
                    os.link(job / src, target)
                install_completion_assets(job, completed / "room", additions)
                return self._correct(completed, state, source, destination, preview, receipt)

    def _correct(self, stage, state, source, destination, preview, receipt):
        from .complete_scene_objects import source_contract

        start = time.monotonic()
        graph_path = self.workspace / "scene_parsing/graph.json"
        graph = read(graph_path)
        layout = read(stage / "scene_layout.json")
        assets = read(stage / "room/manifest.json")
        shell = read_shell(stage / "room")
        graph_sha = file_sha256(graph_path)
        print(
            "[Scene refinement · Contacts] 1/3 · Check support surfaces and closed mesh collisions",
            flush=True,
        )
        model = ContactScene(stage / "room.glb", layout, graph, assets, shell)
        baseline = model.inspect({})
        print(
            f"[Scene refinement · Contacts] 2/3 · Test bounded translations for {len(baseline['checked_objects'])} objects",
            flush=True,
        )
        offsets, batches, deferred = model.correct(baseline)
        offsets = {
            key: value.tolist() for key, value in offsets.items() if np.linalg.norm(value) > 1e-9
        }
        print(
            f"[Scene refinement · Contacts] 3/3 · Rebuild and verify {len(offsets)} translated objects",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix=".contact-build-", dir=self.workspace) as tmp:
            job = Path(tmp)
            publication = job / "publication"
            publication.mkdir()
            room = publication / "room"
            shutil.copytree(stage / "room", room, copy_function=clone_editable_file)
            script = room / "Room.py"
            recipe = corrected_recipe(script.read_text(), offsets)
            source_contract(recipe)
            script.write_text(recipe)
            if not preview:
                shutil.copytree(
                    stage / "previews",
                    publication / "previews",
                    copy_function=os.link,
                    ignore=ignore_browsing_indexes,
                )
            pictures = publication / "previews/contacts"
            pictures.mkdir(parents=True)
            observations = self.workspace / "scene_parsing/observations/manifest.json"
            roots = {name for batch in batches for name in batch["roots"]}
            views = contact_views(
                model.meshes,
                {k: v for k, v in offsets.items() if k in roots},
                observations,
            )
            write_json(
                job / "views.json",
                [dict(v, frame_id=v["frame_index"]) for v in read(observations)["frames"]],
            )
            request = {
                "job": str(job),
                "blend": str(stage / "room.blend"),
                "offsets": offsets,
                "room": str(room),
                "layout_ids": list(model.rows),
                "observations": str(observations),
                "frames": [r["frame"] for r in views],
            }
            write_json(job / "request.json", request)
            with (job / "blender.log").open("w") as log:
                cmd = [
                    self.blender,
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(Path(__file__).parent / "blender/verify_contact_edits.py"),
                    "--python-expr",
                    "import os,sys;sys.stdout.flush();os._exit(0)",
                    "--",
                    str(job / "request.json"),
                ]
                result = subprocess.run(
                    english_blender_command(cmd),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=900 + 60 * len(request["frames"]),
                )
            if result.returncode:
                raise RuntimeError((job / "blender.log").read_text()[-2800:])
            (job / "Room.blend").rename(publication / "room.blend")
            translate_export(
                stage / "room.glb", publication / "room.glb", layout["objects"], offsets
            )
            rebuilt = read(job / "room_layout.json")
            if rebuilt["cameras"] != layout["cameras"]:
                raise ValueError("Contact correction changed camera calibration")
            rows = {r["id"]: r for r in rebuilt["objects"]}
            if rows.keys() != model.rows.keys():
                raise ValueError("Contact correction changed the layout inventory")
            for oid, row in model.rows.items():
                delta = np.asarray(offsets.get(oid, [0, 0, 0]))
                new = rows[oid]
                for key in ("center", "bbox_min", "bbox_max"):
                    if not np.allclose(
                        np.asarray(row[key]) + delta, new[key], rtol=0, atol=0.00021
                    ):
                        raise ValueError(f"Editable room failed translation readback: {oid}/{key}")
                for key in ("matrix_world", "parent_id", "relation", "handle"):
                    if key in row:
                        new[key] = row[key]
                if "matrix_world" in new:
                    matrix = np.array(new["matrix_world"])
                    matrix[:3, 3] += delta
                    new["matrix_world"] = matrix.tolist()
            write_json(publication / "scene_layout.json", rebuilt)
            reread = ContactScene(publication / "room.glb", rebuilt, graph, assets, shell)
            error = 0.0
            for oid, m in model.meshes.items():
                other = reread.meshes[oid]
                if (
                    not np.array_equal(m.faces, other.faces)
                    or m.vertices.shape != other.vertices.shape
                ):
                    raise ValueError(f"Contact GLB topology changed: {oid}")
                diff = other.vertices - m.vertices - to_glb(offsets.get(oid, [0, 0, 0]))
                error = max(error, float(np.linalg.norm(diff, axis=1).max()))
            if error > 1e-5:
                raise ValueError(f"GLB translation readback error {error} m")
            final = reread.inspect({})
            # Measure the same thin-panel contacts in the input and the actual
            # exported mesh. They are reported alongside the ordinary wall findings.
            for snapshot, owner in ((baseline, model), (final, reread)):
                known = counts(snapshot)
                snapshot["findings"].extend(
                    item for item in owner.floor_panel_walls({}) if finding_key(item) not in known
                )
                snapshot["passed"] = not snapshot["findings"]
            report = summarize(baseline, final, offsets, model, batches, deferred)
            completion_report = (
                stage / "previews/completion/report.json"
                if (stage / "previews/completion/report.json").is_file()
                else self.workspace / ".completion-work/progress.json"
            )
            if completion_report.is_file():
                report["completion_quality"] = read(completion_report).get("quality")
            report.update(
                source_sha256=source,
                graph_sha256=graph_sha,
                input_step="completion",
                completion_receipt=receipt,
                checked_additions=[a["id"] for a in assets["completion_assets"]],
                preview=preview,
                readback=read(job / "verified.json") | {"max_glb_error_m": error},
                scene_views=save_contact_views(job, pictures, views),
                seconds=round(time.monotonic() - start, 2),
            )
            if preview:
                report["verified_files"] = {
                    name: file_sha256(publication / name)
                    for name in (
                        "room/Room.py",
                        "room/manifest.json",
                        *(
                            str(p.relative_to(publication))
                            for p in room.rglob("*")
                            if p.is_file()
                            and str(p.relative_to(publication)) not in state["products_sha256"]
                        ),
                        "room.blend",
                        "room.glb",
                        "scene_layout.json",
                        *(
                            "previews/contacts/" + v[k]
                            for v in report["scene_views"]
                            for k in ("before", "after")
                        ),
                    )
                }
            write_json(pictures / "report.json", report)
            if (
                file_sha256(self.stage / "manifest.json") != source
                or (
                    receipt
                    and file_sha256(
                        (stage / "previews/completion/delivery.json")
                        if (stage / "previews/completion/delivery.json").is_file()
                        else self.workspace / ".completion-work/delivery.json"
                    )
                    != receipt
                )
                or file_sha256(graph_path) != graph_sha
            ):
                raise ValueError("Contact source changed during reconstruction")
            if preview:
                publication.rename(destination)
                write_contact_summary(destination, report)
            else:
                write_contact_summary(publication, report, published=True)
                state["completed"].append("contacts")
                state["contacts"] = {
                    "published": True,
                    "accepted": report["accepted"],
                    "quality": report["quality"],
                    "report": "previews/contacts/report.json",
                }
                step = {
                    "status": "complete",
                    "seconds": report["seconds"],
                    "timing_basis": "active_wall_clock",
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
                state["runtime"]["steps"]["Contact correction"] = step
                state["runtime"]["seconds"] += step["seconds"]
                state["products_sha256"] = {
                    str(p.relative_to(publication)): file_sha256(p)
                    for p in publication.rglob("*")
                    if p.is_file()
                }
                write_json(publication / "manifest.json", state)
                from .room.save_refinement_checkpoint import carry_checkpoints

                carry_checkpoints(self.stage, publication)
                publish_directory(publication, stage, exchange=True)
            print(
                f"[Scene refinement · Contacts] {len(offsets)} translated · "
                f"{sum(p['after'] for p in report['pairs'] if p['kind'] != 'unsupported_disconnected_member')} "
                f"residual contacts · {report['seconds']:.1f}s",
                flush=True,
            )
            return destination

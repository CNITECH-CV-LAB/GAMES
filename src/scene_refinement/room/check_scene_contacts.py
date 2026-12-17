"""Measure finite support and closed-pose collisions on world-space triangle meshes."""

from collections import defaultdict

import numpy as np
import trimesh
from trimesh.collision import CollisionManager


def validate_graph(document):
    rows = document["nodes"]
    nodes = {row["id"]: row for row in rows}
    if len(nodes) != len(rows):
        raise ValueError("Duplicate scene-graph IDs")
    for name, row in nodes.items():
        if row.get("level") is not None and (type(row["level"]) is not int or row["level"] < 1):
            raise ValueError(f"Unsupported support level: {name}")
        parent = row.get("parent_id")
        if parent is not None and (
            parent not in nodes or row.get("relation") not in ("supported", "attached")
        ):
            raise ValueError(f"Invalid support edge: {name}")
        seen, current = set(), name
        while current is not None:
            if current in seen:
                raise ValueError(f"Support cycle: {name}")
            seen.add(current)
            current = nodes[current].get("parent_id")
        if (
            parent is not None
            and row.get("level") is not None
            and nodes[parent].get("level") != row["level"] - 1
        ):
            raise ValueError(f"Invalid support depth: {name}")
    return nodes


def load_mesh_bodies(glb, layout):
    scene = trimesh.load(str(glb), force="scene", process=False, skip_materials=True)
    objects = layout["objects"]
    handles = {row.get("handle") or row["id"]: row["id"] for row in objects}
    if len(handles) != len(objects) or len({row["id"] for row in objects}) != len(objects):
        raise ValueError("Duplicate layout IDs or handles")
    parents = scene.graph.transforms.parents
    parts, named, leaves, unknown = defaultdict(list), defaultdict(list), defaultdict(list), []
    categories = {row["id"]: row.get("category") for row in objects}
    for node in scene.graph.nodes_geometry:
        current, ancestors = node, []
        while current not in handles and current in parents and current not in ancestors:
            ancestors.append(current)
            current = parents[current]
        if current not in handles:
            unknown.append(node)
            continue
        transform, geometry = scene.graph[node]
        original = scene.geometry[geometry]
        mesh = trimesh.Trimesh(
            vertices=np.asarray(original.vertices).copy(),
            faces=np.asarray(original.faces).copy(),
            process=False,
        )
        mesh.apply_transform(transform)
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"Invalid mesh: {node}")
        owner = handles[current]
        parts[owner].append(mesh)
        if categories[owner] in ("door", "window", "opening") and not any(
            "frame" in value.lower() for value in [node, *ancestors]
        ):
            leaves[owner].append(mesh)
        for ancestor in ancestors:
            named[(owner, ancestor)].append(mesh)
    if unknown:
        raise ValueError(f"Unindexed geometry: {unknown}")

    def combine(values):
        return trimesh.util.concatenate(values)

    return (
        {key: combine(value) for key, value in parts.items()},
        {key: combine(value) for key, value in named.items()},
        {key: combine(value) for key, value in leaves.items()},
    )


def z_up_mesh(mesh):
    result = mesh.copy()
    vertices = np.asarray(mesh.vertices)
    result.vertices = np.column_stack((vertices[:, 0], -vertices[:, 2], vertices[:, 1]))
    return result


def vertical_contacts(child, support, tolerance=0.015, sink_tolerance=0.02, flexible=False):
    """Downward contact rays, with underside patches for draped flexible objects.

    Only upward-facing support triangles can bear weight. In particular a cupboard's
    downward-facing bottom must not validate an object buried inside its volume.
    """
    vertices = np.asarray(child.vertices)
    if flexible and len(child.faces):
        underside = child.faces[np.asarray(child.face_normals)[:, 2] < -0.1]
        if len(underside):
            triangles = vertices[underside]
            weights = np.array(
                [[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]
            )
            interior = np.einsum("ij,kjl->kil", weights, triangles).reshape(-1, 3)
            candidates = np.vstack((vertices[np.unique(underside)], interior))
        else:
            candidates = vertices
    else:
        candidates = vertices[vertices[:, 2] <= vertices[:, 2].min() + 0.004]
        # Vertex-only sampling misses the supported interior of overlapping sheets
        # and overweights bevels. Include low underside triangle interiors too.
        if len(child.faces):
            triangles = vertices[child.faces]
            low = (np.asarray(child.face_normals)[:, 2] < -0.1) & (
                triangles[:, :, 2].max(axis=1) <= vertices[:, 2].min() + 0.004
            )
            weights = np.array(
                [[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]
            )
            interior = np.einsum("ij,kjl->kil", weights, triangles[low]).reshape(-1, 3)
            candidates = np.vstack((candidates, interior))
    samples = np.unique(np.round(candidates, 6), axis=0)
    if len(samples) > 128:
        samples = samples[np.linspace(0, len(samples) - 1, 128).astype(int)]
    if flexible:
        # Never lose real bottom contacts when a generated textile's normals are
        # inconsistent or the contact patch is small relative to its upper shell.
        bottom = np.unique(
            np.round(vertices[vertices[:, 2] <= vertices[:, 2].min() + 0.004], 6), axis=0
        )
        if len(bottom) > 64:
            bottom = bottom[np.linspace(0, len(bottom) - 1, 64).astype(int)]
        samples = np.unique(np.vstack((samples, bottom)), axis=0)
    triangles = np.asarray(support.triangles)[np.asarray(support.face_normals)[:, 2] > 0.1]
    lo, hi = samples[:, :2].min(axis=0) - 1e-5, samples[:, :2].max(axis=0) + 1e-5
    triangles = triangles[
        np.all(triangles[:, :, :2].max(axis=1) >= lo, axis=1)
        & np.all(triangles[:, :, :2].min(axis=1) <= hi, axis=1)
    ]
    heights = np.full(len(samples), -np.inf)
    for start in range(0, len(triangles), 2048):
        tri = triangles[start : start + 2048]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        good = np.abs(det) > 1e-12
        if not good.any():
            continue
        a, u, v, det = a[good], u[good], v[good], det[good]
        dx, dy = samples[:, None, 0] - a[None, :, 0], samples[:, None, 1] - a[None, :, 1]
        s = (dx * v[None, :, 1] - dy * v[None, :, 0]) / det
        t = (u[None, :, 0] * dy - u[None, :, 1] * dx) / det
        z = a[None, :, 2] + s * u[None, :, 2] + t * v[None, :, 2]
        hit = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
        hit &= z <= samples[:, None, 2] + sink_tolerance + 1e-6
        heights = np.maximum(heights, np.where(hit, z, -np.inf).max(axis=1))
    gaps = samples[:, 2] - heights
    contact = np.isfinite(gaps) & (gaps <= tolerance) & (gaps >= -sink_tolerance - 1e-6)
    area = 0.0
    center_over_contact = False
    if contact.sum() >= 3:
        from scipy.spatial import ConvexHull, QhullError

        try:
            hull = ConvexHull(samples[contact, :2])
            area = float(hull.volume)
            center = np.asarray(child.bounds).mean(axis=0)[:2]
            center_over_contact = bool(
                np.all(hull.equations[:, :2] @ center + hull.equations[:, 2] <= 1e-5)
            )
        except QhullError:
            pass
    return {
        "samples": len(samples),
        "contact_samples": int(contact.sum()),
        "sampling": "flexible_underside" if flexible else "bottom_vertices",
        "contact_hull_area_m2": area,
        "center_over_contact_hull": center_over_contact,
        "contact_fraction": float(contact.mean()) if len(contact) else 0.0,
        "minimum_gap_m": float(gaps.min()) if np.isfinite(gaps).any() else None,
    }


def disconnected_findings(name, child, support, *, limit=10000, pair_limit=20000):
    """Every disconnected member must have a contact path to the declared support.

    Connected triangles are not semantic objects. Adjacent components may form a chair
    or stack, so connect touching components before checking reachability. This detects
    floating members but is deliberately not a centre-of-mass/stability certificate.
    """

    # UV/normal seams duplicate vertices in glTF; they are not physical cracks.
    # Work on a copy and weld only sub-micron coordinate duplicates, never the asset.
    connected = child.copy()
    connected.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=7)
    parts = list(connected.split(only_watertight=False))
    if len(parts) > limit:
        return [{"id": name, "kind": "component_check_incomplete", "components": len(parts)}]
    if len(parts) < 2:
        return []
    rooted = set()
    manager = CollisionManager()
    manager.add_object("support", support)
    for i, part in enumerate(parts):
        if manager.min_distance_single(part) <= 0.005:
            rooted.add(i)

    # highly tessellated neural chairs routinely contain hundreds of touching patches.
    bounds = np.asarray([p.bounds for p in parts])
    remaining = set(range(len(parts))) - rooted
    pending = list(rooted)
    pairs = 0
    while pending:
        i = pending.pop()
        local = CollisionManager()
        local.add_object(str(i), parts[i])
        candidates = np.asarray(sorted(remaining), dtype=int)
        gaps = np.maximum(
            0,
            np.maximum(bounds[i, 0] - bounds[candidates, 1], bounds[candidates, 0] - bounds[i, 1]),
        )
        for j in candidates[np.linalg.norm(gaps, axis=1) <= 0.005]:
            pairs += 1
            if pairs > pair_limit:
                return [{"id": name, "kind": "component_check_incomplete", "pairs": pairs}]
            if local.min_distance_single(parts[j]) <= 0.005:
                rooted.add(int(j))
                remaining.remove(int(j))
                pending.append(int(j))
    return [
        {
            "id": name,
            "kind": "unsupported_disconnected_member",
            "component": i,
            "bounds": part.bounds.tolist(),
        }
        for i, part in enumerate(parts)
        if i not in rooted
    ]


def check_supports(meshes, parts, layout, nodes, *, component_check=disconnected_findings):

    findings, checks = [], {}
    rows = {row["id"]: row for row in layout["objects"]}
    for name, node in nodes.items():
        if node.get("type") != "object" or name not in meshes:
            continue
        parent = node.get("parent_id")
        if parent is None or node.get("level") is None:
            findings.append({"id": name, "kind": "unresolved_support"})
            continue
        support_part = rows[name].get("support_part")
        support = parts.get((parent, support_part)) if support_part else meshes.get(parent)
        if support is None:
            findings.append({"id": name, "kind": "support_mesh_missing", "target": parent})
            continue
        manager = CollisionManager()
        manager.add_object(parent, support)
        distance = float(manager.min_distance_single(meshes[name]))
        record = {
            "target": parent,
            "relation": node["relation"],
            "distance_m": distance,
            "support_part": support_part,
        }
        if node["relation"] == "attached":
            if not np.isfinite(distance) or distance > 0.01:
                findings.append({"id": name, "kind": "attachment_gap", **record})
        else:
            child, supporting = z_up_mesh(meshes[name]), z_up_mesh(support)
            flexible = rows[name].get("category") in {
                "textile",
                "cloth",
                "fabric",
                "mat",
                "rug",
                "pillow",
                "duvet",
            }
            contact = vertical_contacts(
                child, supporting, tolerance=0.005, sink_tolerance=0.005, flexible=flexible
            )
            record.update(contact)
            if not contact["contact_samples"]:
                findings.append({"id": name, "kind": "no_downward_support_contact", **record})
            elif flexible and contact["contact_hull_area_m2"] < 0.0001:
                findings.append(
                    {"id": name, "kind": "insufficient_flexible_contact_patch", **record}
                )
            elif (
                not flexible
                and contact["contact_fraction"] < 0.5
                and not contact["center_over_contact_hull"]
            ):
                findings.append({"id": name, "kind": "limited_bottom_contact", **record})
            findings.extend(component_check(name, child, supporting))
        checks[name] = record
    return findings, checks


def mesh_contacts(bodies: dict) -> dict:
    """Use FCL for intersection pairs. Open furniture meshes do not yield reliable penetration depths."""
    cm = CollisionManager()
    for oid, m in bodies["furniture"].items():
        cm.add_object(f"obj::{oid}", m)
    for op, m in (bodies.get("leaves") or {}).items():
        cm.add_object(f"leaf::{op}", m)

    hit, names = cm.in_collision_internal(return_names=True, return_data=False)
    object_pairs, leaf_hits = set(), set()
    if hit:
        for a, b in names:
            ao, bo = a.startswith("obj::"), b.startswith("obj::")
            if ao and bo:
                object_pairs.add(frozenset((a[5:], b[5:])))
            elif ao ^ bo:  # object vs a closed leaf
                obj = (a if ao else b)[5:]
                leaf = (b if ao else a)[6:]
                leaf_hits.add((obj, leaf))
    return {"object_pairs": object_pairs, "leaf_hits": leaf_hits}


def _point_in_room(px: float, pz: float, walls: dict) -> bool:
    """Even-odd ray cast of a glb-plan point (x, z) against the wall loop (SHELL(x,y)→glb(x,-y))."""
    inside = False
    edges = [
        ((w["start"][0], -w["start"][1]), (w["end"][0], -w["end"][1]))
        for w in walls.values()
        if w.get("start") and w.get("end")
    ]
    for (x1, z1), (x2, z2) in edges:
        if (z1 > pz) != (z2 > pz):
            xin = x1 + (pz - z1) * (x2 - x1) / (z2 - z1)
            if px < xin:
                inside = not inside
    return inside


def check_all(bodies: dict, shell: dict) -> list[dict]:
    """Every furniture check, from the REAL meshes — no bounding boxes. Object↔object and
    object↔leaf come from FCL contact; wall penetration, containment and grounding from the actual
    vertices. Fixes are in the SHELL plane the model edits (SHELL(x,y)=glb(x,-z), height=glb y)."""
    fur = bodies["furniture"]
    contacts = mesh_contacts(bodies)
    findings: list[dict] = []

    for pair in contacts["object_pairs"]:
        a, b = sorted(pair)
        amin, amax = fur[a].bounds
        bmin, bmax = fur[b].bounds
        ox = min(amax[0], bmax[0]) - max(amin[0], bmin[0])
        oz = min(amax[2], bmax[2]) - max(amin[2], bmin[2])
        if ox <= oz:  # push b off a along the shallower-overlap axis
            sign = 1.0 if (bmin[0] + bmax[0]) >= (amin[0] + amax[0]) else -1.0
            gx, gz, depth = sign * ox, 0.0, ox
        else:
            sign = 1.0 if (bmin[2] + bmax[2]) >= (amin[2] + amax[2]) else -1.0
            gx, gz, depth = 0.0, sign * oz, oz
        sdx, sdy = (gx, -gz)
        findings.append(
            {
                "id": b,
                "kind": "object_clash",
                "with": a,
                "overlap_m": round(float(depth), 3),
                "world_dxdy": [round(sdx, 3), round(sdy, 3)],
            }
        )

    findings.extend(wall_penetrations(bodies, shell))

    for oid, opening in sorted(contacts["leaf_hits"]):
        findings.append(
            {
                "id": oid,
                "kind": "opening_blocked",
                "opening": opening,
                "detail": f"{oid} intersects {opening}'s closed leaf — move it clear of the opening",
            }
        )

    walls = shell.get("walls") or {}
    for oid, mesh in fur.items():
        center = mesh.bounds.mean(axis=0)
        if walls and not _point_in_room(center[0], center[2], walls):
            findings.append({"id": oid, "kind": "outside_room"})
    return findings


def wall_penetrations(
    bodies: dict, shell: dict, *, tol: float = 0.04, panel_only: bool = False
) -> list[dict]:
    """Check finite, opening-cut wall meshes on either side of internal partitions.

    A multi-room scan has furniture on both sides of partitions. A signed distance
    to an infinite wall half-space is therefore not a collision test. Require
    actual mesh contact with the opening-cut wall. The general overlap threshold
    is ``tol``. For thin upright panels, scale it to the wall-normal thickness.
    """
    wall_meshes = bodies["walls"]
    if not wall_meshes:
        return []

    manager = CollisionManager()
    for wid, mesh in wall_meshes.items():
        manager.add_object(wid, mesh)
    findings = []
    for oid, mesh in bodies["furniture"].items():
        hit, names = manager.in_collision_single(mesh, return_names=True)
        if not hit:
            continue
        best = None
        for wid in names:
            w = (shell.get("walls") or {}).get(wid)
            if not w:
                continue
            start, end = w["start"], w["end"]
            delta = np.array([end[0] - start[0], -(end[1] - start[1])])
            length = float(np.linalg.norm(delta))
            if length < 1e-6:
                continue
            normal = np.array([-delta[1], delta[0]]) / length
            furniture_d = mesh.vertices[:, [0, 2]] @ normal
            wall_d = wall_meshes[wid].vertices[:, [0, 2]] @ normal
            flo, fhi = float(furniture_d.min()), float(furniture_d.max())
            wlo, whi = float(wall_d.min()), float(wall_d.max())
            overlap = min(fhi, whi) - max(flo, wlo)
            threshold = tol
            if panel_only:
                # For an upright panel, a few millimetres can hide a large face.
                # Measure along this wall, so a diagonal room uses the same rule.
                thickness = fhi - flo
                width = np.ptp(mesh.vertices[:, [0, 2]] @ (delta / length))
                height = mesh.extents[1]
                if thickness > 0.2 * min(width, height) or wlo <= (fhi + flo) / 2 <= whi:
                    continue
                threshold = min(tol, max(0.002, 0.1 * thickness))
            if overlap <= threshold:
                continue
            # Separation is the smaller distance to either physical face.
            negative_move, positive_move = fhi - wlo, whi - flo
            direction = -normal if negative_move < positive_move else normal
            distance = min(negative_move, positive_move) + 0.002
            if best is None or overlap > best[1]:
                best = (wid, overlap, direction, distance)
        if best:
            wid, overlap, direction, distance = best
            dx, dy = (direction[0] * distance, -direction[1] * distance)
            findings.append(
                {
                    "id": oid,
                    "kind": "wall_clash",
                    "wall": wid,
                    "penetration_m": round(overlap, 3),
                    "world_dxdy": [round(dx, 3), round(dy, 3)],
                }
            )
    return findings


def inspect_contacts(
    meshes, parts, leaves, layout, nodes, expected, shell, *, component_check=disconnected_findings
):
    """Check rigid contacts on declared parents and collision pairs at the closed configuration."""
    if expected - set(nodes):
        raise ValueError(f"Published objects absent from graph: {sorted(expected - set(nodes))}")
    absent = set(nodes) - set(meshes)
    excluded = {
        name
        for name in absent
        if nodes[name].get("type") == "object" and nodes[name].get("level") is None
    }
    missing = expected - set(meshes) - excluded
    if missing:
        raise ValueError(f"Missing published meshes: {sorted(missing)}")
    rows = {row["id"]: row for row in layout["objects"]}
    support_findings, supports = check_supports(
        meshes, parts, layout, nodes, component_check=component_check
    )
    object_ids = {
        name for name, node in nodes.items() if node.get("type") == "object"
    } & meshes.keys()
    if not object_ids:
        raise ValueError("No modeled objects are present in the published scene")
    floor_names = {name for name, row in rows.items() if row.get("category") == "floor"}
    wall_names = {name for name, row in rows.items() if row.get("category") == "wall"}
    ceiling_names = {name for name, row in rows.items() if row.get("category") == "ceiling"}
    opening_names = {
        name for name, row in rows.items() if row.get("category") in ("door", "window", "opening")
    }
    background = {
        name
        for name, row in rows.items()
        if name in meshes
        and (name not in nodes or nodes[name].get("type") == "background")
        and name not in expected
        and row.get("category", "").lower() not in ("wall", "floor", "ceiling")
    }

    for name in background:
        target = rows[name].get("attached_to") or rows[name].get("rests_on")
        if target:
            if target not in meshes:
                support_findings.append(
                    {"id": name, "kind": "background_support_missing", "target": target}
                )
            else:
                manager = CollisionManager()
                manager.add_object(target, meshes[target])
                distance = float(manager.min_distance_single(meshes[name]))
                if not np.isfinite(distance) or distance > 0.01:
                    support_findings.append(
                        {
                            "id": name,
                            "kind": "background_attachment_gap",
                            "target": target,
                            "distance_m": distance,
                        }
                    )
    fixed = set(meshes) - object_ids - background

    bodies = {
        "furniture": {
            name: mesh
            for name, mesh in meshes.items()
            if name not in floor_names | wall_names | ceiling_names | opening_names
        },
        "walls": {name: meshes[name] for name in wall_names},
        "leaves": leaves,
    }
    current_walls = (shell or {}).get("walls")
    shell = {"objects": rows, "walls": current_walls or {}, "floor_z": None, "ceiling_z": None}

    if current_walls is None:
        shell["walls"] = {
            name: row.get("geometry", {})
            for name, row in nodes.items()
            if row.get("type") == "wall"
        }
    raw = check_all(bodies, shell)
    clashes, diagnostics = [], []
    failed_support = {row["id"] for row in support_findings}
    for finding in raw:
        a, b = finding["id"], finding.get("with")
        if finding["kind"] in ("outside_room", "floating", "sunk", "above_ceiling"):
            diagnostics.append(finding)
            continue
        if finding["kind"] == "object_clash" and a in fixed and b in fixed:
            continue
        child = (
            a
            if supports.get(a, {}).get("target") == b
            else b
            if supports.get(b, {}).get("target") == a
            else None
        )
        if finding["kind"] == "object_clash" and child is not None and child not in failed_support:
            continue
        clashes.append(finding)
    findings = support_findings + clashes
    return {
        "schema": "scene_contacts/1",
        "collision_policy": "static_closed_only",
        "passed": not findings,
        "findings": findings,
        "diagnostics": diagnostics,
        "support_checks": supports,
        "checked_objects": sorted(object_ids),
    }

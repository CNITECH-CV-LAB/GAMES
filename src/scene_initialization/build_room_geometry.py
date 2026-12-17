"""Construct the metric shell and index its furniture in Blender during assembly or recipe replay.

Derived from the LiteReality room assembler under Apache-2.0. The editable room exporter
embeds this module so the delivered Room.py uses the same geometry as initial assembly.
"""

import math
import re

import bpy
from mathutils import Matrix, Vector

COLL_SHELL = "Room_Shell"

BLANK_SHELL_SRGB = (0.62, 0.62, 0.62)

WALL_THICK = 0.10

PLACEABLE_CATS = {"table", "desk", "storage", "counter", "cabinet", "shelf"}


def set_camera_intrinsics(camera_data, width, height, fx, fy, cx, cy, sensor_width=36.0):
    """Set perspective lens and principal-point shifts from native pixel intrinsics."""
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.sensor_width = sensor_width
    camera_data.lens = fx * sensor_width / width
    camera_data.shift_x = (width / 2 - cx) / width
    camera_data.shift_y = (cy - height / 2) * (fx / fy) / width


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for coll in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights, bpy.data.images):
        for db in list(coll):
            if db.users == 0:
                coll.remove(db)
    for c in list(bpy.data.collections):
        if not c.objects and not c.children:
            bpy.data.collections.remove(c)


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    imported = [o for o in bpy.data.objects if o not in before]
    # Articulated assets (doors/windows) ship a closed->open animation. The assembled room must
    # hold the CLOSED/rest pose for bbox/placement (else a window swung open reads as ~4.8 m), so
    # evaluate frame 0 (closed). We KEEP the animation (do NOT clear it) so the clip survives into
    # the assembled Room.glb (export_animations=True) — the leaf stays closed at rest and plays on
    # demand in a viewer. Placement transforms the ROOT matrix only, so the leaf's local clip rides
    # along untouched.
    bpy.context.scene.frame_set(0)
    return imported


def get_or_make_collection(name):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def move_to_collection(obj, coll):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)


def mesh_descendants(obj):
    out, stack = [], [obj]
    while stack:
        o = stack.pop()
        if o != obj and o.get("room_id"):
            continue  # supported objects belong to their own handle, not their support's bounds
        if o.type == "MESH":
            out.append(o)
        stack.extend(o.children)
    return out


def world_bbox(meshes):
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for o in meshes:
        if o.type != "MESH":
            continue
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            for i in range(3):
                mn[i] = min(mn[i], w[i])
                mx[i] = max(mx[i], w[i])
    return mn, mx


def _floor_triangles(floors):
    """World-space XY triangles of the floor plate, for deciding which side of a wall is inside."""
    tris = []
    for f in floors:
        me = f.data
        for poly in me.polygons:
            vs = [(f.matrix_world @ me.vertices[i].co).xy for i in poly.vertices]
            for k in range(1, len(vs) - 1):
                tris.append((vs[0], vs[k], vs[k + 1]))
    return tris


def _on_floor(pt, tris):
    for a, b, c in tris:
        den = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y)
        if abs(den) < 1e-12:
            continue
        u = ((b.y - c.y) * (pt.x - c.x) + (c.x - b.x) * (pt.y - c.y)) / den
        v = ((c.y - a.y) * (pt.x - c.x) + (a.x - c.x) * (pt.y - c.y)) / den
        if u >= -1e-6 and v >= -1e-6 and u + v <= 1.0 + 1e-6:
            return True
    return False


def thicken_walls(walls, room_center, target=WALL_THICK, floor_tris=None):
    """Extrude each wall's OUTER face outward only, keeping the interior face
    where RoomPlan put it. Interior footprint is unchanged -> inside corners stay
    clean; the added thickness/overlap goes to the outside, out of view.

    Floor triangles determine the interior side even when a concave floor puts a wall
    across the room centroid. A floorless shell uses the centroid as its fallback.
    """
    n = 0
    for o in walls:
        vs = o.data.vertices
        if not vs:
            continue
        lo = [min(v.co[i] for v in vs) for i in range(3)]
        hi = [max(v.co[i] for v in vs) for i in range(3)]
        M3 = o.matrix_world.to_3x3()
        col = [M3.col[i].length for i in range(3)]
        world_ext = [(hi[i] - lo[i]) * col[i] for i in range(3)]
        t = min(range(3), key=lambda i: world_ext[i])  # wall-normal (thinnest)
        cur = world_ext[t]
        if cur < 1e-6 or cur >= target:
            continue
        add_local = (target - cur) / col[t]
        mid = (lo[t] + hi[t]) / 2.0
        axis_local = Vector((0.0, 0.0, 0.0))
        axis_local[t] = 1.0
        n_world = (M3 @ axis_local).normalized()
        centre = o.matrix_world.translation
        outward_plus = n_world.dot(centre - room_center) >= 0
        if floor_tris:
            probe = max(target, 0.05) * 2.0
            plus_in = _on_floor((centre + n_world * probe).xy, floor_tris)
            minus_in = _on_floor((centre - n_world * probe).xy, floor_tris)
            if plus_in != minus_in:  # one side is the room; grow away from it
                outward_plus = minus_in
        for v in vs:
            if outward_plus and v.co[t] > mid:
                v.co[t] += add_local
            elif (not outward_plus) and v.co[t] < mid:
                v.co[t] -= add_local
        o.data.update()
        n += 1
    return n


def box_frame(box):
    """(center, up, wdir, ddir, W, D, H) of a box's world OBB."""
    cols = [box.matrix_world.to_3x3().col[i] for i in range(3)]
    L = [c.length for c in cols]
    vert = max(range(3), key=lambda i: abs(cols[i].normalized().z))
    horis = [i for i in range(3) if i != vert]
    # box-LOCAL X = width, Y = depth — keep that order (the box already carries the
    # RoomPlan yaw). Do NOT reorder by length: doing so flips the orientation of any
    # object whose depth > width. Orientation must come from the box, not aspect ratio.
    wi, di = horis[0], horis[1]
    up = cols[vert].normalized()
    if up.z < 0:
        up = -up
    wdir = Vector((cols[wi].x, cols[wi].y, 0.0))
    if wdir.length < 1e-6:
        wdir = Vector((1.0, 0.0, 0.0))
    wdir.normalize()
    return box.matrix_world.translation.copy(), up, wdir, up.cross(wdir), L[wi], L[di], L[vert]


def srgb_to_linear(c):
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c)


class RoomGeometry:
    """Construct shell meshes and register world-space handles using the owning room conventions."""

    def _box_obj(self, name, center, xd, xl, yd, yl, zl):
        """One box: a unit cube, axis-aligned in local space, scaled and rotated into world by a
        matrix. xd/yd are the horizontal direction vectors; xl/yl/zl the lengths along x, y and
        vertical. box_frame can recover the OBB from these."""
        me = self.unit_cube_mesh(name)
        ob = bpy.data.objects.new(name, me)
        ob.matrix_world = Matrix(
            (
                (xd.x * xl, yd.x * yl, 0.0, center[0]),
                (xd.y * xl, yd.y * yl, 0.0, center[1]),
                (0.0, 0.0, zl, center[2]),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        bpy.context.scene.collection.objects.link(ob)
        return ob

    def _build_shell_from_compact(self, S):
        """Rebuild the geometry from the semantic SHELL: walls as start/end points, openings as
        wall + offset + width/height + sill, objects as centre + size + yaw."""
        fz, cz = S["floor_z"], S["ceiling_z"]
        H = cz - fz
        imported = []

        def wall_dirs(w):
            s = Vector((w["start"][0], w["start"][1], 0.0))
            e = Vector((w["end"][0], w["end"][1], 0.0))
            d = e - s
            ln = d.length
            d = d.normalized() if ln > 1e-9 else Vector((1.0, 0.0, 0.0))
            return s, e, d, Vector((-d.y, d.x, 0.0)), ln

        for name, w in S["walls"].items():  # walls: a thin box, thickened afterwards
            s, e, d, n, ln = wall_dirs(w)
            mid = (s + e) / 2
            th = max(w.get("thickness", 0.001), 0.001)
            imported.append(self._box_obj(name, (mid.x, mid.y, (fz + cz) / 2), d, ln, n, th, H))

        for name, od in S["objects"].items():  # object boxes: centre / size / yaw
            r = math.radians(od["yaw"])
            xd = Vector((math.cos(r), math.sin(r), 0.0))
            yd = Vector((-math.sin(r), math.cos(r), 0.0))
            sz = od["size"]
            imported.append(self._box_obj(name, od["center"], xd, sz[0], yd, sz[1], sz[2]))

        mapping = {}
        for name, op in S[
            "openings"
        ].items():  # openings: offset along wall + size + sill -> cutter box
            wall = op["wall"]
            if wall not in S["walls"]:
                continue
            s, e, d, n, ln = wall_dirs(S["walls"][wall])
            pos = s + d * op["offset"]
            zc = fz + op["sill"] + op["height"] / 2.0
            imported.append(
                self._box_obj(name, (pos.x, pos.y, zc), d, op["width"], n, 0.02, op["height"])
            )
            mapping[name] = wall

        if S.get("floor"):  # the floor polygon, kept faithful
            f = S["floor"]
            me = bpy.data.meshes.new("Floor0")
            # Pixel-derived floor outlines may be clockwise and concave. An upward-facing
            # triangulated surface is required by the support ray tests, including at recesses.
            from mathutils.geometry import tessellate_polygon

            verts = [Vector(v) for v in f["verts"]]
            triangles = []
            for face in f["faces"]:
                boundary = [verts[i] for i in face]
                for i, j, k in tessellate_polygon([boundary]):
                    a, b, c = boundary[i], boundary[j], boundary[k]
                    if (b - a).cross(c - a).z < 0:
                        j, k = k, j
                    triangles.append((face[i], face[j], face[k]))
            me.from_pydata(verts, [], triangles)
            me.update()
            ob = bpy.data.objects.new("Floor0", me)
            bpy.context.scene.collection.objects.link(ob)
            imported.append(ob)

        rm = S.get("root_matrix")
        if rm:  # lets measure_C recover the camera calibration
            root = bpy.data.objects.new("room", None)
            root.matrix_world = Matrix((rm[0:4], rm[4:8], rm[8:12], rm[12:16]))
            bpy.context.scene.collection.objects.link(root)

        print(
            f"  shell <- SHELL(compact): {len(S['walls'])} walls, {len(S['openings'])} "
            f"openings, {len(S['objects'])} objects (no usdz)"
        )
        return imported, mapping

    def _wrap_handle(self, name, cat, roots, all_objs, coll, source=None):
        """Create a named empty parent for an asset and move it into a collection."""
        handle = bpy.data.objects.new(name, None)
        handle.empty_display_size = 0.1
        handle["room_id"] = name
        handle["category"] = cat
        if source:
            handle["source_glb"] = source
        coll.objects.link(handle)
        for r in roots:
            r.parent = handle
            r.matrix_parent_inverse = handle.matrix_world.inverted()
        for o in all_objs:
            move_to_collection(o, coll)
        return handle

    def _flatten_shell(self):
        """Bake the USD import hierarchy away: unparent the shell meshes (keeping
        world transform) and delete the leftover RoomPlan group empties, leaving a
        flat, readable graph — shell meshes + named asset handles + cameras."""
        shell = get_or_make_collection(COLL_SHELL)
        for o in [
            o
            for o in bpy.data.objects
            if o.type == "MESH" and re.match(r"(Wall|Floor)\d+$", o.name)
        ]:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
            move_to_collection(o, shell)

        def managed(o):  # asset-internal empties have a handle ancestor
            p = o
            while p:
                if p.get("room_id"):
                    return True
                p = p.parent
            return False

        for o in list(bpy.data.objects):
            if o.type == "EMPTY" and not managed(o):
                bpy.data.objects.remove(o, do_unlink=True)
        for c in list(bpy.data.collections):
            if not c.objects and not c.children:
                bpy.data.collections.remove(c)

    def _apply_blank_shell(self):
        """The blank baseline: a single neutral-grey material on every Wall*/Floor0,
        no ceiling, no textures. Wall/floor/ceiling materials are the harness's job,
        so this deterministic baseline is deliberately blank + identical across scenes."""
        mat = self._solid_mat("Shell_Blank", BLANK_SHELL_SRGB, rough=0.9)
        n = 0
        for o in bpy.data.objects:
            if o.type == "MESH" and (re.match(r"Wall\d+$", o.name) or o.name == "Floor0"):
                o.data.materials.clear()
                o.data.materials.append(mat)
                n += 1
        return n

    def _solid_mat(self, name, srgb, rough=0.5, metal=0.0):
        mat = bpy.data.materials.get(name)
        if mat is not None:
            return mat
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        b = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
        lin = srgb_to_linear(srgb)
        b.inputs["Base Color"].default_value = (*lin, 1.0)
        b.inputs["Roughness"].default_value = rough
        if "Metallic" in b.inputs:
            b.inputs["Metallic"].default_value = metal
        return mat

    def _register(
        self,
        rid,
        cat,
        meshes,
        source=None,
        handle=None,
        rests_on=None,
        attached_to=None,
        support_part=None,
    ):
        mn, mx = world_bbox(meshes)
        self.objects[rid] = {
            "id": rid,
            "category": cat,
            "handle": handle or rid,
            "center": [round((mn[i] + mx[i]) / 2, 4) for i in range(3)],
            "bbox_min": [round(mn[i], 4) for i in range(3)],
            "bbox_max": [round(mx[i], 4) for i in range(3)],
            "size": [round(mx[i] - mn[i], 4) for i in range(3)],
            "top_z": round(mx.z, 4),
            "placeable_surface": cat in PLACEABLE_CATS,
            "rests_on": rests_on,
            "attached_to": attached_to,
            "support_part": support_part,
            "source_glb": source,
        }

    def index(self):
        """(Re)build the object registry from the live scene graph."""
        self.objects = {}
        for o in bpy.data.objects:  # shell meshes
            if o.type == "MESH" and re.match(r"(Wall|Floor|Ceiling)\d+$", o.name):
                self._register(o.name, self.category_of(o.name), [o])
        for o in bpy.data.objects:  # asset handles
            if o.type == "EMPTY" and o.get("room_id"):
                self._register(
                    o["room_id"],
                    o.get("category", self.category_of(o.name)),
                    mesh_descendants(o),
                    source=o.get("source_glb"),
                    handle=o.name,
                    rests_on=o.get("rests_on"),
                    attached_to=o.get("attached_to"),
                    support_part=o.get("support_part"),
                )
        return self.objects

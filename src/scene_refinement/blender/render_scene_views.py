"""Build and render calibrated room views in Blender."""

import json
import math
import os
import re
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector


# --------------------------------------------------------------------------- #
# Build the room.py scene
# --------------------------------------------------------------------------- #
def build_scene(scan_dir=None, assets_dir=None, out_dir=None):
    """Execute room.py to build the assembled scene + cameras, and return the
    RoomScene instance (room.py's global ``ROOM``)."""
    root = os.getcwd()
    room_py = os.environ.get("SB_ROOM_PY") or os.path.join(root, "room.py")
    if not os.path.isfile(room_py):
        raise SystemExit(f"room.py not found at {room_py}")

    out_dir = out_dir or os.path.join(root, "run", "room_render")
    os.makedirs(out_dir, exist_ok=True)
    out_glb = os.path.join(out_dir, "room.glb")

    # room.py reads scan_dir / assets_dir / out_glb positionally from argv after
    # "--" (an empty entry is taken literally, not as "use default"), so resolve
    # real paths here.
    assets_dir = assets_dir or os.path.join(root, "input", "assets")

    ns = {"__file__": room_py, "__name__": "room_py_exec"}
    argv = ["room.py", "--", scan_dir, assets_dir, out_glb]

    saved = sys.argv
    sys.argv = argv
    try:
        with open(room_py) as fh:
            code = compile(fh.read(), room_py, "exec")
        exec(code, ns)  # builds the scene -> ns["ROOM"]
    finally:
        sys.argv = saved

    scene = ns.get("ROOM")
    if scene is None:
        raise SystemExit("room.py did not produce a ROOM scene")
    return scene


# --------------------------------------------------------------------------- #
# Render setup
# --------------------------------------------------------------------------- #
# Use Cycles for comparable background previews.
# Apply preview settings only in memory and fail when Cycles is unavailable.
def _set_engine(want: str) -> str:
    if want.upper() != "CYCLES":
        raise ValueError("Room previews require the CYCLES engine")
    bpy.context.scene.render.engine = "CYCLES"
    return bpy.context.scene.render.engine


# Set the Cycles CPU quality and optional diagnostic lighting for structural previews.
# These samples and temporary lights only affect the in-memory preview.
# Appearance evaluation uses its own lighting-preserving renderer.
def setup_render(
    engine="CYCLES",
    light=True,
    ambient=0.6,
    sun_energy=3.0,
    view_transform="Standard",
    exposure=0.0,
    film_exposure=1.0,
    samples=None,
):
    """Configure the render: colour management, lighting rig, engine + quality, so the room.py
    scene renders (room.py builds geometry only). Safe to call once per session.

    view_transform: MATCH the capture photos' colour domain ("Standard" ≈ sRGB JPEG; "Filmic"/"AgX"
                    for wider-gamut sources). film_exposure is a scene-linear pre-tonemap gain.
    samples: Cycles sample cap; None → 64, consistent with appearance observation quality.
    """
    sc = bpy.context.scene
    eng = _set_engine(engine)

    if light:
        world = sc.world or bpy.data.worlds.new("World")
        sc.world = world
        world.use_nodes = True
        bg = world.node_tree.nodes.get("Background")
        if bg is None:
            bg = world.node_tree.nodes.new("ShaderNodeBackground")
        bg.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs[1].default_value = ambient
        if not any(o.type == "LIGHT" for o in bpy.data.objects):
            ld = bpy.data.lights.new("SunKey", "SUN")
            ld.energy = sun_energy
            try:
                ld.angle = math.radians(3.0)  # soft shadows
            except Exception:
                pass
            sun = bpy.data.objects.new("SunKey", ld)
            sc.collection.objects.link(sun)
            sun.rotation_euler = (math.radians(50), 0.0, math.radians(35))

    # Fail on invalid settings rather than silently rendering with a previous engine.
    sc.cycles.device = "CPU"
    sc.cycles.samples = 64 if samples is None else samples
    sc.cycles.seed = 0
    sc.cycles.use_animated_seed = False
    sc.cycles.adaptive_threshold = 0.005
    sc.cycles.time_limit = 0
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.view_settings.view_transform = view_transform
    sc.view_settings.exposure = exposure
    sc.cycles.film_exposure = film_exposure
    return eng


def camera_indices():
    """Frame indices of the built ARKit cameras (cam_NNNNN), sorted."""
    idx = []
    for obj in bpy.data.objects:
        if obj.name.startswith("cam_") and obj.name[4:].isdigit():
            idx.append(int(obj.name[4:]))
    return sorted(idx)


# --------------------------------------------------------------------------- #
# Upright output: rotate the render 90 deg clockwise (portrait-held capture)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Agent-facing scene description (what each view looks at + how to edit it)
# --------------------------------------------------------------------------- #
_STATIC_CATS = {"wall", "floor", "ceiling"}


def edit_affordances(rec):
    """The edits that make sense for this object, by category + flags — the
    handle + legal moves an agent needs. Actual ops live on RoomScene / room.py."""
    cat = rec["category"]
    if cat in _STATIC_CATS:
        return ["recolor", "retexture"]
    if cat == "door":
        ops = ["articulate(open/close)", "swap_glb", "recolor"]
    elif cat == "window":
        ops = ["swap_glb", "recolor", "blinds(open/close)"]
    else:
        ops = ["move_xy", "rotate_z", "scale", "swap_glb", "recolor"]
    if rec.get("placeable_surface"):
        ops.append(f"place_on_top(z={rec['top_z']})")
    return ops


def _obj_to_id(obj):
    """Map a ray-hit Blender object to a registry id (walk up to the handle)."""
    o = obj
    while o is not None:
        if o.get("room_id"):
            return o["room_id"]
        if re.match(r"(Wall|Floor)\d+$", o.name):
            return o.name
        o = o.parent
    return obj.name if obj else None


def _bbox_corners(rec):
    lo, hi = rec["bbox_min"], rec["bbox_max"]
    return [
        Vector((lo[0] if i & 1 else hi[0], lo[1] if i & 2 else hi[1], lo[2] if i & 4 else hi[2]))
        for i in range(8)
    ]


_PTS_CACHE = {}


def _object_world_points(rec, cap=600):
    """Sampled world-space mesh vertices of an object (cached) for a tight
    silhouette box. Falls back to bbox corners if it has no mesh."""
    rid = rec["id"]
    if rid in _PTS_CACHE:
        return _PTS_CACHE[rid]
    deps = bpy.context.evaluated_depsgraph_get()
    handle = bpy.data.objects.get(rec["handle"])
    meshes, stack = [], ([handle] if handle else [])
    while stack:
        o = stack.pop()
        if o.type == "MESH":
            meshes.append(o)
        stack.extend(o.children)
    pts = []
    for o in meshes:
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        mat, vs = o.matrix_world, me.vertices
        step = max(1, len(vs) // cap)
        for i in range(0, len(vs), step):
            pts.append(mat @ vs[i].co.copy())
        ev.to_mesh_clear()
    _PTS_CACHE[rid] = pts or _bbox_corners(rec)
    return _PTS_CACHE[rid]


def describe_view(scene, frame_index):
    """Agent-facing description of capture view <frame_index>: what the camera
    looks at, the visible editable objects (where in the UPRIGHT image, distance,
    state) and what is out of frame. Image coordinates start at the top-left of the saved capture render."""
    sc = bpy.context.scene
    cam = bpy.data.objects.get(f"cam_{frame_index:05d}")
    if cam is None:
        return None
    deps = bpy.context.evaluated_depsgraph_get()
    origin = cam.matrix_world.translation.copy()
    cam_inv = cam.matrix_world.inverted()
    near = cam.data.clip_start or 0.01

    forward = -(cam.matrix_world.to_3x3().col[2]).normalized()
    look = None
    hit, loc, _n, _i, hobj, _m = sc.ray_cast(deps, origin, forward)
    if hit:
        look = {"id": _obj_to_id(hobj), "dist": round((loc - origin).length, 2)}

    visible = []
    for rid, rec in scene.objects.items():
        center = Vector(rec["center"])
        if rec["category"] in ("floor", "ceiling"):
            # Large planes with only sparse perimeter vertices (often occluded by
            # furniture) — a vertex-based occlusion test over-drops them, and cross-room
            # floor/ceiling ghosting is rare. Keep centre projection.
            cu = world_to_camera_view(sc, cam, center)
            if cu.z <= 0 or not (0.0 <= cu.x <= 1.0 and 0.0 <= cu.y <= 1.0):
                continue
            lx, ly = cu.x, 1.0 - cu.y
            bbox = (lx, ly, lx, ly)
        else:
            # Walls + furniture: keep the mesh points that are on-screen AND not occluded
            # by a nearer surface, label at the centroid of those. This is the fix for
            # multi-room scans — a WALL hidden behind another room's wall used to be
            # labelled (walls were centre-projected with no occlusion test). A partly
            # hidden object still gets a label, on the part you can actually see.
            allp = _object_world_points(rec)
            samp = allp[:: max(1, len(allp) // 40)]
            seen = []
            for p in samp:
                if (cam_inv @ p).z >= -near:
                    continue  # behind the camera
                co = world_to_camera_view(sc, cam, p)
                if not (0.0 <= co.x <= 1.0 and 0.0 <= co.y <= 1.0):
                    continue  # off-screen
                d = p - origin
                r = sc.ray_cast(deps, origin, d.normalized())
                if (not r[0]) or (r[1] - origin).length >= d.length - 0.05:
                    seen.append((co.x, 1.0 - co.y))
            if len(seen) < max(2, len(samp) // 12):
                continue  # not enough of it is visible (occluded/off-screen)
            lx = sum(s[0] for s in seen) / len(seen)
            ly = sum(s[1] for s in seen) / len(seen)
            xs, ys = [s[0] for s in seen], [s[1] for s in seen]
            bbox = (min(xs), min(ys), max(xs), max(ys))  # visible extent (rotated x,y)
        visible.append(
            {
                "id": rid,
                "category": rec["category"],
                "label_pct": [round(lx * 100, 1), round(ly * 100, 1)],
                "bbox_pct": [round(v * 100, 1) for v in bbox],  # x0,y0,x1,y1 of visible extent
                "dist_m": round((center - origin).length, 2),
                "edits": edit_affordances(rec),
            }
        )
    visible.sort(key=lambda d: d["dist_m"])
    return {
        "frame": f"frame_{frame_index:05d}",
        "camera_pos": [round(v, 3) for v in origin],
        "looking_at": look,
        "visible": visible,
    }


# --------------------------------------------------------------------------- #
# Render loop + timing
# --------------------------------------------------------------------------- #
# Render calibrated cameras and preserve the original image orientation and frame inventory.
# The caller checks that every requested frame was written.
def render_room_from_cameras(scene, out_dir, frames):
    """Render the selected native cameras and record visibility in saved-image coordinates."""
    os.makedirs(out_dir, exist_ok=True)
    engine = setup_render()
    if not getattr(scene, "objects", None):
        scene.index()
    descriptions = []
    for frame in frames:
        scene.render_from(frame, os.path.join(out_dir, f"frame_{frame:05d}.png"))
        descriptions.append(describe_view(scene, frame))
    with open(os.path.join(out_dir, "render_manifest.json"), "w") as stream:
        json.dump(
            dict(
                engine=engine,
                upright_resolution=[scene.render_w, scene.render_h],
                rotated_cw=False,
                frames=descriptions,
            ),
            stream,
            indent=2,
        )


def render_surfaces(scan_dir, assets, out_dir, target=None):
    """Render rectified wall, floor and ceiling views in the current Blender process."""
    os.makedirs(out_dir, exist_ok=True)
    scene = build_scene(scan_dir, assets, out_dir)
    setup_render(engine="CYCLES", light=True)
    sc = bpy.context.scene
    sc.view_settings.exposure = -1.0

    FURN_CATS = {
        "chair",
        "table",
        "sofa",
        "bed",
        "stool",
        "bench",
        "desk",
        "television",
        "monitor",
        "lamp",
        "plant",
        "rug",
        "appliance",
    }
    FURN_NAME = (
        "chair",
        "table",
        "sofa",
        "bed",
        "stool",
        "bench",
        "desk",
        "television",
        "monitor",
        "lamp",
        "plant",
        "chaircluster",
    )
    catmap = {}
    for rid, rec in getattr(scene, "objects", {}).items():
        h = bpy.data.objects.get(rec.get("handle"))
        if not h:
            continue
        stk = [h]
        while stk:
            x = stk.pop()
            stk += list(x.children)
            catmap[x.name] = rec.get("category")

    def is_wallpart(o):
        return bool(re.match(r"Wall\d+(_|$)", o.name))  # solid wall OR glazing/frame component

    def is_floor(o):
        return bool(re.match(r"Floor\d+$", o.name))

    def is_ceil(o):
        return bool(
            re.match(r"Ceiling\d+$", o.name)
        )  # the surface only; Ceiling_Vent0 etc. are fixtures

    def _lineage_colls(o):
        """Collection names of the object AND all its ancestors (imported GLB children are meshes
        named geometry_* whose only reliable classification is the Furniture/Openings collection)."""
        names = set()
        a = o
        while a is not None:
            try:
                names |= {c.name for c in a.users_collection}
            except Exception:
                pass
            a = a.parent
        return names

    def is_furn(o):
        cols = _lineage_colls(o)
        if "Furniture" in cols:
            return True  # chairs/tables/etc — NEVER drawn on a wall ortho
        if "Openings" in cols:
            return False  # doors/windows stay visible on their wall
        return (catmap.get(o.name) in FURN_CATS) or any(k in o.name.lower() for k in FURN_NAME)

    def own_verts(o):
        if o.type != "MESH" or not o.data.vertices:
            return None
        mw = o.matrix_world
        return np.array([list(mw @ v.co) for v in o.data.vertices])

    def face_normal(o):
        me = o.data
        if not me.polygons:
            return None
        p = max(me.polygons, key=lambda f: f.area)
        n = np.array(o.matrix_world.to_3x3() @ p.normal, float)
        return n / (np.linalg.norm(n) + 1e-9)

    def axes(V):
        c = V.mean(0)
        cc = V - c
        _, _, vh = np.linalg.svd(cc, full_matrices=False)
        return c, vh, np.array([np.ptp(cc @ a) for a in vh])

    def center_of(o):
        V = own_verts(o)
        return V.mean(0) if V is not None else np.array(o.matrix_world.translation)

    def group_verts(group):
        Vs = [own_verts(o) for o in group]
        Vs = [v for v in Vs if v is not None]
        return np.vstack(Vs) if Vs else None

    def group_normal(group):  # wall normal = thinnest PCA axis of the
        V = group_verts(group)  # whole group (robust for thin/glazed walls
        if V is None or len(V) < 3:  # where the largest face is a mullion side)
            return np.array([0.0, 0.0, 1.0])
        _, ax, ext = axes(V)
        return ax[int(np.argmin(ext))]

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    # a wall = the GROUP of all Wall<N>* meshes (solid wall + glazing/mullions/jambs/openings)
    wall_idx = sorted(
        {int(re.match(r"Wall(\d+)", o.name).group(1)) for o in meshes if is_wallpart(o)}
    )
    wall_groups = {N: [o for o in meshes if re.match(rf"Wall{N}(_|$)", o.name)] for N in wall_idx}
    floors = [o for o in meshes if is_floor(o)]
    ceils = [o for o in meshes if is_ceil(o)]
    surfaces = (
        [(f"Wall{N}", wall_groups[N], "wall") for N in wall_idx]
        + [(o.name, [o], "floor") for o in floors]
        + [(o.name, [o], "ceiling") for o in ceils]
    )
    fixtures = [
        o
        for o in meshes
        if not is_wallpart(o) and not is_floor(o) and not is_ceil(o) and not is_furn(o)
    ]

    allc = np.mean([center_of(o) for o in meshes], axis=0)
    fl = floors[0] if floors else None
    up = face_normal(fl) if fl is not None else np.array([0.0, 0.0, 1.0])
    if up is None:
        up = np.array([0.0, 0.0, 1.0])
    if fl is not None and np.dot(allc - center_of(fl), up) < 0:
        up = -up

    def floor_u_axis(mesh, n):
        """Match room_pipeline: u = LONGEST horizontal boundary edge of the floor outline
        (follows a wall), NOT a PCA axis (which picks an ambiguous diagonal on square rooms)."""
        me = mesh.data
        mw = mesh.matrix_world
        from collections import Counter

        ec = Counter()
        for p in me.polygons:
            for ek in p.edge_keys:
                ec[ek] += 1
        bnd = [ek for ek, cc in ec.items() if cc == 1] or list(ec.keys())
        best, u = 0.0, None
        for a, b in bnd:
            d = np.array(mw @ me.vertices[a].co) - np.array(mw @ me.vertices[b].co)
            d = d - np.dot(d, n) * n  # horizontal component (in plane)
            L = np.linalg.norm(d)
            if L > best:
                best, u = L, d / L
        if u is None:
            u = np.array([1.0, 0.0, 0.0])
        if abs(u[0]) >= abs(u[1]):  # room_pipeline sign rule (Blender axes)
            if u[0] < 0:
                u = -u
        elif u[1] > 0:
            u = -u
        return u

    # floor u/v: prefer room_pipeline's EXACT axes (USD Y-up) -> Blender, so the render orientation
    # is IDENTICAL to the stitch. R:(x,y,z)_usd -> (x,-z,y)_blender (proper rotation, det=1).
    def usd_to_blender(d):
        return np.array([d[0], -d[2], d[1]], float)

    FLOOR_UV = None
    _uv_path = os.environ.get("SB_SURF_UV")
    if _uv_path and os.path.exists(_uv_path):
        j = json.load(open(_uv_path))
        hor = usd_to_blender(j["u"])
        hor /= np.linalg.norm(hor) + 1e-9
        vert = usd_to_blender(j["v"])
        vert /= np.linalg.norm(vert) + 1e-9
        FLOOR_UV = (hor, vert)
    else:
        for name, group, k in surfaces:  # fallback: longest-edge in Blender
            if k == "floor":
                nf = group_normal(group)
                if np.dot(allc - group_verts(group).mean(0), nf) < 0:
                    nf = -nf
                u = floor_u_axis(group[0], nf)
                v = np.cross(nf, u)
                v /= np.linalg.norm(v) + 1e-9
                FLOOR_UV = (u, v)
                break

    # interior reference for WALL normals: mean of the wall-group centres — the same
    # convention Room.py's _WallFrame uses to place fixtures. The all-object centroid
    # can land just behind a short nook wall (e.g. a kitchen pillar face), flipping
    # the ortho camera to the back of the wall and hiding every fixture on it.
    _wall_ctrs = [
        group_verts(g).mean(0)
        for _n, g, _k in surfaces
        if _k == "wall" and group_verts(g) is not None
    ]
    wallc = np.mean(_wall_ctrs, axis=0) if _wall_ctrs else allc

    def plane_of(group, kind):
        V = group_verts(group)
        c = V.mean(0)
        n = group_normal(group)
        ref = wallc if kind == "wall" else allc
        if np.dot(ref - c, n) < 0:  # normal -> into the room
            n = -n
        if kind == "wall":
            vert = up - np.dot(up, n) * n  # image-up = world-up in the plane
            vert = vert / (np.linalg.norm(vert) + 1e-9)
            hor = np.cross(vert, n)
            hor /= np.linalg.norm(hor) + 1e-9
        else:  # floor/ceiling: room_pipeline u/v
            if FLOOR_UV is not None:
                hor, vert = FLOOR_UV
            else:
                hor = floor_u_axis(group[0], n)
                vert = np.cross(n, hor)
                vert /= np.linalg.norm(vert) + 1e-9
        cc = V - c
        return c, n, vert, hor, float(np.ptp(cc @ hor)), float(np.ptp(cc @ vert))

    planes = {name: plane_of(group, k) for name, group, k in surfaces}

    # associate each fixture to the surface it sits on
    on_surf = {name: [] for name, _, _ in surfaces}
    for fx in fixtures:
        fc = center_of(fx)
        best = None
        for name, group, _ in surfaces:
            c, n, vert, hor, w, h = planes[name]
            d = np.dot(fc - c, n)
            u = abs(np.dot(fc - c, hor))
            v = abs(np.dot(fc - c, vert))
            # generous window: fixtures can be slightly embedded in the wall (negative d) or stand
            # off it (radiators/shelves) — missing one on the ortho makes the before/after useless.
            if -0.45 < d < 0.9 and u < w / 2 + 0.35 and v < h / 2 + 0.35:
                if best is None or d < best[1]:
                    best = (name, d)
        if best:
            on_surf[best[0]].append(fx.name)

    fxmap = {f.name: f for f in fixtures}
    cam_d = bpy.data.cameras.new("ortho")
    cam_d.type = "ORTHO"
    cam_d.clip_start = 0.05
    cam_d.clip_end = 20
    cam = bpy.data.objects.new("ortho", cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    DIST = 3.0
    flips = {}
    for name, group, kind in surfaces:
        if target and name != target:
            continue
        V = group_verts(group)
        if V is None:
            continue
        for m in meshes:
            m.hide_render = True
        for g in group:
            g.hide_render = False
        keep = set(on_surf[name])
        for fn in keep:
            fxmap[fn].hide_render = False
        c, n, vert, hor, w, h = planes[name]
        if kind == "wall" and (w < 0.35 or h < 0.35):  # degenerate/sliver wall from stage-2 edits
            print(f"skip {name} [wall] degenerate {w:.2f}x{h:.2f}")
            continue
        P = [V] + [own_verts(fxmap[fn]) for fn in keep]
        P = np.vstack([p for p in P if p is not None])
        u = (P - c) @ hor
        vv = (P - c) @ vert
        umid, vmid = (u.min() + u.max()) / 2, (vv.min() + vv.max()) / 2
        W, H = max(u.max() - u.min(), 0.1), max(vv.max() - vv.min(), 0.1)
        cam_center = Vector(c + umid * hor + vmid * vert)
        Z = Vector(n).normalized()
        Y = Vector(vert).normalized()
        X = Y.cross(Z).normalized()
        if kind == "wall":
            flips[name] = {"sflip": bool(X.x < 0), "rflip": False}
        elif kind == "floor":
            flips[name] = {"sflip": False, "rflip": False}
        else:  # ceiling: viewed from below -> render mirrored vs stitch u-layout
            flips[name] = {"sflip": False, "rflip": True}
        rot = Matrix(((X.x, Y.x, Z.x), (X.y, Y.y, Z.y), (X.z, Y.z, Z.z)))
        cam.matrix_world = Matrix.Translation(cam_center + Z * DIST) @ rot.to_4x4()
        cam_d.ortho_scale = max(W, H) * 1.02
        asp = W / max(H, 1e-3)
        base = 760
        sc.render.resolution_x = int(base * asp) if asp >= 1 else base
        sc.render.resolution_y = base if asp >= 1 else int(base / asp)
        sc.render.filepath = os.path.join(out_dir, f"{name}_ortho.png")
        bpy.ops.render.render(write_still=True)
        print(
            f"rendered {name} [{kind}]  {W:.2f}x{H:.2f}  parts={len(group)} fixtures={len(keep)}  flip={flips[name]}"
        )
    open(os.path.join(out_dir, "orient.json"), "w").write(json.dumps(flips))
    print("ORTHO DONE")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    if args[:1] == ["--surfaces"]:
        render_surfaces(*args[1:])
    else:
        room_py, scan, assets, out, indices = args
        os.environ["SB_ROOM_PY"] = room_py
        scene = build_scene(scan, assets, out)
        frames = list(map(int, indices.split(",")))
        if not frames or not set(frames) <= set(camera_indices()):
            raise ValueError(f"Unknown capture frames: {frames}")
        render_room_from_cameras(scene, out, frames)
    sys.stdout.flush()

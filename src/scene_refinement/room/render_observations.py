"""Select calibrated capture cameras and render the current editable room beside its observations."""

import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .rebuild_room import read_shell, render_assets


@dataclass
class WallPlane:
    """An oriented, rectified wall surface: a frame + metric size."""

    name: str
    center: np.ndarray  # world-space center (3,)
    u_axis: np.ndarray  # unit horizontal axis (3,), +x-ish
    v_axis: np.ndarray  # unit vertical axis (3,), +up
    normal: np.ndarray  # unit outward normal (3,)
    width_m: float
    height_m: float


def wall_planes_from_shell(shell: dict) -> list[WallPlane]:
    """Build wall planes from LiteReality's compact Z-up ``SHELL`` representation.

    ScanNet++ uses a compatibility USDZ only for the room-ops contract; its actual validated
    walls live in ``Room.py``'s SHELL.  SHELL is Z-up (x, y, z-up), while the capture cameras and
    native RoomPlan parser are USD Y-up (x, y-up, z).  The conversion below applies the same
    root-frame mapping used by room export: ``(x, y, z)_shell -> (x, z, -y)_usd``.
    """
    if not isinstance(shell, dict):
        return []
    walls = shell.get("walls") or {}
    if not isinstance(walls, dict):
        return []
    floor_z = float(shell.get("floor_z", 0.0))
    ceiling_z = float(shell.get("ceiling_z", floor_z + 2.4))
    default_height = max(ceiling_z - floor_z, 0.2)
    planes: list[WallPlane] = []
    for name, wall in walls.items():
        if not str(name).startswith("Wall") or not isinstance(wall, dict):
            continue
        try:
            start = np.asarray(wall["start"], dtype=float).reshape(2)
            end = np.asarray(wall["end"], dtype=float).reshape(2)
            delta = end - start
            width = float(np.linalg.norm(delta))
            if width < 1e-6:
                continue
            along = delta / width
            height = max(float(wall.get("height", default_height)), 0.2)
            # shell plan coordinates (x, y) and vertical z -> USD world (x, y, z).
            center = np.array(
                [(start[0] + end[0]) / 2.0, floor_z + height / 2.0, -(start[1] + end[1]) / 2.0],
                dtype=float,
            )
            u_axis = np.array([along[0], 0.0, -along[1]], dtype=float)
            v_axis = np.array([0.0, 1.0, 0.0], dtype=float)
            normal = np.cross(u_axis, v_axis)
            planes.append(WallPlane(str(name), center, u_axis, v_axis, normal, width, height))
        except (KeyError, TypeError, ValueError):
            continue
    planes.sort(key=lambda p: p.name)
    return planes


def load_frame_calibration(json_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(json_path.read_text())
    intrinsics = np.array(data["intrinsics"], dtype=float).reshape(3, 3)
    pose = np.array(data["cameraPoseARFrame"], dtype=float).reshape(4, 4)
    return intrinsics, pose


def world_to_camera(points: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
    homo = np.c_[np.nan_to_num(points), np.ones(len(points))]
    cam_from_world = np.nan_to_num(np.linalg.inv(camera_pose))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        cam = (cam_from_world @ homo.T).T[:, :3]
    cam[~np.isfinite(cam)] = np.nan
    return cam


def project_camera_points(camera_points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    depth = -camera_points[:, 2]
    px = np.empty((len(camera_points), 2), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        px[:, 0] = intrinsics[0, 0] * camera_points[:, 0] / depth + intrinsics[0, 2]
        px[:, 1] = intrinsics[1, 1] * (-camera_points[:, 1]) / depth + intrinsics[1, 2]
    px[~np.isfinite(px)] = np.nan
    return px


def _config(room):
    room = Path(room)
    return SimpleNamespace(
        ROOM_PY=room / "Room.py",
        SCAN_DIR=room.parent / "capture",
        SURFACE_REF=room.parent / "surface_ref",
        ASSETS_DIR=room,
        blender=lambda: json.loads((room.parent / "job.json").read_text())["blender"],
    )


def load_planes(config):
    return wall_planes_from_shell(read_shell(config.ROOM_PY.parent))


_CANDIDATES = (
    # Linux (Debian/Ubuntu, and most CI images)
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    # last resort, regular weight
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


@lru_cache(maxsize=1)
def font_path() -> str | None:
    """The first usable face on this machine, or None if there is genuinely nothing."""
    for candidate in _CANDIDATES:
        if Path(candidate).is_file():
            try:
                ImageFont.truetype(candidate, 12)  # a path can exist and still fail to load
                return candidate
            except OSError:
                continue
    return None


@lru_cache(maxsize=64)
def _shared_font(size: int) -> ImageFont.FreeTypeFont:
    """A real face at `size` px. Falls back to a SCALABLE default rather than the 10 px bitmap."""
    path = font_path()
    if path:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size)  # Pillow >= 10.1 accepts a size and scales
    except TypeError:
        return ImageFont.load_default()


# category → colour (mirrors authoring/views/room_render/annotate_views)
CATEGORY_COLOR = {
    "table": (250, 170, 70),
    "desk": (250, 170, 70),
    "chair": (90, 170, 255),
    "sofa": (90, 170, 255),
    "door": (90, 215, 130),
    "window": (90, 195, 235),
    "wall": (195, 150, 240),
    "floor": (60, 210, 195),
    "ceiling": (235, 150, 215),
}
WALL_ORANGE = (255, 150, 40)


# These annotations are drawn on the FULL-RESOLUTION render (1440x1920 for a phone capture), but
# what anyone actually looks at is the side-by-side composite, where `compose._hstack` resizes each
# panel to PANEL_H. That is a ~0.29x downscale, so a size chosen against the render is barely a
# third of itself by the time it is read. Size against the final view instead: pick the px we want
# IN THE COMPOSITE and scale it back up by the same ratio the resize will scale it down.
PANEL_H = 560  # keep in step with compose._hstack(height=...)
CHIP_PX_IN_COMPOSITE = 20  # object-name chips, as read in the composite
BOX_PX_IN_COMPOSITE = 24  # the single-object callout label, a touch larger


def _at_render_scale(img_h: int, wanted_in_composite: int) -> int:
    """`wanted_in_composite` px after the panel is resized to PANEL_H — expressed at img_h."""
    return max(wanted_in_composite, round(wanted_in_composite * img_h / PANEL_H))


def chip_px(img_h: int) -> int:
    return _at_render_scale(img_h, CHIP_PX_IN_COMPOSITE)


def box_label_px(img_h: int) -> int:
    return _at_render_scale(img_h, BOX_PX_IN_COMPOSITE)


def _overlap(a, b, pad: int = 4) -> bool:
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def draw_chips(img: Image.Image, marks: list[dict]) -> Image.Image:
    """A highlighted chip (dark rounded box + category-coloured text) per mark, at its `label`
    pixel position. Nearer objects (smaller dist_m) placed first; colliding chips nudged down."""
    W, H = img.size
    d = ImageDraw.Draw(img)
    font = _font(chip_px(H))
    padx, pady = max(9, font.size // 3), max(6, font.size // 5)
    placed: list[tuple] = []
    for m in sorted(marks, key=lambda m: m.get("dist_m") if m.get("dist_m") is not None else 1e9):
        text = m["id"]
        col = CATEGORY_COLOR.get(m.get("category"), (235, 235, 235))
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        cx, cy = m["label"]

        def box_at(x, y, tw=tw, th=th):
            return (x - tw / 2 - padx, y - th / 2 - pady, x + tw / 2 + padx, y + th / 2 + pady)

        cx = min(max(tw / 2 + padx + 2, cx), W - tw / 2 - padx - 2)
        cy = min(max(th / 2 + pady + 2, cy), H - th / 2 - pady - 2)
        guard = 0
        while any(_overlap(box_at(cx, cy), b) for b in placed) and guard < 40:
            cy += th + 2 * pady + 4
            if cy > H - th / 2 - pady - 2:
                cy = th / 2 + pady + 6
                cx = min(cx + tw + 24, W - tw / 2 - padx - 2)
            guard += 1
        box = box_at(cx, cy)
        d.rounded_rectangle(box, radius=max(9, font.size // 3), fill=(0, 0, 0))
        d.text((cx - tw / 2, cy - th / 2 - tb[1]), text, fill=col, font=font)
        placed.append(box)
    return img


def draw_wall_edges(img: Image.Image, edges: list, focus: bool = False) -> Image.Image:
    """Stroke projected wall outline segments (list of [(x,y),(x,y)])."""
    W = img.size[0]
    d = ImageDraw.Draw(img)
    for seg in edges:
        d.line(seg, fill=WALL_ORANGE, width=max(4, W // (260 if focus else 340)))
    return img


def draw_object_box(img: Image.Image, box, name: str, color=(255, 210, 90)) -> Image.Image:
    """A rectangle around ONE object (box = x0,y0,x1,y1 px) + its name on a chip to the SIDE."""
    W, H = img.size
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    d.rectangle((x0, y0, x1, y1), outline=color, width=max(4, W // 300))
    font = _font(box_label_px(H))
    tb = d.textbbox((0, 0), name, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    # place the label just to the RIGHT of the box (or left if it would run off-frame)
    lx, ly = x1 + 10, (y0 + y1) / 2 - th / 2
    if lx + tw + 18 > W:
        lx = x0 - tw - 28
    lx = max(4, min(lx, W - tw - 22))
    ly = max(4, min(ly, H - th - 16))
    d.rounded_rectangle((lx, ly, lx + tw + 18, ly + th + 14), radius=8, fill=(0, 0, 0))
    d.text((lx + 9, ly + 5 - tb[1]), name, fill=color, font=font)
    return img


NEAR = 0.05


def wall_corners(p):
    u = p.u_axis * p.width_m / 2
    v = p.v_axis * p.height_m / 2
    return np.array([p.center - u - v, p.center + u - v, p.center + u + v, p.center - u + v])


def _proj_edge(aw, bw, pose, intr):
    cam = world_to_camera(np.array([aw, bw]), pose).astype(float)
    za, zb = cam[0, 2], cam[1, 2]
    da, db = -za, -zb
    if da < NEAR and db < NEAR:
        return None
    if da < NEAR or db < NEAR:
        t = (-NEAR - za) / (zb - za + 1e-9)
        clip = cam[0] + t * (cam[1] - cam[0])
        cam = np.array([clip, cam[1]]) if da < NEAR else np.array([cam[0], clip])
    p = project_camera_points(cam, intr)
    return [tuple(p[0]), tuple(p[1])] if np.all(np.isfinite(p)) else None


def project_walls(frame_json, planes, Wu: int, Hu: int, only: str | None = None) -> dict:
    """Per VISIBLE wall (or just `only`): its outline segments + geometric centre, in UPRIGHT
    pixels. Returns {name: {"edges": [[(x,y),(x,y)], …], "cx": float, "cy": float}}."""

    intr, pose = load_frame_calibration(Path(frame_json))

    size = json.loads(Path(frame_json).read_text()).get("image_size")
    if size is None:
        with Image.open(Path(frame_json).with_suffix(".jpg")) as image:
            size = image.size
    intr = intr.copy()
    intr[0] *= Wu / size[0]
    intr[1] *= Hu / size[1]
    out: dict[str, dict] = {}
    for p in planes:
        if only and p.name != only:
            continue
        corners = wall_corners(p)
        edges = []
        for i in range(4):
            seg = _proj_edge(corners[i], corners[(i + 1) % 4], pose, intr)
            if seg:
                edges.append(list(seg))
        if not edges:
            continue
        pts = [pt for seg in edges for pt in seg]
        xs = [px for px, _ in pts]
        ys = [py for _, py in pts]
        # ON-SCREEN coverage: clip the projected wall's bbox to the frame. A wall that FILLS the
        # view has its raw centroid off-screen (far corners project way outside), but its
        # on-screen area is large — so gate on the clipped coverage, not the centroid, or big
        # walls get wrongly culled exactly when they dominate the frame.
        ix0, iy0 = max(0.0, min(xs)), max(0.0, min(ys))
        ix1, iy1 = min(float(Wu), max(xs)), min(float(Hu), max(ys))
        ivw, ivh = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
        if only is None:
            # keep any wall covering a meaningful area of THIS frame; drop off-frame walls and
            # thin edge-on slivers (one on-screen dimension tiny).
            on_frac = (ivw * ivh) / float(Wu * Hu)
            if on_frac < 0.03 or min(ivw, ivh) < 0.04 * min(Wu, Hu):
                continue
        # label at the centre of the ON-SCREEN region (always in-frame, over the visible wall);
        # fall back to the clamped raw centroid if nothing is on-screen (only= focus mode).
        if ivw > 0 and ivh > 0:
            cx, cy = (ix0 + ix1) / 2, (iy0 + iy1) / 2
        else:
            cx = min(max(0.0, sum(xs) / len(xs)), float(Wu))
            cy = min(max(0.0, sum(ys) / len(ys)), float(Hu))
        out[p.name] = {"edges": edges, "cx": cx, "cy": cy}
    return out


def _wall_scores(room_dir: Path) -> dict[int, dict[str, float]]:
    """{frame -> {wall_name -> on-screen coverage 0..1}} via wall-plane projection (no Blender)."""
    config = _config(room_dir)
    planes = load_planes(config)
    Wu, Hu = 864, 576
    out: dict[int, dict[str, float]] = {}
    for jf in sorted(config.SCAN_DIR.glob("frame_*.json")):
        try:
            frame = int(jf.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        proj = project_walls(jf, planes, Wu, Hu)
        scores = {}
        for name, d in proj.items():
            pts = [pt for seg in d.get("edges", []) for pt in seg]
            if not pts:
                continue
            xs = [max(0.0, min(float(Wu), x)) for x, _ in pts]
            ys = [max(0.0, min(float(Hu), y)) for _, y in pts]
            scores[name] = ((max(xs) - min(xs)) * (max(ys) - min(ys))) / float(Wu * Hu)
        if scores:
            out[frame] = scores
    return out


def _frame_gap(per_frame: dict) -> int:
    """Minimum frame-index separation between chosen views. Adjacent ARKit frames are near-identical
    (~1 frame/s sweep), so enforcing a temporal gap is a cheap, effective viewpoint-diversity proxy."""
    return max(3, len(per_frame) // 15)


def _select_room(room_dir: Path, n: int) -> list[dict]:
    """Greedy weighted set-cover over walls: FEWEST DIVERSE frames that together see every wall.
    Stops when coverage is complete — returns fewer than n rather than padding with near-duplicates."""
    per_frame = _wall_scores(room_dir)
    gap = _frame_gap(per_frame)
    walls = sorted({w for s in per_frame.values() for w in s})
    chosen: list[dict] = []
    covered: set[str] = set()

    def too_close(f):
        return any(abs(f - c["frame"]) < gap for c in chosen)

    while len(chosen) < n and len(covered) < len(walls):
        best, best_gain = None, 0.0
        for f, scores in per_frame.items():
            if too_close(f):
                continue
            gain = sum(v for w, v in scores.items() if w not in covered)
            if gain > best_gain:
                best, best_gain = f, gain
        if best is None:
            break
        chosen.append(
            {
                "frame": best,
                "score": round(best_gain, 3),
                "sees": sorted(w for w in per_frame[best] if w not in covered),
            }
        )
        covered |= set(per_frame[best])
    # top-up BEYOND coverage when more views were asked for — widest remaining views,
    # still diversity-gapped so they are genuinely different viewpoints (never near-dups).
    if len(chosen) < n:
        rest = sorted(
            ((f, sum(s.values())) for f, s in per_frame.items() if not too_close(f)),
            key=lambda t: -t[1],
        )
        for f, sc in rest:
            if len(chosen) >= n:
                break
            if too_close(f):
                continue
            chosen.append({"frame": f, "score": round(sc, 3), "sees": sorted(per_frame[f])})
    return chosen


def _select_wall(room_dir: Path, wall: str, n: int) -> list[dict]:
    """Frames seeing the wall largest — with the same diversity gap, so we get the wall from
    genuinely different viewpoints instead of three adjacent shutter clicks."""
    per_frame = _wall_scores(room_dir)
    gap = _frame_gap(per_frame)
    ranked = sorted(
        ({"frame": f, "score": round(s[wall], 3)} for f, s in per_frame.items() if wall in s),
        key=lambda r: -r["score"],
    )
    chosen: list[dict] = []
    for r in ranked:
        if any(abs(r["frame"] - c["frame"]) < gap for c in chosen):
            continue
        chosen.append(r)
        if len(chosen) >= n:
            break
    return chosen or ranked[:n]


def _find_manifest(room_dir: Path) -> Path | None:
    """Newest render_manifest.json with object visibility near this room (from a render pass)."""
    cands = sorted(
        room_dir.parent.glob("_image_render_tool/**/_renders/render_manifest.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return cands[0] if cands else None


def _select_object(room_dir: Path, obj: str, n: int) -> list[dict] | str:
    mf = _find_manifest(room_dir)
    if mf is None:
        return (
            "no render manifest with object visibility yet — call render(target='room') once first"
        )

    manifest = json.loads(mf.read_text())
    rows = views_for(manifest, obj, n=n, min_quality=0.0)
    if not rows:
        return f"'{obj}' not visible in any rendered frame (per {mf})"
    out = []
    for r in rows:
        fr = r["frame"]
        num = int(fr.split("_")[1]) if isinstance(fr, str) and "_" in fr else int(fr)
        out.append({"frame": num, "score": r.get("quality")})
    return out


SHELL_CATS = {"wall", "floor", "ceiling"}

STATE_W = {"full": 1.0, "partial": 0.6, "occluded": 0.0}  # rich schema only

REF_SIZE = {
    "object": 0.06,
    "wall": 0.12,
    "floor": 0.15,
    "ceiling": 0.15,
}  # frame-frac that = full detail (rich)

REF_DIST = {
    "object": 1.8,
    "wall": 2.5,
    "floor": 2.5,
    "ceiling": 3.0,
}  # metres that = full detail (lean)


def etype(cat):
    return cat if cat in SHELL_CATS else "object"


def _vis_point(v):
    """Label/anchor point (x%, y%) in the upright frame, from either schema."""
    if "label_pct" in v:
        return float(v["label_pct"][0]), float(v["label_pct"][1])
    if "img_pct" in v:  # old box -> its centre
        bx, by = v["img_pct"]["x"], v["img_pct"]["y"]
        return (bx[0] + bx[1]) / 2.0, (by[0] + by[1]) / 2.0
    return 50.0, 50.0


def _size_term(v, t):
    """Detail the view gives of the element, in [0,1]: image-bbox fraction if the
    manifest has a box (rich), else a proximity proxy from dist_m (lean)."""
    if "img_pct" in v:
        bx, by = v["img_pct"]["x"], v["img_pct"]["y"]
        size = max(0.0, bx[1] - bx[0]) * max(0.0, by[1] - by[0]) / 10000.0
        return min(1.0, size / REF_SIZE[t])
    dist = float(v.get("dist_m", REF_DIST[t]))
    return max(0.3, min(1.0, REF_DIST[t] / max(dist, 1e-3)))


def quality(v):
    """How well element `v` (a manifest 'visible' entry) is seen in a view:
    presence x detail x centredness, in [0,1]. 0 => not usable. (In the lean
    schema, occlusion is already gated upstream, so presence => visible.)"""
    t = etype(v["category"])
    sw = STATE_W.get(v["state"], 0.0) if "state" in v else 1.0
    if sw <= 0.0:
        return 0.0
    x, y = _vis_point(v)
    centred = max(0.0, 1.0 - math.hypot(x - 50.0, y - 50.0) / 70.71)
    return sw * _size_term(v, t) * (0.85 + 0.15 * centred)


def views_for(manifest: dict, target_id: str, n: int = 3, min_quality: float = 0.5) -> list[dict]:
    """How well the target is visible in each photo, best first. Keeps only those scoring at
    least min_quality — clear enough to be useful — and at most N of them."""
    rows = []
    for fr in manifest["frames"]:
        for v in fr.get("visible", []):
            if v["id"] == target_id:
                rows.append(
                    {
                        "frame": fr["frame"],
                        "quality": round(quality(v), 3),
                        "dist_m": v.get("dist_m"),
                        "label_pct": v.get("label_pct"),
                    }
                )
                break
    rows = [r for r in rows if r["quality"] >= min_quality]  # below the bar: too unclear to use
    rows.sort(key=lambda r: -r["quality"])
    return rows[:n]


def select_views(room: Path, target: str, n: int = 4) -> dict:
    n = max(1, min(n, 10))
    if target.lower() == "room" or target in ("Floor0", "Ceiling0"):
        rows = _select_room(room, n)
    elif target.startswith("Wall"):
        rows = _select_wall(room, target, n)
    else:
        rows = _select_object(room, target, n)
        if isinstance(rows, str):
            raise ValueError(rows)
    if not rows:
        raise ValueError(f"no frames found that see {target!r}")
    return {"target": target, "frames": rows}


def _frame_prep(room_dir, frames, out_dir, sub):
    room_dir = Path(room_dir)
    config = _config(room_dir)
    root = room_dir.parent / "_image_render_tool"
    root.mkdir(exist_ok=True)
    out_dir = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(dir=root, prefix=sub + "-"))
    renders = out_dir / "_renders"
    renders.mkdir(parents=True, exist_ok=True)
    cmd = [
        config.blender(),
        "-b",
        "-noaudio",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(Path(__file__).parents[1] / "blender/render_scene_views.py"),
        "--",
        str(config.ROOM_PY),
        str(config.SCAN_DIR),
        str(render_assets(room_dir)),
        str(renders),
        ",".join(map(str, frames)),
    ]
    with (out_dir / "render.log").open("w") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    if p.returncode:
        raise RuntimeError(f"Blender render failed: {out_dir / 'render.log'}")
    data = json.loads((renders / "render_manifest.json").read_text())
    for name in ("room.glb", "Room.blend", "build_room.py"):
        (renders / name).unlink(missing_ok=True)
    return room_dir, config, out_dir, renders, {fr["frame"]: fr["visible"] for fr in data["frames"]}


def _font(size: int):
    try:
        return _shared_font(size)
    except Exception:
        return ImageFont.load_default()


def _hstack(items: list[tuple], height: int = 560, gap: int = 8) -> Image.Image:
    """Resize each panel to a common height, THEN draw its label at a fixed readable size,
    and stack left→right on a dark strip.

    items: list of (image, label_text, label_color). Labelling AFTER the resize is deliberate —
    drawing the label on the full-res source then scaling the whole panel down would shrink the
    text to a few invisible pixels.
    """
    bar_h = max(28, height // 18)  # label bar scales a little with panel height, always readable
    font = _font(int(bar_h * 0.68))
    panels = []
    for im, text, color in items:
        p = im.convert("RGB").resize((max(1, int(im.width * height / im.height)), height))
        d = ImageDraw.Draw(p)
        d.rectangle((0, 0, p.width, bar_h), fill=(0, 0, 0))
        d.text((6, max(1, (bar_h - font.size) // 2)), text, fill=color, font=font)
        panels.append(p)
    W = sum(p.width for p in panels) + gap * (len(panels) + 1)
    out = Image.new("RGB", (W, height + 2 * gap), (12, 14, 18))
    x = gap
    for p in panels:
        out.paste(p, (x, gap))
        x += p.width + gap
    return out


_MAIN_RE = None


def _main_re():
    global _MAIN_RE
    if _MAIN_RE is None:
        import re

        _MAIN_RE = re.compile(
            r"^(Wall|Floor|Ceiling|Door|Window|Opening|Table|Chair|Sofa|Bed|Storage|"
            r"Television|Refrigerator|Stove|Oven|Sink|Toilet|Bathtub|Stairs|Fireplace)\d+$"
        )
    return _MAIN_RE


def _real_upright(config, idx: int, size) -> Image.Image:
    """Resize the undistorted training photograph to its calibrated render."""
    with Image.open(config.SCAN_DIR / f"frame_{idx:05d}.jpg") as source:
        image = source.convert("RGB")
    return image.resize(tuple(size)) if image.size != tuple(size) else image


def _iter_frames(renders, config, visible):
    """Yield (idx, fid, render_img, real_img, visible_objs) for each rendered frame with a photo."""
    for rp in sorted(renders.glob("frame_*.png")):
        idx = int(rp.stem.split("_")[1])
        fid = f"frame_{idx:05d}"
        if not (config.SCAN_DIR / f"{fid}.jpg").is_file():
            continue
        rend = Image.open(rp).convert("RGB")
        yield idx, fid, rp, rend, _real_upright(config, idx, rend.size), visible.get(fid, [])


def render_scene(room_dir, frames, *, out_dir=None, height: int = 560) -> dict[int, str]:
    """SCENE mode: label EVERY visible object (walls, doors, windows, furniture) as a chip, on
    BOTH the render and the real photo. Returns {frame_index: side_by_side_png}."""
    _, config, out_dir, renders, visible = _frame_prep(room_dir, frames, out_dir, "scene")

    planes = load_planes(config)
    out: dict[int, str] = {}
    for idx, fid, _rp, rend, real, objs in _iter_frames(renders, config, visible):
        W, H = rend.size
        marks = [
            {
                "id": o["id"],
                "category": o["category"],
                "dist_m": o.get("dist_m"),
                "label": [o["label_pct"][0] / 100 * W, o["label_pct"][1] / 100 * H],
            }
            for o in objs
            if _main_re().match(o["id"])
        ]
        proj = project_walls(config.SCAN_DIR / f"{fid}.json", planes, W, H)
        for m in marks:  # walls: use the projected TRUE centre (not the visible-centroid)
            if m["category"] == "wall" and m["id"] in proj:
                m["label"] = [proj[m["id"]]["cx"], proj[m["id"]]["cy"]]
        edges = [seg for pr in proj.values() for seg in pr["edges"]]
        for im in (rend, real):
            draw_wall_edges(im, edges)
            draw_chips(im, [dict(m) for m in marks])
        out[idx] = _save_pair(rend, real, out_dir, f"scene_frame_{idx:05d}", idx, "scene", height)
    return out


def render_object(room_dir, frames, obj: str, *, out_dir=None, height: int = 560) -> dict[int, str]:
    """OBJECT mode: draw a bbox around ONE object (`obj`, e.g. 'Table0') + its name to the side,
    on BOTH the render and the real photo. Frames where it isn't visible are still paired (no box)."""
    _, config, out_dir, renders, visible = _frame_prep(room_dir, frames, out_dir, "object")

    out: dict[int, str] = {}
    for idx, fid, _rp, rend, real, objs in _iter_frames(renders, config, visible):
        W, H = rend.size
        rec = next((o for o in objs if o["id"] == obj), None)
        if rec and rec.get("bbox_pct"):
            x0, y0, x1, y1 = rec["bbox_pct"]
            box = [x0 / 100 * W, y0 / 100 * H, x1 / 100 * W, y1 / 100 * H]
            for im in (rend, real):
                draw_object_box(im, box, obj)
        out[idx] = _save_pair(rend, real, out_dir, f"{obj}_frame_{idx:05d}", idx, obj, height)
    return out


def render_wall_focus(
    room_dir, frames, wall: str, *, out_dir=None, height: int = 560
) -> dict[int, str]:
    """WALL-FOCUS mode: draw a BBOX around ONLY `wall` (e.g. 'Wall2') + its name to the side, on
    BOTH the render and the real photo, per frame — like render_object, but for one wall. The box
    is the wall's projected extent (clamped to the frame). Frames where the wall isn't visible are
    still paired (no box). Returns {frame_index: side_by_side_png}."""
    _, config, out_dir, renders, visible = _frame_prep(room_dir, frames, out_dir, "wall_focus")

    planes = load_planes(config)
    out: dict[int, str] = {}
    for idx, fid, _rp, rend, real, _objs in _iter_frames(renders, config, visible):
        W, H = rend.size
        proj = project_walls(config.SCAN_DIR / f"{fid}.json", planes, W, H, only=wall)
        pts = [pt for pr in proj.values() for seg in pr["edges"] for pt in seg]
        if pts:  # bbox of the projected wall, clamped to the frame
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            x0, y0 = max(0.0, min(xs)), max(0.0, min(ys))
            x1, y1 = min(float(W), max(xs)), min(float(H), max(ys))
            if x1 - x0 > 8 and y1 - y0 > 8:  # wall actually occupies a region of THIS frame
                for im in (rend, real):
                    draw_object_box(im, [x0, y0, x1, y1], wall, color=WALL_ORANGE)
        out[idx] = _save_pair(rend, real, out_dir, f"{wall}_frame_{idx:05d}", idx, wall, height)
    return out


def _save_pair(rend, real, out_dir, name, idx, tag, height) -> str:
    sheet = _hstack(
        [
            (rend, f"RENDER · {tag} · frame {idx}", (150, 220, 255)),
            (real, f"REAL · {tag} · frame {idx}", (160, 255, 170)),
        ],
        height=height,
    )
    op = out_dir / f"{name}.png"
    sheet.save(op)
    return str(op)


def _align_floorlike(ortho_im, known_mask, unknown_mask):
    """Floor/Ceiling only: the axis convention fixes 90° ambiguity but not 180°/mirror. Resolve
    them EMPIRICALLY: compare the render's floor SILHOUETTE against the stitch's own coverage
    masks across all 8 orientations (4 rotations × mirror) and keep the best-IoU transform."""
    import numpy as np

    # stitch silhouette = union of the known+unknown coverage masks (the polygon on its canvas)
    sm = None
    for mp in (known_mask, unknown_mask):
        try:
            m = np.array(Image.open(mp).convert("L").resize((128, 128))) > 16
            sm = m if sm is None else (sm | m)
        except Exception:  # noqa: BLE001
            pass
    if sm is None or sm.sum() < 64:
        return ortho_im

    # render silhouette = pixels that differ from the background grey (sampled at the corners)
    a = np.array(ortho_im.convert("RGB").resize((128, 128)), dtype=float)
    corners = np.concatenate(
        [
            a[:6, :6].reshape(-1, 3),
            a[:6, -6:].reshape(-1, 3),
            a[-6:, :6].reshape(-1, 3),
            a[-6:, -6:].reshape(-1, 3),
        ]
    )
    bg = np.median(corners, axis=0)
    rm = np.abs(a - bg).sum(axis=2) > 60
    if rm.sum() < 64:
        return ortho_im

    ops = [
        [],
        [Image.ROTATE_90],
        [Image.ROTATE_180],
        [Image.ROTATE_270],
        [Image.FLIP_LEFT_RIGHT],
        [Image.FLIP_LEFT_RIGHT, Image.ROTATE_90],
        [Image.FLIP_LEFT_RIGHT, Image.ROTATE_180],
        [Image.FLIP_LEFT_RIGHT, Image.ROTATE_270],
    ]

    def iou(mask):
        inter = (mask & sm).sum()
        union = (mask | sm).sum()
        return inter / union if union else 0.0

    best, best_ops = -1.0, []
    rimg = Image.fromarray((rm * 255).astype("uint8"))
    for seq in ops:
        t = rimg
        for op in seq:
            t = t.transpose(op)
        score = iou(np.array(t.resize((128, 128))) > 127)
        if score > best:
            best, best_ops = score, seq
    out = ortho_im
    for op in best_ops:
        out = out.transpose(op)
    return out


def render_target(room: Path, target: str, frames: list[int] | None = None, n: int = 4) -> dict:
    selection = None
    if not frames:
        selection = select_views(room, target, n)["frames"]
        frames = [row["frame"] for row in selection]
    renderer = (
        render_scene
        if target.lower() == "room" or target in ("Floor0", "Ceiling0")
        else render_wall_focus
        if target.startswith("Wall")
        else render_object
    )
    args = () if renderer is render_scene else (target,)
    out = renderer(room, frames, *args)
    if set(out) != set(frames):
        raise RuntimeError("Requested capture comparisons are incomplete")
    images = {f"{target} · frame {idx} (render | real photo)": path for idx, path in out.items()}
    if target.startswith("Wall") or target in ("Floor0", "Ceiling0"):
        attach_surface_reference(room, target, images)
    return {"frames": frames, "selection": selection, "images": images}


def _dump_surf_uv(room_dir: Path, uv_path: Path) -> None:
    """Write the floor/ceiling u/v axes render_ortho expects ($SB_SURF_UV), derived from the SHELL.

    Same convention as the stitcher (dominant_room_axis): the length-weighted dominant wall
    direction is u, its perpendicular v. The 90° ambiguity is resolved against the real stitch's
    known size_m (manifest): the floor's extent along u must match size_m[0]. Axes are written in
    the USD Y-up frame render_ortho converts from (usd = (bx, bz, -by))."""
    import json
    import math

    segs = [(wall["start"], wall["end"]) for wall in read_shell(Path(room_dir))["walls"].values()]
    if not segs:
        raise ValueError("no SHELL wall segments found in Room.py")

    pts = [p for s in segs for p in s]

    def ext(a):
        vals = [px * a[0] + py * a[1] for px, py in pts]
        return max(vals) - min(vals)

    # candidate axes: every wall's direction (+ its perpendicular). RoomPlan walls are often NOT
    # mutually parallel, so a mean axis tilts — instead pick the candidate whose floor extents
    # best match the real stitch's known size_m (that IS the stitcher's frame, by construction).
    cands = []
    for (x0, y0), (x1, y1) in segs:
        dx, dy = x1 - x0, y1 - y0
        ln = math.hypot(dx, dy)
        if ln < 0.5:  # skip stub walls — their direction is noise
            continue
        u = (dx / ln, dy / ln)
        cands.append((ln, u))
        cands.append((ln, (-u[1], u[0])))
    if not cands:
        raise ValueError("no usable wall segments")

    W = H = None
    try:
        man = json.loads((_config(room_dir).SURFACE_REF / "surface_ref_manifest.json").read_text())
        items = man if isinstance(man, list) else man.get("surfaces", [])
        fl = next(s for s in items if s.get("name") == "Floor0")
        W, H = fl["size_m"]
    except (StopIteration, FileNotFoundError, KeyError, ValueError):
        pass

    def score(c):
        ln, u = c
        v = (-u[1], u[0])
        if W is None:
            return -ln  # no stitch info: prefer the longest wall's direction
        return abs(ext(u) - W) + abs(ext(v) - H)

    _, u = min(cands, key=score)
    v = (-u[1], u[0])
    eu, ev = ext(u), ext(v)

    to_usd = lambda b: [b[0], 0.0, -b[1]]  # noqa: E731 — blender (x,y,0) → usd (x, 0, -y)
    uv_path.parent.mkdir(parents=True, exist_ok=True)
    uv_path.write_text(json.dumps({"u": to_usd(u), "v": to_usd(v)}))
    print(f"  surf_uv: u={u} v={v} (extents {eu:.2f}×{ev:.2f}) -> {uv_path}", flush=True)


def attach_surface_reference(room, target, images):
    config = _config(room)
    dest = Path(tempfile.mkdtemp(dir=room.parent / "_image_render_tool", prefix="surface-"))
    uv = config.SURFACE_REF / "surf_uv.json"
    stitch = config.SURFACE_REF / f"{target}_stitched.jpg"
    if not uv.is_file():
        try:
            _dump_surf_uv(room, uv)
        except (ValueError, KeyError, OSError):
            pass
    env = {**os.environ, "SB_ROOM_PY": str(room / "Room.py"), "SB_SURF_UV": str(uv)}
    cmd = [
        config.blender(),
        "-b",
        "-noaudio",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(Path(__file__).parents[1] / "blender/render_scene_views.py"),
        "--",
        "--surfaces",
        str(config.SCAN_DIR),
        str(render_assets(room)),
        str(dest),
        target,
    ]
    with (dest / "render.log").open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=1800)
    for name in ("room.glb", "Room.blend", "build_room.py"):
        (dest / name).unlink(missing_ok=True)
    ortho = dest / f"{target}_ortho.png"
    if result.returncode or not ortho.is_file():
        if stitch.is_file() and min(Image.open(stitch).size) >= 40:
            images[f"{target}_stitch (head-on REAL reference — no render side yet)"] = str(stitch)
        return
    name = target
    flips = (
        json.loads((dest / "orient.json").read_text()) if (dest / "orient.json").exists() else {}
    )
    if not stitch.is_file():
        return
    # top: the head-on surface comparison (render ortho | real stitch), wall name on each.
    # Apply the orient.json flips so the render lines up with the stitch (else mirrored).
    ortho_im = Image.open(ortho).convert("RGB")
    stitch_im = Image.open(stitch).convert("RGB")
    fl = flips.get(name) if isinstance(flips.get(name), dict) else {}
    if fl.get("rflip"):
        ortho_im = ortho_im.transpose(Image.FLIP_LEFT_RIGHT)
    if fl.get("sflip"):
        stitch_im = stitch_im.transpose(Image.FLIP_LEFT_RIGHT)
    if name in ("Floor0", "Ceiling0"):
        # 180°/mirror are convention-ambiguous for floor-like surfaces — align by silhouette
        ortho_im = _align_floorlike(
            ortho_im,
            config.SURFACE_REF / f"{name}_stitched_known_mask.png",
            config.SURFACE_REF / f"{name}_stitched_unknown_mask.png",
        )
    surface_row = _hstack(
        [
            (ortho_im, f"RENDER · {name}", (150, 220, 255)),
            (stitch_im, f"REAL stitch · {name}", (160, 255, 170)),
        ],
        height=480,
    )
    op = dest / f"{name}_compare.png"
    surface_row.save(op)
    images[f"{target}_headon (ortho RENDER | real STITCH)"] = str(op)


def record_edit_preview(room: Path, target: str, batch: dict, recipe_hash: str) -> None:
    """Keep up to two camera renders per observed OPEN revision, independently of the tool reply."""
    from utils.store_artifacts import file_sha256
    from utils.store_artifacts import write_stage_record as write_json

    if file_sha256(room / "Room.py") != recipe_hash:
        return  # A concurrent edit cannot be attributed to this render.
    work = room.parent
    original = Path(json.loads((work / "job.json").read_text())["source_room"])
    if file_sha256(original / "Room.py") == recipe_hash:
        return
    dest = work / "edit_previews"
    dest.mkdir(exist_ok=True)
    index = dest / "index.json"
    edits = json.loads(index.read_text()) if index.exists() else []
    if edits and edits[-1]["recipe_sha256"] == recipe_hash:
        return
    number = edits[-1]["number"] + 1 if edits else 1
    frames = batch["frames"]
    views = []
    for idx in dict.fromkeys((frames[0], frames[-1])):
        pair = Path(batch["images"][f"{target} · frame {idx} (render | real photo)"])
        name = f"edit-{number:03d}-frame-{idx:05d}.jpg"
        with Image.open(pair.parent / "_renders" / f"frame_{idx:05d}.png") as image:
            image.thumbnail((960, 720), Image.Resampling.LANCZOS)
            image.convert("RGB").save(dest / name, quality=90)
        views.append({"frame": idx, "image": name})
    edits.append({"number": number, "recipe_sha256": recipe_hash, "target": target, "views": views})
    # Keep the first rendered change and the latest three revisions.
    dropped = edits.pop(1) if len(edits) > 4 else None
    write_json(index, edits)
    if dropped:
        for item in dropped["views"]:
            (dest / item["image"]).unlink(missing_ok=True)


def extract_object_geometry(blender, directory, ids, **room_source):
    """Read frame-zero evaluated meshes from Blender, in the calibrated scene coordinate system."""
    from .rebuild_room import english_blender_command

    directory.mkdir(parents=True, exist_ok=True)
    request = directory / "request.json"
    request.write_text(json.dumps({"directory": str(directory), "ids": ids, **room_source}))
    script = Path(__file__).parents[1] / "blender/inspect_object_geometry.py"
    cmd = [
        blender,
        "-b",
        "-noaudio",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--python-expr",
        "import os,sys;sys.stdout.flush();os._exit(0)",
        "--",
        str(request),
    ]
    with (directory / "geometry.log").open("w") as log:
        subprocess.run(
            english_blender_command(cmd),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=600,
        )


def object_depth_images(mesh, views):
    """Cast calibrated pixel-centre rays. Unnormalised directions give camera-Z in metres."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(mesh["vertices"].astype(np.float32)),
        o3d.core.Tensor(mesh["faces"].astype(np.uint32)),
    )
    for view in views:
        w, h = view["image_size"]
        rays = scene.create_rays_pinhole(
            intrinsic_matrix=np.asarray(view["K"], dtype=float),
            extrinsic_matrix=np.linalg.inv(view["camera_to_world_cv_source_z_up"]),
            width_px=w,
            height_px=h,
        )
        depth = scene.cast_rays(rays)["t_hit"].numpy()
        yield np.where(np.isfinite(depth), depth, 0)


def render_object_context(directory, target, parent, views, output, parent_cache=None):
    """Composite a target and its actual parent in the original camera; retain target-only diagnostics."""
    from PIL import ImageFilter

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    target_mesh = np.load(directory / f"{target}.npz", allow_pickle=False)
    target_depths = object_depth_images(target_mesh, views)
    parent_depths = None
    if parent:
        from utils.store_artifacts import file_sha256

        signature = {
            "mesh": file_sha256(directory / f"{parent}.npz"),
            "frames": [
                {k: v[k] for k in ("frame_id", "K", "camera_to_world_cv_source_z_up", "image_size")}
                for v in views
            ],
        }
        if parent_cache is not None:
            saved = json.loads((parent_cache / "parent_camera.json").read_text())
            if saved != signature:
                parent_cache = None
        (output / "parent_camera.json").write_text(json.dumps(signature))
    if parent and parent_cache is None:
        parent_mesh = np.load(directory / f"{parent}.npz", allow_pickle=False)
        parent_depths = object_depth_images(parent_mesh, views)
    for view, target_z in zip(views, target_depths, strict=True):
        fid = view["frame_id"]
        frame_dir = output / f"frame_{fid:03d}"
        frame_dir.mkdir(exist_ok=True)
        if parent_cache:
            parent_z = np.load(parent_cache / f"frame_{fid:03d}/parent_depth.npy")
        elif parent_depths:
            parent_z = next(parent_depths)
            np.save(frame_dir / "parent_depth.npy", parent_z)
        else:
            parent_z = np.zeros_like(target_z)
        mask = target_z > 0
        visible = mask & ((parent_z == 0) | (target_z <= parent_z))
        original = np.array(Image.open(view["image"]).convert("RGB"))
        observed = np.asarray(Image.open(view["depth"]))
        if (
            observed.dtype != np.uint16
            or original.shape[:2] != target_z.shape
            or observed.shape != target_z.shape
        ):
            raise ValueError(f"RGB-D dimensions or depth format changed for frame {fid}")
        measured = observed.astype(np.float32) / 1000
        canvas = original.copy()
        parent_visible = (parent_z > 0) & ~visible
        canvas[parent_visible] = 0.65 * canvas[parent_visible] + 0.35 * np.array([108, 153, 173])
        canvas[visible] = 0.65 * canvas[visible] + 0.35 * np.array([255, 163, 55])
        alpha = Image.fromarray(visible.astype(np.uint8) * 255)
        edge = np.asarray(alpha.filter(ImageFilter.MaxFilter(3))) != np.asarray(
            alpha.filter(ImageFilter.MinFilter(3))
        )
        canvas[edge] = [255, 145, 18]
        Image.fromarray(canvas).save(frame_dir / "outline_overlay.jpg", quality=93)
        standalone = Image.fromarray(mask.astype(np.uint8) * 255)
        standalone.save(frame_dir / "target_mask.png")
        overlay = original.copy()
        overlay[mask] = 0.5 * original[mask] + 0.5 * np.array([255, 145, 18])
        Image.fromarray(overlay).save(frame_dir / "overlay_50.jpg", quality=90)
        valid = mask & (measured > 0)
        depth_rgb = original.copy()
        for region, color in (
            (valid & (target_z > measured + 0.03), [255, 185, 0]),
            (valid & (target_z < measured - 0.03), [230, 40, 100]),
            (valid & (abs(target_z - measured) <= 0.03), [0, 200, 150]),
        ):
            depth_rgb[region] = 0.5 * depth_rgb[region] + 0.5 * np.array(color)
        Image.fromarray(depth_rgb).save(frame_dir / "depth_context.jpg", quality=90)
        rows.append(
            {
                "frame_id": fid,
                "target_pixels": int(mask.sum()),
                "visible_target_pixels": int(visible.sum()),
                "visible_parent_pixels": int(parent_visible.sum()),
                "outline_overlay": str(frame_dir / "outline_overlay.jpg"),
                "overlay_50": str(frame_dir / "overlay_50.jpg"),
                "depth_context": str(frame_dir / "depth_context.jpg"),
            }
        )
    return rows

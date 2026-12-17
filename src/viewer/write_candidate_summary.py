"""Publish the browsable evidence, model links and summaries for each refinement step."""

import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote

from scene_refinement.room.save_refinement_checkpoint import (
    REFINEMENT_WORK_DIRS,
    refinement_work_session,
)
from utils.store_artifacts import file_sha256, link_or_copy


def _link(index, path, label, *, final_parent=None):
    if not path.is_file():
        return "—"
    return f"[{label}]({quote(os.path.relpath(path, final_parent or index.parent))})"


def _save(index, lines):
    index.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines) + "\n"
    if index.is_file() and index.read_text() == content:
        return index
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=index.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            tmp.replace(index)
        finally:
            tmp.unlink(missing_ok=True)
    return index


def write_completion_summary(
    job: Path, report: dict, cameras: list, published: Path | None = None
) -> Path:
    """Index the inspected build and per-object evidence, retaining its actual review status."""
    index = (
        published / "previews/completion/index.md"
        if published
        else job.parent / "scene_refinement/previews/completion/index.md"
    )
    inspection = report["inspection"]

    if not re.fullmatch(r"inspection_[0-9]+", inspection):
        raise ValueError("Invalid completion inspection")
    added = [row for row in report["candidates"] if row["decision"] == "add"]
    by_frame = {v["frame_id"]: Path(v["image"]) for v in cameras if v.get("image")}
    mesh = "baked.glb" if report["status"] == "verified_preview" else "Room.glb"
    links = [
        "[Blender room](../../checkpoints/completion/room.blend)"
        if published
        else _link(index, job / "build/Room.blend", "Blender room"),
        "[Room GLB](../../checkpoints/completion/room.glb)"
        if published
        else _link(index, job / "build" / mesh, "Room GLB"),
        _link(
            index,
            (index.parent / "report.json") if published else job / "progress.json",
            "Review record",
        ),
    ]
    lines = [
        "# Object completion",
        "",
        f"{report['status']} · {inspection} · {len(added)} proposed additions · "
        f"{len(report.get('issues', []))} open checks",
        "",
        " · ".join(links),
        "",
        "| Object | Support | Evidence frames |",
        "| --- | --- | --- |",
    ]
    for row in added:
        model = (
            published / "room/Objects/Procedural" / row["id"] if published else job / "build/assets"
        ) / (row["id"] + ".glb")
        name = (
            _link(index, model, row["id"])
            if report["status"] in {"published", "verified_preview"} and model.is_file()
            else row["id"]
        )
        frames = sorted({int(e["frame_id"]) for e in row["evidence"]})
        lines.append(
            f"| {name} | {row.get('support_id') or '—'} | " + ", ".join(map(str, frames)) + " |"
        )
    lines += [
        "",
        "| Frame | Observation | Before | Candidate |",
        "| --- | --- | --- | --- |",
    ]
    frames = sorted(
        {int(f["frame_id"]) for f in report["frames"]}
        | {int(e["frame_id"]) for row in added for e in row["evidence"]}
    )
    photo_parent = (
        job.parent / "scene_refinement/previews/completion" if published else index.parent
    )
    for f in frames:
        render = f"frame_{f:05d}/render.png"
        items = [
            _link(index, by_frame[f], "Photo", final_parent=photo_parent) if f in by_frame else "—",
            _link(
                index,
                (index.parent / f"before-{f}.jpg") if published else job / "views/before" / render,
                "Before",
            ),
            _link(
                index,
                (index.parent / f"after-{f}.jpg")
                if published
                else job / "views" / inspection / render,
                "Candidate",
            ),
        ]
        lines.append(f"| {f} | " + " | ".join(items) + " |")
    return _save(index, lines)


def write_contact_summary(candidate: Path, report: dict, *, published: bool = False) -> Path:
    """Index the corrected room, moved objects and matched whole-room comparisons."""
    folder = candidate / "previews/contacts"
    index = (
        folder / "index.md"
        if published
        else candidate.parent / "scene_refinement/previews/contacts/index.md"
    )
    views = report.get("scene_views", [])
    overview = folder / "overview.json"
    if not views and overview.is_file():
        attachment = json.loads(overview.read_text())
        if attachment.get("report_sha256") == file_sha256(folder / "report.json"):
            views = attachment["scene_views"]
    links = [
        "[Blender room](../../checkpoints/contacts/room.blend)"
        if published
        else _link(index, candidate / "room.blend", "Blender room"),
        "[Room GLB](../../checkpoints/contacts/room.glb)"
        if published
        else _link(index, candidate / "room.glb", "Room GLB"),
        _link(index, folder / "report.json", "Contact report"),
    ]
    quality = "passed" if report["accepted"] else "residual contacts"
    lines = [
        "# Contact correction",
        "",
        f"{'Published' if published else 'Preview'} · {quality} · {report['moved']} translated objects",
        "",
        " · ".join(links),
        "",
        "| Frame | Before | Corrected |",
        "| --- | --- | --- |",
    ]
    for row in views:
        f = int(row["frame"])
        links = [
            _link(index, folder / f"scene_{f}_{phase}.webp", label)
            for phase, label in (("before", "Before"), ("after", "Corrected"))
        ]
        lines.append(f"| {f} | " + " | ".join(links) + " |")
    lines += ["", "| Object | Parent | Translation XYZ (cm) |", "| --- | --- | --- |"]
    for row in report["objects"]:
        if any(row["delta_m"]):
            delta = ", ".join(f"{100 * v:.2f}" for v in row["delta_m"])
            lines.append(
                f"| {row['category']} ({row['id']}) | {row.get('parent') or '—'} | {delta} |"
            )
    return _save(index, lines)


def _store_file(source: Path, target: Path) -> None:
    """Keep a regular stage-local file. Immutable exports on the same disk share their inode."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and not target.is_symlink():
        if target.samefile(source):
            return
        if (
            target.stat().st_size == source.stat().st_size
            and target.stat().st_mtime_ns == source.stat().st_mtime_ns
            and file_sha256(target) == file_sha256(source)
        ):
            return
    with TemporaryDirectory(dir=target.parent) as tmp:
        saved = Path(tmp) / target.name
        link_or_copy(source.resolve(), saved)
        saved.replace(target)


def _stage_assets(viewer, step, folder):
    prefixes = {
        "completion": ("completion-", "model-completion-"),
        "contacts": ("contact-", "room-contact."),
        "appearance": ("appearance-", "room-appearance."),
    }[step]
    assets = {}
    for url, source in viewer.assets.items():
        key = url.removeprefix("/assets/")
        if not key.startswith(prefixes):
            continue
        if Path(key).name != key:
            raise ValueError(f"Invalid asset name: {key}")
        if key.startswith("room-"):
            name = "room" + source.suffix
        elif key.startswith("model-completion-"):
            name = "models/" + source.name
        else:
            basename = key.split("-", 1)[1]
            name = "views/" + (
                basename if basename.endswith(source.suffix) else basename + source.suffix
            )
        _store_file(source, folder / name)
        assets[url] = name
    return assets


def _clear_retired_assets(folder: Path, previous: dict, current: dict) -> None:
    """Remove only previously registered gallery files that disappeared on the next export."""
    old = set(previous.get("assets", {}).values())
    new = set(current.get("assets", {}).values())
    for name in old - new:
        path = Path(name)
        if len(path.parts) == 2 and path.parts[0] in {"views", "models"}:
            (folder / path).unlink(missing_ok=True)
    for name in ("views", "models"):
        collection = folder / name
        if collection.is_dir() and not any(collection.iterdir()):
            collection.rmdir()


def write_refinement_index(
    workspace: Path, *, steps=("completion", "contacts", "appearance")
) -> Path:
    """Publish self-contained, source-checked browsing evidence for each requested refinement step."""
    from viewer.serve_results import SceneViewer

    cache = workspace / ".refinement-work"
    if any(os.path.lexists(cache / name) for name in REFINEMENT_WORK_DIRS):
        with refinement_work_session(workspace):
            return write_refinement_index(workspace, steps=steps)
    stage = workspace / "scene_refinement"
    previews = stage / "previews"
    manifest = stage / "manifest.json"
    state = json.loads(manifest.read_text())
    source_hash = file_sha256(manifest)
    completed = state["completed"]
    viewer = SceneViewer(workspace / "manifest.json", from_work=True)
    for step in steps:
        folder = previews / step
        report = viewer.data.get(step)
        public = folder / "view.json"
        previous = json.loads(public.read_text()) if public.is_file() else {}
        # Archived galleries own their images after the appearance solver is released.
        if (
            step == "appearance"
            and previous.get("room")
            and previous["source"] == source_hash
            and not (workspace / ".appearance-work/run.json").is_file()
        ):
            receipt = stage / "checkpoints/appearance/checkpoint.json"
            verified = folder / ("report.json" if step in completed else "verification.json")
            if receipt.is_file() and verified.is_file():
                saved = json.loads(receipt.read_text())
                if saved["files"].get("previews/appearance/report.json") == file_sha256(verified):
                    continue
        if not report:
            checkpoint = stage / "checkpoints" / step / "checkpoint.json"
            if (
                previous
                and previous["source"] == source_hash
                and checkpoint.is_file()
                and json.loads(checkpoint.read_text())["base"] == source_hash
            ):
                continue
            if previous and step not in completed:
                public.unlink()
                _clear_retired_assets(folder, previous, {})
                for name in ("index.md", "room.blend", "room.glb", "verification.json"):
                    (folder / name).unlink(missing_ok=True)
                if not any(folder.iterdir()):
                    folder.rmdir()
            continue
        folder.mkdir(parents=True, exist_ok=True)
        assets = _stage_assets(viewer, step, folder)
        published = step in completed
        if step == "completion":
            job = workspace / ".completion-work"
            build = job / "build"
            room = stage if published else build
            blend = room / ("room.blend" if published else "Room.blend")
            glb = room / (
                "room.glb"
                if published
                else ("baked.glb" if report["status"] == "verified_preview" else "Room.glb")
            )
            verification = folder / "report.json" if published else job / "progress.json"
            title = f"Completion {'delivery' if published else 'candidate'} · {report['status']}"
        elif step == "contacts":
            room = stage if published else workspace / ".contact-preview"
            blend, glb = room / "room.blend", room / "room.glb"
            verification = room / "previews/contacts/report.json"
            title = (
                "Contact "
                + ("delivery" if published else "candidate")
                + " · "
                + ("passed" if report.get("accepted") else "residual contacts")
            )
        else:
            room = stage if published else workspace / ".appearance-preview"
            blend, glb = room / "room.blend", room / "room.glb"
            verification = room / "previews/appearance/report.json"
            if not report.get("blend"):
                verification = workspace / ".appearance-work/progress.json"
            acceptance = report["status"]
            if report.get("blend"):
                acceptance = (
                    json.loads(verification.read_text()).get("visual_acceptance") or acceptance
                )
            title = f"Appearance {'delivery' if published else 'candidate'} · {acceptance}"
        checkpoint = stage / "checkpoints" / step
        receipt = checkpoint / "checkpoint.json"
        saved = json.loads(receipt.read_text()) if receipt.is_file() else {}
        if (
            saved
            and (published or saved["base"] == source_hash)
            and (
                published
                or (verification.is_file() and saved["receipt"] == file_sha256(verification))
            )
        ):
            blend, glb = checkpoint / "room.blend", checkpoint / "room.glb"
        has_room = blend.is_file() and (step != "appearance" or bool(report.get("blend")))
        if has_room:
            _store_file(blend, folder / "room.blend")
            if glb.is_file():
                _store_file(glb, folder / "room.glb")
        if has_room and blend.parent == checkpoint:
            for url, name in list(assets.items()):
                if name in {"room.blend", "room.glb"}:
                    assets[url] = os.path.relpath(checkpoint / name, folder)
        if verification.is_file() and not published:
            _store_file(verification, folder / "verification.json")
        record = {
            "source": source_hash,
            "data": report,
            "assets": assets,
            "room": title if has_room else None,
        }
        _save(public, [json.dumps(record, ensure_ascii=False, indent=2)])
        page = folder / "index.md"
        if str(page.relative_to(stage)) not in state.get("products_sha256", {}):
            lines = [
                "# "
                + {
                    "completion": "Object completion",
                    "contacts": "Contact correction",
                    "appearance": "Material and lighting",
                }[step],
                "",
                title if has_room else report.get("status", ""),
                "",
            ]
            if has_room:
                lines.append(
                    " · ".join(
                        _link(page, blend.parent / name, label)
                        for name, label in (
                            ("room.blend", "Blender room"),
                            ("room.glb", "Room GLB"),
                        )
                    )
                )
            lines.extend(
                [
                    "",
                    _link(
                        page,
                        folder / ("report.json" if published else "verification.json"),
                        "Verification",
                    ),
                    "",
                ]
            )
            if step == "completion":
                lines.extend(
                    ["| Proposed object | Support | Evidence frames |", "| --- | --- | --- |"]
                )
                for obj in report.get("candidates", []):
                    if obj.get("decision") == "add":
                        frames = sorted({e["frame_id"] for e in obj.get("evidence", [])})
                        lines.append(
                            f"| {obj['id']} | {obj.get('support_id') or '—'} | {', '.join(map(str, frames))} |"
                        )
            if step == "contacts":
                lines.extend(["| Object | Parent | Translation XYZ (cm) |", "| --- | --- | --- |"])
                for obj in report.get("objects", []):
                    if any(obj["delta_m"]):
                        delta = ", ".join(f"{v * 100:.2f}" for v in obj["delta_m"])
                        lines.append(
                            f"| {obj['category']} ({obj['id']}) | {obj.get('parent') or '—'} | {delta} |"
                        )
            groups = (
                [("Round " + str(r["round"]), r["views"]) for r in report.get("rounds", [])]
                + [("Delivery" if has_room else "Current", report.get("views", []))]
                if step == "appearance"
                else [
                    (
                        "Comparison",
                        report.get("frames" if step == "completion" else "scene_views", []),
                    )
                ]
            )
            lines.extend(
                [
                    "",
                    "| Step | Frame | Observation | Before | After |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for group, rows in groups:
                for row in rows:
                    frame = row.get("frame", row.get("frame_id"))
                    photo = viewer.assets.get(f"/assets/rgb-{frame}")
                    cells = [_link(page, photo, "Photo") if photo else "—"]
                    for field in ("before", "after"):
                        name = assets.get(row.get(field))
                        cells.append(_link(page, folder / name, field.title()) if name else "—")
                    lines.append(f"| {group} | {frame} | " + " | ".join(cells) + " |")
            _save(page, lines)
        _clear_retired_assets(folder, previous, record)
        if not has_room and not published:
            for name in ("room.blend", "room.glb"):
                (folder / name).unlink(missing_ok=True)
        # Older layouts linked back into the work directory. The new files above own the evidence.
        views = folder / "views"
        if views.is_dir():
            used = {folder / name for name in assets.values()}
            for path in views.iterdir():
                if path not in used and path.is_symlink():
                    path.unlink()

    index = previews / "index.md"
    room, title = stage / "room.blend", f"Published · {completed[-1]}"
    links = []
    for step in ("background", "objects", "completion", "contacts", "appearance"):
        folder = previews / step
        if step in ("background", "objects") and folder.is_dir():
            links.append(f"- [{step.capitalize()}]({step}/)")
        public = folder / "view.json"
        if public.is_file():
            detail = json.loads(public.read_text())
            if detail["source"] == source_hash:
                links.append(f"- [{step.capitalize()}]({step}/index.md)")
                if detail["room"]:
                    room, title = folder / "room.blend", detail["room"]
                    product = stage / "checkpoints" / step / "room.blend"
                    if product.is_file() and room.is_file() and product.samefile(room):
                        room = product
    if (stage / "checkpoints").is_dir():
        checks = []
        for step in ("background", "objects", "completion", "contacts", "appearance"):
            path = stage / "checkpoints" / step / "checkpoint.json"
            if path.is_file():
                record = json.loads(path.read_text())
                label = {
                    "adopted": "Adopted",
                    "candidate": "Preview handoff",
                    "snapshot": "View only",
                }[record["adoption"]]
                if record["adoption"] != "adopted" and record["base"] != source_hash:
                    label = "Earlier source"
                checks.append(
                    f"| {step.capitalize()} | {label} | " + _link(index, path, "Checkpoint") + " |"
                )
            elif (previews / step).is_dir():
                checks.append(f"| {step.capitalize()} | Visual record only | — |")
        links.extend(["", "| Step | Saved state | Files |", "| --- | --- | --- |", *checks])
    return _save(
        index,
        [
            "# Scene refinement",
            "",
            f"**Latest room** · {title} · " + _link(index, room, "Open in Blender"),
            "",
            f"Published through {completed[-1]} · "
            + _link(index, stage / "room.blend", "Blender")
            + " · "
            + _link(index, stage / "room.glb", "GLB"),
            "",
            *links,
        ],
    )

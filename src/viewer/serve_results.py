"""Serve a read-only browser for the stages published in a local scene workspace."""

import argparse
import json
import mimetypes
import os
import re
import shutil
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from ipaddress import IPv4Address, IPv4Interface
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
from plyfile import PlyData

from scene_parsing.segment_instances import instance_color
from utils.store_artifacts import file_sha256 as file_sha256_for_view


def _read_checkpoint(path: Path) -> dict:
    """An atomically published checkpoint can be absent before its first write or after promotion."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


class SceneViewer:
    """Resolve URL identifiers only to assets explicitly referenced by this scene."""

    def __init__(self, path: Path, *, from_work: bool = False):
        path = path.resolve()
        record = json.loads(path.read_text())
        self.stages = record.get("stages")
        if self.stages is None and record.get("operation") == "parse_scene":
            self.stages = {
                "scene_parsing": {
                    "manifest": str(path),
                    "status": record["status"],
                    "runtime": record.get("runtime"),
                }
            }
        if self.stages is None:
            raise ValueError("Expected a GAMES scene manifest")
        self.thumbnail = lru_cache(maxsize=192)(self._thumbnail)
        self.cloud_paths = []
        self.cloud_payload = None
        self.assets = {}
        self.frames = {}
        self.masks = {}
        self.sizes = {}
        self.data = {"scene": record["scene_id"], "stages": self.stages}
        parsing = self.stages.get("scene_parsing")
        if (
            parsing
            and "manifest" in parsing
            and parsing["status"] in {"running", "complete", "partial"}
        ):
            self._load_parsing(path.parent / parsing["manifest"])

        initial_recipe = None
        initialization = self.stages.get("scene_initialization")
        if initialization and initialization.get("manifest"):
            initial_recipe = self._load_initialization(path.parent / initialization["manifest"])

        refinement = self.stages.get("scene_refinement")
        if refinement:
            self._load_refinement(path, refinement, initial_recipe, from_work)

    def _load_refinement(self, path, refinement, initial_recipe, from_work):
        folder = path.parent / "scene_refinement"
        state = _read_checkpoint(folder / "manifest.json")
        self._load_background(path, folder, state, refinement, initial_recipe)
        runtime = state.get("runtime")
        historical = (runtime or {}).get("steps", {}).get("Object refinement")
        if historical and not historical.get("timing_basis"):
            # Old manifests summed worker durations. Overlap and pauses cannot be recovered.
            historical["seconds"] = None
            historical["timing_partial"] = True
            runtime["seconds"] = None
        refinement["runtime"] = runtime
        progress = path.parent / ".object-work/progress.json"
        published = "objects" in state.get("completed", [])
        records = state.get("objects", {}) if published else _read_checkpoint(progress)
        work_root = folder / "previews/objects" if published else progress.parent / "commits"
        self.data["refined_objects"] = self._object_reports(work_root, records, published)

        public = folder / "previews"
        if not from_work and any(
            (public / step / "view.json").is_file()
            for step in ("completion", "contacts", "appearance")
        ):
            self._load_published_previews(folder, public)
            return
        self._load_contacts(path, folder, state)
        self._load_appearance(path, folder, state)
        completion = folder / "previews/completion"
        work = path.parent / ".completion-work"
        published = "completion" in state.get("completed", [])
        report = _read_checkpoint(
            completion / "report.json" if published else work / "progress.json"
        )
        if report and (
            published or report.get("source") == file_sha256_for_view(folder / "manifest.json")
        ):
            self.data["completion"] = self._completion_report(folder, work, report, published)

    def _load_background(self, path, folder, state, refinement, initial_recipe):
        """Resolve the camera pairs and edit records for the room structure."""
        background = state.get("background", {})
        views = []
        running = not state and refinement["status"] == "running"
        live = path.parent / ".background-work"
        baseline = live / "baseline_previews"
        camera_root = baseline if running else folder
        allowed = baseline if running else folder / "previews/background"
        camera_views = (
            _read_checkpoint(baseline / "index.json") or []
            if running
            else background.get("views", [])
        )
        for item in camera_views:
            idx = item["frame"]
            if idx not in self.frames:
                raise ValueError(f"Unknown background frame {idx}")
            row = {"frame": idx, "observation": f"/assets/rgb-{idx}"}
            for label in ("before",) if running else ("before", "after"):
                image = (camera_root / item[label]).resolve()
                if not image.is_relative_to(allowed) or not image.is_file():
                    raise ValueError(f"Invalid background preview: {label}")
                url = f"/assets/background-{idx}-{label}"
                self.assets[url] = image
                row[label] = url
            views.append(row)
        process = background.get("process", {})
        preview_root = folder / "previews/background"
        rounds = background.get("rounds")
        if running:
            limit = _read_checkpoint(live / "job.json").get("max_edit_rounds")
            if limit is not None:
                rounds = {
                    "used": len(_read_checkpoint(live / "background_rounds.json")),
                    "limit": limit,
                }
            preview_root = path.parent / ".background-work/edit_previews"
            process = {"edits": _read_checkpoint(preview_root / "index.json") or []}

        def bind_preview(filename):
            image = (preview_root / filename).resolve()
            if (
                image.parent != preview_root
                or Path(filename).name != filename
                or image.suffix != ".jpg"
                or not image.is_file()
            ):
                raise ValueError("Invalid background process image")
            url = "/assets/background-process-" + filename
            self.assets[url] = image
            return url

        for surface in process.get("evidence", []):
            surface["image"] = bind_preview(surface["image"])
        for edit in process.get("edits", []):
            for view in edit["views"]:
                idx = view["frame"]
                if idx not in self.frames:
                    raise ValueError(f"Unknown edit capture {idx}")
                view.update(
                    image=bind_preview(view["image"]),
                    observation=f"/assets/rgb-{idx}",
                )
        self.data["background"] = {
            "views": views,
            "process": process,
            "quality": background.get("visual_status"),
            "geometry_passed": background.get("geometry_passed"),
            "wall_rays": background.get("wall_rays"),
            "checks": [
                {**entry, "initial": entry["recipe_sha256"] == initial_recipe}
                for entry in background.get("checks", [])
            ],
            "rounds": rounds,
            "summary": background.get("summary"),
        }

    def _load_published_previews(self, folder, public):
        """Bind the media belonging to the current published refinement."""
        for step in ("completion", "contacts", "appearance"):
            page = public / step / "view.json"
            record = _read_checkpoint(page)
            if not record or record["source"] != file_sha256_for_view(folder / "manifest.json"):
                continue
            if page.parent.resolve() != public.resolve() / step:
                raise ValueError(f"Invalid refinement preview directory: {step}")
            for url, name in record["assets"].items():
                asset = (page.parent / name).resolve()
                model = {
                    "contacts": ("/assets/room-contact.glb", "room.glb"),
                    "appearance": ("/assets/room-appearance.blend", "room.blend"),
                }.get(step)
                checkpoint_model = bool(
                    model
                    and url == model[0]
                    and asset == folder.resolve() / "checkpoints" / step / model[1]
                )
                if not asset.is_file() or not (
                    asset.is_relative_to(page.parent.resolve()) or checkpoint_model
                ):
                    raise ValueError(f"Missing or invalid {step} preview: {name}")
                if not url.startswith("/assets/") or url in self.assets:
                    raise ValueError(f"Invalid {step} asset identifier: {url}")
                self.assets[url] = asset
            self.data[step] = record["data"]

    def _load_contacts(self, path, folder, state):
        """Load scene comparisons and corrected geometry for the contact stage."""
        contact_root = (
            folder if "contacts" in state.get("completed", []) else path.parent / ".contact-preview"
        ) / "previews/contacts"
        contacts = _read_checkpoint(contact_root / "report.json")
        receipt = path.parent / ".completion-work/delivery.json"
        from_preview = contacts.get("completion_receipt")
        candidate = contacts.get("completion_candidate")
        work = path.parent / ".completion-work"
        candidate_matches = True
        if candidate:
            progress = _read_checkpoint(work / "progress.json")
            candidate_matches = (
                progress.get("status") == "needs_review"
                and progress.get("inspection") == candidate.get("inspection")
                and all(
                    (work / name).is_file()
                    and file_sha256_for_view(work / name) == candidate.get(key)
                    for name, key in (
                        ("review.json", "review_sha256"),
                        ("candidates.json", "candidates_sha256"),
                        ("candidate/Room.py", "recipe_sha256"),
                    )
                )
            )
        if (
            contacts
            and candidate_matches
            and (
                "contacts" in state.get("completed", [])
                or (
                    contacts.get("source_sha256") == file_sha256_for_view(folder / "manifest.json")
                    and (
                        not from_preview
                        or (receipt.is_file() and from_preview == file_sha256_for_view(receipt))
                    )
                )
            )
        ):
            contacts.pop("verified_files", None)
            corrected = contact_root.parents[1] / "room.glb"
            if (
                corrected.is_file()
                and corrected.resolve().parent == contact_root.parents[1].resolve()
            ):
                contacts["model"] = "/assets/room-contact.glb"
                self.assets[contacts["model"]] = corrected
            for view in contacts.get("views", []):
                filename = view["file"]
                asset = (contact_root / filename).resolve()
                if (
                    not re.fullmatch(r"(?:frame_[0-9]+\.jpg|comparison_[0-9]+\.webp)", filename)
                    or asset.parent != contact_root.resolve()
                    or not asset.is_file()
                ):
                    raise ValueError("Invalid contact comparison")
                view["image"] = "/assets/contact-" + filename
                self.assets[view["image"]] = asset
            attachment = contact_root / "overview.json"
            if "scene_views" not in contacts and attachment.is_file():
                overview = _read_checkpoint(attachment)
                if overview.get("report_sha256") == file_sha256_for_view(
                    contact_root / "report.json"
                ):
                    contacts["scene_views"] = overview["scene_views"]
            for view in contacts.get("scene_views", []):
                for phase in ("before", "after"):
                    filename = view[phase]
                    asset = (contact_root / filename).resolve()
                    if (
                        filename != f"scene_{int(view['frame'])}_{phase}.webp"
                        or asset.parent != contact_root.resolve()
                        or not asset.is_file()
                    ):
                        raise ValueError("Invalid contact overview image")
                    view[phase] = "/assets/contact-" + filename
                    self.assets[view[phase]] = asset
            self.data["contacts"] = contacts

    def _load_appearance(self, path, folder, state):
        """Load calibrated observation pairs and retained appearance rounds."""
        appearance_work = path.parent / ".appearance-work"
        appearance_root = (
            folder
            if "appearance" in state.get("completed", [])
            else path.parent / ".appearance-preview"
        )
        published_appearance = appearance_root / "previews/appearance/report.json"
        live_state = _read_checkpoint(appearance_work / "progress.json")
        final_appearance = _read_checkpoint(published_appearance)
        if final_appearance or live_state:
            value = final_appearance or live_state
            appearance = {
                k: value.get(k)
                for k in (
                    "status",
                    "source_quality",
                    "round_budget",
                    "round",
                    "phase",
                    "cursor",
                    "before",
                    "after",
                    "seconds",
                    "sessions",
                    "usage_incomplete",
                    "input_tokens",
                    "output_tokens",
                    "reason",
                    "decisions",
                )
            }
            appearance["workflow"] = value.get("workflow")
            appearance["views"] = []
            appearance["planned_batches"] = len(live_state.get("tasks", []))
            if final_appearance:
                appearance["cursor"] = live_state.get("cursor", len(value.get("decisions", [])))
            current = Path(live_state.get("current", "")).resolve()
            ids = (
                final_appearance.get("frames", [])
                if final_appearance
                else live_state.get("fit_frames", [])[:1] + live_state.get("fit_frames", [])[-1:]
            )
            ids = list(dict.fromkeys(ids))
            if final_appearance:
                checkpoint = appearance_root / "room.blend"
                if (
                    checkpoint.is_file()
                    and checkpoint.resolve().parent == appearance_root.resolve()
                ):
                    appearance["blend"] = "/assets/room-appearance.blend"
                    self.assets[appearance["blend"]] = checkpoint
            renders = {}
            if live_state and not final_appearance:
                for phase, directory in (
                    ("before", appearance_work / "baseline"),
                    ("after", current),
                ):
                    if directory.resolve().parent != appearance_work.resolve():
                        continue
                    results = _read_checkpoint(directory / "result.json")
                    renders[phase] = {
                        v["frame_id"]: Path(v["render"]) for v in results.get("views", [])
                    }
            for frame in ids:
                if frame not in self.frames:
                    raise ValueError("Unknown appearance comparison frame")
                row = {"frame": frame, "observation": f"/assets/rgb-{frame}"}
                for phase in ("before", "after"):
                    if final_appearance:
                        file = published_appearance.parent / f"{phase}_{frame}.webp"
                    else:
                        file = renders.get(phase, {}).get(frame)
                        if file is None or not file.resolve().is_relative_to(
                            appearance_work.resolve()
                        ):
                            continue
                    if file.is_file() and file.resolve().parent == file.parent.resolve():
                        url = f"/assets/appearance-{phase}-{frame}{file.suffix}"
                        self.assets[url] = file
                        row[phase] = url
                appearance["views"].append(row)
            if live_state.get("workflow") == "multiview":
                appearance["rounds"] = self._appearance_rounds(
                    appearance_work, live_state.get("fit_frames", [])
                )
            appearance["published"] = bool(final_appearance)
            self.data["appearance"] = appearance

    def _appearance_rounds(self, work: Path, frames: list[int]) -> list[dict]:
        """Pair complete shared-camera renders at consecutive, retained round boundaries."""
        from scene_refinement.appearance.check_scene_appearance import summarize_psnr

        work = work.resolve()
        tasks = _read_checkpoint(work / "run.json").get("appearance", {}).get("tasks", [])
        if not tasks or not frames or not set(frames).issubset(self.frames):
            return []

        def snapshot(folder, number):
            folder = folder.resolve()
            if not folder.is_relative_to(work):
                return None
            result = _read_checkpoint(folder / "result.json")
            paths = {v["frame_id"]: Path(v["render"]).resolve() for v in result.get("views", [])}
            if not all(
                f in paths
                and paths[f].is_relative_to(work)
                and paths[f].suffix == ".png"
                and paths[f].is_file()
                for f in frames
            ):
                return None
            score = summarize_psnr(_read_checkpoint(folder / "metrics.json"), frames)
            if not score or score["frames"] != len(frames):
                return None
            urls = {}
            for f in frames:
                urls[f] = f"/assets/appearance-round-{number}-{f}.png"
                self.assets[urls[f]] = paths[f]
            return urls, score["psnr_db"]

        previous = snapshot(work / "baseline", 0)
        rounds = []
        grouped = {}
        for task in tasks:
            grouped.setdefault(task.get("round", 1), []).append(task)
        for number, entries in sorted(grouped.items()):
            if previous is None or any(
                t["status"] not in {"accepted", "provisional", "kept", "rejected"} for t in entries
            ):
                break
            selected = [t for t in entries if t.get("candidate_selected")]
            current = previous
            if selected:
                folder = (work / selected[-1]["candidate_blend"]).parent
                current = snapshot(folder / "shared_scene", number) or snapshot(folder, number)
                if current is None:
                    break
            edits = [t for t in entries if t.get("proposal")]
            changes = [
                {
                    "target": change.get("target"),
                    "description": change.get("change"),
                    "frames": change.get("frames") or t["proposal"].get("frames", []),
                    "status": t["status"],
                }
                for t in edits
                if t.get("candidate_selected")
                for change in t["proposal"].get("changes", [])
            ]
            rounds.append(
                {
                    "round": number,
                    "calibration": any(t["phase"] == "multiview_calibration" for t in entries),
                    "outcomes": {
                        s: sum(t["status"] == s for t in edits)
                        for s in ("accepted", "provisional", "rejected", "kept")
                    },
                    "changes": changes,
                    "before_db": previous[1],
                    "after_db": current[1],
                    "views": [
                        {
                            "frame": f,
                            "observation": f"/assets/rgb-{f}",
                            "before": previous[0][f],
                            "after": current[0][f],
                        }
                        for f in frames
                    ],
                }
            )
            previous = current
        return rounds

    def _completion_report(self, folder, work, report, published):
        """Expose checked candidates and image frames exclusively from this scene."""
        root = (folder / "previews/completion" if published else work).resolve()
        report = dict(report)
        coverage_path = (
            root / ("coverage.png" if published else "view_selection/coverage.png")
        ).resolve()
        if coverage_path.is_relative_to(root) and coverage_path.is_file():
            report["coverage_map"] = "/assets/completion-coverage"
            self.assets[report["coverage_map"]] = coverage_path
        frames = {row["frame_id"]: dict(row) for row in report.get("frames", [])}
        inspection = report.get("inspection", "")
        if not published:
            last = _read_checkpoint(work / "observation.json").get("last") or {}
            if last and (not inspection or inspection == last["inspection"]):
                inspection = last["inspection"]
                if not re.fullmatch(r"inspection_[0-9]+", inspection):
                    raise ValueError("Invalid completion inspection")
                document = _read_checkpoint(work / "views" / inspection / "candidates.json")
                report.update(
                    candidates=document.get("candidates", []),
                    regions=document.get("regions", []),
                )
                report["scope"] = last.get("scope", "full")
                report.setdefault("issues", last.get("validation", {}).get("issues", []))
                review = _read_checkpoint(work / "review.json")
                if all(
                    review.get(k) == last.get(k)
                    for k in ("inspection", "source_sha256", "candidates_sha256")
                ):
                    report["object_reviews"] = {
                        row["id"]: {
                            "pass": row.get("pass"),
                            "issues": row.get("issues", []),
                        }
                        for row in review.get("objects", [])
                        if "id" in row
                    }
                for frame in last["frames"]:
                    frames.setdefault(frame, {"frame_id": frame, "reason": "candidate_evidence"})
        if inspection and not re.fullmatch(r"inspection_[0-9]+", inspection):
            raise ValueError("Invalid completion inspection")
        # Rejected candidates can reference a training photo outside the render batch.
        for obj in report.get("candidates", []):
            for view in obj.get("evidence", []):
                frames.setdefault(
                    view["frame_id"],
                    {"frame_id": view["frame_id"], "reason": "candidate_evidence"},
                )
        for frame, row in frames.items():
            if frame not in self.frames:
                raise ValueError("Unknown completion frame")
            row.update(observation=f"/assets/rgb-{frame}")
            for kind, group in (("before", "before"), ("after", inspection)):
                if not group:
                    continue
                path = (
                    root / f"{kind}-{frame}.jpg"
                    if published
                    else root / "views" / group / f"frame_{frame:05d}" / "render.png"
                ).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Completion image escaped the scene")
                if path.is_file():
                    url = f"/assets/completion-{kind}-{frame}"
                    self.assets[url] = path
                    row[kind] = url
        for obj in report.get("candidates", []):
            name = obj["id"]
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name):
                raise ValueError("Invalid completion asset ID")
            if obj["decision"] != "add" or not (
                published or report["status"] == "verified_preview"
            ):
                continue
            models = folder / "room/Objects/Procedural" if published else work / "build/assets"
            model = (
                models / name / f"{name}.glb" if published else models / f"{name}.glb"
            ).resolve()
            if model.is_relative_to(models.resolve()) and model.is_file():
                url = "/assets/model-completion-" + name
                self.assets[url] = model
                obj["model"] = url
        return {**report, "frames": list(frames.values())}

    def _object_reports(self, root, records, published):
        """Expose only the compact image and report fields bound to a committed asset."""
        objects = []
        for row in records.get("objects", []):
            name = row["name"]
            if Path(name).name != name or name in (".", ".."):
                raise ValueError("Invalid refinement object name")
            if row["status"] != "completed":
                objects.append(row)
                continue
            directory = (root / name if published else root / name / "preview").resolve()
            if not directory.is_relative_to(root.resolve()):
                raise ValueError("Refinement object escaped preview directory")
            report = json.loads((directory / "report.json").read_text())

            def bind(filename):
                image = (directory / filename).resolve()
                if (
                    image.parent != directory
                    or Path(filename).name != filename
                    or image.suffix != ".jpg"
                    or not image.is_file()
                ):
                    raise ValueError("Invalid object observation")
                url = f"/assets/refined-{name}-{filename}"
                self.assets[url] = image
                return url

            for item in report["rounds"]:
                for field in ("overview", "cage"):
                    if field in item:
                        item[field] = bind(item[field])
                for frame in item.get("frames", []):
                    for field in ("image", "depth"):
                        frame[field] = bind(frame[field])
                    frame["observation"] = f"/assets/rgb-{int(frame['frame'])}"
            objects.append(report)
        return {
            "objects": objects,
            "active": records.get("active"),
            "active_objects": records.get("active_objects", []),
            "failed_objects": records.get("failed_objects", {}),
            "scheduled_ids": records.get("scheduled_ids", []),
            "elapsed_seconds": records.get("elapsed_seconds"),
            "timing_partial": records.get("timing_partial", False),
            "published": published,
            "error": records.get("error"),
        }

    def _load_initialization(self, manifest: Path) -> str | None:
        """Expose only indexed models and previews from the selected scene's initialization."""
        folder = manifest.parent.resolve()
        state = _read_checkpoint(manifest)
        data = {"assets": [], "orientations": []}
        self.data["initialization"] = data
        self.stages["scene_initialization"]["runtime"] = state.get("runtime")

        def bind(key, relative):
            p = (folder / relative).resolve()
            if p.is_relative_to(folder) and p.is_file():
                url = "/assets/" + key
                self.assets[url] = p
                return url

        for oid, row in _read_checkpoint(folder / "assets.json").items():
            if not oid.isdecimal():
                raise ValueError("Invalid initialization asset ID")
            decision = row.get("decision") or {}
            item = dict(
                id=oid,
                category=row["category"],
                status=row["status"],
                route=decision.get("route"),
                decision={
                    key: decision[key]
                    for key in (
                        "route_vlm",
                        "reason",
                        "primitive_plan",
                        "forced_by_policy",
                    )
                    if key in decision
                },
                completeness=row.get("completeness"),
                physics=row.get("physics"),
                error=row.get("error"),
            )
            if row.get("status") == "ready":
                item["model"] = bind("model-" + oid, row["model"])
                if "preview.png" in row.get("files", {}):
                    item["preview"] = bind(
                        "preview-" + oid, Path(row["model"]).with_name("preview.png")
                    )
            data["assets"].append(item)
        if state.get("status") == "complete" or state.get("orientations_ready"):
            for oid, row in _read_checkpoint(folder / "orientations.json").items():
                item = {
                    k: row.get(k)
                    for k in (
                        "id",
                        "accepted",
                        "reason",
                        "recommended_degrees",
                        "yaw_degrees",
                        "preview_view",
                    )
                }
                if row.get("preview_view"):
                    for label in ("observation", "initial", "adopted"):
                        item[label] = bind(
                            "alignment-" + oid + "-" + label,
                            Path(row["preview_dir"]) / (label + ".png"),
                        )
                data["orientations"].append(item)
        if state.get("status") == "complete" or (
            state.get("status") == "partial"
            and state.get("failed_asset_ids")
            and state.get("products")
        ):
            for key in ("model", "blend", "preview"):
                data[key] = bind("room-" + key, state["products"][key])
            layout = _read_checkpoint(folder / state["products"]["layout"])
            data["contacts_passed"] = state["products"]["contact_checks_passed"]
            data["residuals"] = {
                kind: len(items) for kind, items in layout["contact_repair"]["final"].items()
            }
            data["objects"] = [
                {k: row.get(k) for k in ("id", "category", "parent_id", "level")}
                for row in layout.get("objects", [])
                if row.get("id", "").isdecimal()
            ]

        return state.get("products_sha256", {}).get("room/Room.py")

    def _load_parsing(self, path: Path):
        """Bind the parsing views to the recorded observations and instance inventory."""

        def asset(key, p):
            url = f"/assets/{key}"
            self.assets[url] = Path(p)
            return url

        running = self.stages["scene_parsing"]["status"] == "running"
        state = _read_checkpoint(path) if running else json.loads(path.read_text())
        if state and state.get("operation") != "parse_scene":
            raise ValueError("Expected a scene parsing manifest")
        data = {"objects": [], "frames": []}
        if state:
            manifests = {
                key: path.parent / state[key + "_manifest"]
                for key in ("depth", "instance", "evidence")
            }
            depth, inst, ev = [json.loads(p.read_text()) for p in manifests.values()]
        else:
            # The run manifest is created after view selection. Earlier stages publish separately.
            evidence = path.parent / "evidence/views.json"
            ev = _read_checkpoint(evidence)
            manifests = {
                "evidence": evidence,
                "depth": evidence.parent
                / ev.get("depth_manifest", "../observations/manifest.json"),
                "instance": evidence.parent
                / ev.get("instance_manifest", "instances/manifest.json"),
            }
            manifests["depth"] = manifests["depth"].resolve()
            depth = _read_checkpoint(manifests["depth"])
            if depth.get("status") != "complete":
                depth = _read_checkpoint(manifests["depth"].with_name(".depth-progress.json"))
                if not depth:
                    # Publication can replace the checkpoint between the two reads.
                    depth = _read_checkpoint(manifests["depth"])
            inst = _read_checkpoint(manifests["instance"])
            if inst.get("status") != "complete":
                inst = {}
            if ev.get("status") != "complete":
                ev = {}
        masks = {v["frame_id"]: v["masks"] for v in inst.get("frames", [])}
        for v in depth.get("frames", []):
            i = v["frame_index"]
            self.sizes[i] = v["image_size"]
            self.frames[i] = (Path(v["image"]), manifests["depth"].parent / v["depth"])
            if i in masks:
                self.masks[i] = manifests["instance"].parent / masks[i]
            data["frames"].append(
                {
                    "id": i,
                    "name": v["original_name"],
                    "rgb": asset(f"rgb-{i}", v["image"]),
                    "has_masks": i in masks,
                    "size": v["image_size"],
                }
            )
        # Older standalone parsing manifests embedded both sets of model judgments.
        if "objects" in state:
            outcomes = state["objects"]
            reference_root = path.parent
            decisions = state["decisions"]
        else:
            reference_root = path.parent / "evidence"
            outcomes, decisions = {}, {}
            if state:
                outcomes = json.loads((reference_root / "index.json").read_text())["objects"]
                decisions = json.loads((path.parent / "relations/reviews.json").read_text())
        boxes = {obj["id"]: obj.get("obb") for obj in inst.get("objects", [])}
        for o in ev.get("objects", inst.get("objects", [])):
            status = outcomes[str(o["id"])] if state else {"status": "pending"}
            row = {
                "id": o["id"],
                "label": o["label"],
                "obb": boxes[o["id"]],
                "views": [
                    {k: v[k] for k in ("frame_id", "bbox", "score")} for v in o.get("views", [])
                ],
                "status": status["status"],
                "reason": status.get("reason") or status.get("error"),
            }
            if o.get("grid"):
                row["grid"] = asset(f"grid-{o['id']}", manifests["evidence"].parent / o["grid"])
            if status.get("reference"):
                row["reference"] = asset(f"ref-{o['id']}", reference_root / status["reference"])
            data["objects"].append(row)
        layout_ids = {o["id"] for o in data["objects"] if o["status"] in {"ready", "structure"}}
        self.cloud_paths = [
            manifests["instance"].parent / obj["point_cloud"]
            for obj in inst.get("objects", [])
            if obj["id"] in layout_ids and obj.get("point_cloud")
        ]
        if self.cloud_paths:
            data["point_cloud"] = "/layout-points"
        for key in ("room", "geometry", "graph"):
            name = (
                "relations/geometry.json"
                if key == "geometry" and "objects" not in state
                else key + ".json"
            )
            if name in state.get("products", {}):
                product = json.loads((path.parent / name).read_text())
                if key != "room":
                    self._filter_layout_graph(product, layout_ids)
                data[key] = product
        data["status"] = self.stages["scene_parsing"]["status"]
        data["decisions"] = decisions
        self.data.update(data)

    @staticmethod
    def _filter_layout_graph(graph: dict, layout_ids: set) -> None:
        """Restrict the in-memory viewer graph to room geometry, structural instances and ready objects."""
        nodes = [
            node
            for node in graph["nodes"]
            if node["type"] != "object" or node["source_instance_id"] in layout_ids
        ]
        visible = {node["id"] for node in nodes}
        graph["nodes"] = nodes
        graph["roots"] = [oid for oid in graph["roots"] if oid in visible]
        graph["edges"] = [
            edge
            for edge in graph["edges"]
            if edge["parent"] in visible and edge["child"] in visible
        ]
        graph["unresolved"] = [item for item in graph["unresolved"] if item["id"] in visible]
        for node in nodes:
            node["children"] = [oid for oid in node["children"] if oid in visible]
            if node["parent_id"] is not None and node["parent_id"] not in visible:
                node.update(parent_id=None, relation=None, level=None)
                graph["unresolved"].append({"id": node["id"], "reason": "parent_outside_view"})

    def get(self, url: str) -> tuple[str, bytes]:
        """Read an indexed asset or render a single RGB-aligned overlay on demand."""
        if url == "/layout-points" and self.cloud_paths:
            if self.cloud_payload is None:
                self.cloud_payload = self._layout_points()
            return "application/octet-stream", self.cloud_payload
        if url == "/":
            return "text/html", files("viewer").joinpath("index.html").read_bytes()
        if url == "/summary":
            frames = self.data.get("frames", [])
            cover = (
                frames[len(frames) // 2]["rgb"]
                if frames
                else self.data.get("initialization", {}).get("preview")
            )
            summary = {"cover": cover}
            if "frames" in self.data:
                summary.update(views=len(frames), instances=len(self.data["objects"]))
            if "graph" in self.data:
                summary["relations"] = len(self.data["graph"]["edges"])
            return "application/json", json.dumps(summary).encode()
        if url == "/data":
            return "application/json", json.dumps(self.data).encode()
        if url.startswith("/thumb/"):
            return "image/jpeg", self.thumbnail(url.removeprefix("/thumb/"))
        if url in self.assets:
            p = self.assets[url]
            mime = "image/webp" if p.suffix == ".webp" else mimetypes.guess_type(p.name)[0]
            return mime or "application/octet-stream", p.read_bytes()
        mode, _, key = url.removeprefix("/").partition("/")
        if mode not in ("depth", "masks") or not key.isdecimal() or int(key) not in self.frames:
            raise KeyError(url)
        i = int(key)
        rgb, depth = self.frames[i]
        if mode == "depth":
            z = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
            if z is None:
                raise ValueError(f"Missing depth: {depth.name}")
            image = cv2.applyColorMap(np.uint8(np.clip(z / 10000, 0, 1) * 255), cv2.COLORMAP_TURBO)
            image[z == 0] = 0
        else:
            image = cv2.imread(str(rgb))
            if image is None:
                raise ValueError(f"Missing RGB: {rgb.name}")
            base = image.copy()
            h, w = image.shape[:2]
            with np.load(self.masks[i], allow_pickle=False) as pack:
                for j in np.argsort(pack["scores"], kind="stable"):
                    mask = (
                        np.unpackbits(pack["masks_packed"][j], count=w * h)
                        .reshape(h, w)
                        .astype(bool)
                    )
                    image[mask] = (
                        base[mask] * 0.45
                        + np.array(instance_color(str(pack["labels"][j]))[::-1]) * 0.55
                    )
        ok, buf = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("Could not encode preview")
        return "image/jpeg", buf.tobytes()

    def _layout_points(self) -> bytes:
        """Sample instance RGB clouds in box coordinates (scene XYZ, metres) for the layout.

        Records contain three little-endian floats and four RGBA bytes. Reserve a share
        of the sampling budget for small instances so their boxes still contain detail.
        """
        vertices = [PlyData.read(path)["vertex"].data for path in self.cloud_paths]
        total = sum(map(len, vertices))
        dtype = np.dtype([("xyz", "<f4", 3), ("rgba", "u1", 4)])
        chunks = []
        for cloud in vertices:
            if not len(cloud):
                continue
            budget = int(140_000 * (0.3 / len(vertices) + 0.7 * len(cloud) / total))
            samples = cloud[
                np.linspace(0, len(cloud) - 1, min(len(cloud), max(1, budget)), dtype=int)
            ]
            records = np.empty(len(samples), dtype=dtype)
            records["xyz"] = np.column_stack([samples[key] for key in "xyz"])
            records["rgba"][:, :3] = np.column_stack(
                [samples[key] for key in ("red", "green", "blue")]
            )
            records["rgba"][:, 3] = 255
            chunks.append(records[np.isfinite(records["xyz"]).all(axis=1)].tobytes())
        return b"".join(chunks)

    def _thumbnail(self, resource: str) -> bytes:
        """Sample native pixels for gallery previews without unpacking full-resolution masks."""
        kind, _, key = resource.partition("/")
        if kind == "assets" and "/assets/" + key in self.assets:
            image = cv2.imread(str(self.assets["/assets/" + key]), cv2.IMREAD_REDUCED_COLOR_2)
            if image is None:
                raise ValueError("Unreadable image")
            height, width = image.shape[:2]
            scale = min(1.0, 440 / max(width, height))
            image = cv2.resize(
                image,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        elif kind in {"depth", "masks"} and key.isdecimal() and int(key) in self.frames:
            fid = int(key)
            rgb, depth = self.frames[fid]
            width, height = self.sizes[fid]
            scale = min(1.0, 360 / max(width, height))
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            xs = ((np.arange(size[0]) + 0.5) * width / size[0]).astype(int)
            ys = ((np.arange(size[1]) + 0.5) * height / size[1]).astype(int)
            if kind == "depth":
                z = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
                if z is None:
                    raise ValueError("Unreadable depth")
                z = z[np.ix_(ys, xs)]
                image = cv2.applyColorMap(
                    np.uint8(np.clip(z / 10000, 0, 1) * 255), cv2.COLORMAP_TURBO
                )
                image[z == 0] = 0
            else:
                reduced = cv2.imread(str(rgb), cv2.IMREAD_REDUCED_COLOR_4)
                if reduced is None:
                    raise ValueError("Unreadable observation")
                base = cv2.resize(reduced, size, interpolation=cv2.INTER_AREA)
                image = base.copy()
                pixels = ys[:, None] * width + xs
                with np.load(self.masks[fid], allow_pickle=False) as pack:
                    packed, labels = pack["masks_packed"], pack["labels"]
                    for j in np.argsort(pack["scores"], kind="stable"):
                        mask = ((packed[j][pixels // 8] >> (7 - pixels % 8)) & 1).astype(bool)
                        image[mask] = (
                            base[mask] * 0.45
                            + np.array(instance_color(str(labels[j]))[::-1]) * 0.55
                        )
        else:
            raise KeyError(resource)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
        if not ok:
            raise ValueError("Could not encode thumbnail")
        return buf.tobytes()


class SceneLibrary:
    """List published scene manifests and dispatch assets within the selected scene."""

    def __init__(self, location: Path, *, prefer_outputs: Path | None = None):
        location = location.resolve()
        if not location.exists():
            raise FileNotFoundError(location)
        self.prefer_outputs = prefer_outputs.resolve() if prefer_outputs else None
        if self.prefer_outputs and (location.is_file() or (location / "manifest.json").is_file()):
            raise ValueError("--prefer-outputs requires an outputs directory")
        self.location = location
        self._cached_scene = lru_cache(maxsize=4)(lambda path, version: SceneViewer(path))
        self._refresh()

    def _refresh(self):
        """Discover newly published scenes and invalidate views when their manifests change."""
        location = self.location
        single = location if location.is_file() else location / "manifest.json"
        paths = [single] if single.is_file() else sorted(location.glob("*/manifest.json"))
        if self.prefer_outputs:
            # The run writes one scene manifest per scene directory, before any model steps.
            by_scene = {p.parent.name: p for p in paths}
            by_scene.update({p.parent.name: p for p in self.prefer_outputs.glob("*/manifest.json")})
            paths = [by_scene[name] for name in sorted(by_scene)]
        entries = {}
        for path in paths:
            record = json.loads(path.read_text())
            if "stages" not in record and record.get("operation") != "parse_scene":
                if path == single:
                    raise ValueError(f"Expected a scene manifest: {path}")
                continue
            scene_id = str(record["scene_id"])
            if scene_id in entries:
                raise ValueError(f"Duplicate scene ID: {scene_id}")
            manifests = [path] + [
                path.parent / stage["manifest"]
                for stage in record.get("stages", {}).values()
                if "manifest" in stage
            ]
            if record.get("stages", {}).get("scene_refinement", {}).get("status") == "running":
                manifests.append(path.parent / ".background-work/background_rounds.json")
                manifests.append(path.parent / ".background-work/edit_previews/index.json")
                manifests.append(path.parent / ".background-work/baseline_previews/index.json")
            parsing = record.get("stages", {}).get("scene_parsing", record)
            if parsing.get("status") == "running":
                folder = (path.parent / parsing.get("manifest", path)).parent
                manifests.extend(
                    folder / name
                    for name in (
                        "observations/manifest.json",
                        "observations/.depth-progress.json",
                        "evidence/instances/manifest.json",
                        "evidence/views.json",
                        "evidence/index.json",
                        "relations/reviews.json",
                    )
                )
            if "scene_refinement" in record.get("stages", {}):
                manifests.append(path.parent / ".object-work/progress.json")
                previews = path.parent / "scene_refinement/previews"
                manifests.append(previews / "index.md")
                if any(
                    (previews / step / "view.json").is_file()
                    for step in ("completion", "contacts", "appearance")
                ):
                    manifests.extend(
                        previews / step / "view.json"
                        for step in ("completion", "contacts", "appearance")
                    )
                else:
                    manifests.append(path.parent / ".contact-preview/previews/contacts/report.json")
                    manifests.append(
                        path.parent / ".contact-preview/previews/contacts/overview.json"
                    )
                    manifests.append(path.parent / ".appearance-work/progress.json")
                    manifests.append(
                        path.parent / ".appearance-preview/previews/appearance/report.json"
                    )
                    manifests.append(path.parent / ".completion-work/progress.json")
                    manifests.append(path.parent / ".completion-work/observation.json")
                    manifests.append(path.parent / ".completion-work/delivery.json")
                    manifests.extend(
                        path.parent / ".completion-work" / name
                        for name in ("review.json", "candidates.json", "candidate/Room.py")
                    )
            if "scene_initialization" in record.get("stages", {}):
                manifests.append(path.parent / "scene_initialization/assets.json")
            versions = []
            for manifest in manifests:
                try:
                    stat = manifest.stat()
                    versions.append((stat.st_ino, stat.st_mtime_ns, stat.st_size))
                except FileNotFoundError:
                    versions.append(None)
            entries[scene_id] = (
                path,
                tuple(versions),
            )
        self.entries = entries

    def _scene(self, scene_id: str) -> SceneViewer:
        return self._cached_scene(*self.entries[scene_id])

    def model_file(self, url: str) -> Path | None:
        """Resolve large models through the same published asset map as the JSON view."""
        path = urlsplit(url).path
        if path.startswith("/scenes/"):
            scene_id, _, route = path[len("/scenes/") :].partition("/")
            key = "/" + route
        elif len(self.entries) == 1:
            scene_id, key = next(iter(self.entries)), path
        else:
            return None
        if not key.startswith(("/assets/model-", "/assets/room-")):
            return None
        model = self._scene(unquote(scene_id)).assets.get(key)
        return model if model and model.suffix.lower() in {".glb", ".blend"} else None

    def get(self, url: str) -> tuple[str, bytes]:
        path = urlsplit(url).path
        if path in {
            "/vendor/three.module.js",
            "/vendor/GLTFLoader.js",
            "/vendor/OrbitControls.js",
            "/vendor/BufferGeometryUtils.js",
        }:
            return "text/javascript", files("viewer").joinpath(
                "vendor", path.split("/")[-1]
            ).read_bytes()
        if path in {"/", "/viewer.css", "/viewer.js", "/inspect_model.js"}:
            name = "index.html" if path == "/" else path[1:]
            return mimetypes.guess_type(name)[0], files("viewer").joinpath(name).read_bytes()
        if path == "/scenes":
            self._refresh()
            return "application/json", json.dumps(list(self.entries)).encode()
        if path.startswith("/scenes/"):
            scene_id, _, route = path[len("/scenes/") :].partition("/")
            if route in {"data", "summary"}:
                self._refresh()
            return self._scene(unquote(scene_id)).get("/" + route)
        if len(self.entries) == 1:
            return self._scene(next(iter(self.entries))).get(path)
        raise KeyError(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "location",
        nargs="?",
        type=Path,
        default=Path("outputs"),
        help="Outputs directory, scene directory or manifest",
    )
    parser.add_argument(
        "--prefer-outputs", type=Path, help="Show new runs here as each scene starts"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--listen", type=IPv4Interface, default=IPv4Interface("127.0.0.1/8"),
        metavar="ADDRESS/PREFIX", help="Bind to this IPv4 address and accept clients in its subnet",
    )
    args = parser.parse_args()
    viewer = SceneLibrary(args.location, prefer_outputs=args.prefer_outputs)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                model = viewer.model_file(self.path)
                if model is not None:
                    with model.open("rb") as stream:
                        self.send_response(200)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header(
                            "Content-Type",
                            mimetypes.guess_type(model.name)[0] or "application/octet-stream",
                        )
                        self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                        self.end_headers()
                        try:
                            shutil.copyfileobj(stream, self.wfile, length=256 * 1024)
                        except (BrokenPipeError, ConnectionResetError):
                            pass  # The browser switched scenes while loading the model.
                    return
                mime, body = viewer.get(self.path)
            except (KeyError, FileNotFoundError):
                self.send_error(404)
                return
            except (ValueError, OSError):
                self.send_error(422)
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return  # Browsers cancel off-screen images when switching galleries.

        def log_message(self, fmt, *args):
            pass

    class Server(ThreadingHTTPServer):
        def verify_request(self, request, client_address):
            return IPv4Address(client_address[0]) in args.listen.network

    with Server((str(args.listen.ip), args.port), Handler) as server:
        print(f"Open http://{args.listen.ip}:{server.server_port}", flush=True)
        server.serve_forever()
    return 0

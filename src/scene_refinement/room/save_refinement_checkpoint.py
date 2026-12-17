"""Save immutable refinement handoffs and restore a verified predecessor in a separate workspace."""

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from utils.store_artifacts import clone_editable_file, file_sha256, link_or_copy, publish_directory
from utils.store_artifacts import lock_directory as _lock_run
from utils.store_artifacts import read_json as _read
from utils.store_artifacts import write_stage_record as write_json

STEPS = ("background", "objects", "completion", "contacts", "appearance")
ROOM_FILES = ("room.blend", "room.glb", "scene_layout.json", "room/Room.py", "room/manifest.json")
UPSTREAM = (
    "scene_initialization/manifest.json",
    "scene_parsing/graph.json",
    "scene_parsing/observations/manifest.json",
    "scene_parsing/evidence/instances/manifest.json",
)


def ignore_browsing_indexes(directory, names):
    """Only committed steps belong in a new room snapshot."""
    directory = Path(directory)
    if directory.name == "scene_refinement":
        return set(names) & {"checkpoints"}
    if directory.parent.name == "previews" and directory.name in {
        "completion",
        "contacts",
        "appearance",
    }:
        return set(names) & {
            "view.json",
            "views",
            "models",
            "room.blend",
            "room.glb",
            "verification.json",
        }
    if directory.name != "previews":
        return set()
    manifest = directory.parent / "manifest.json"
    if not manifest.is_file():
        return set()
    completed = set(json.loads(manifest.read_text())["completed"])
    return set(names) & ({"index.md"} | ({"completion", "contacts", "appearance"} - completed))


REFINEMENT_WORK_DIRS = (
    ".completion-work",
    ".contact-preview",
    ".appearance-work",
    ".appearance-preview",
)


@contextmanager
def refinement_work_session(workspace: Path):
    """Expose signed checkpoints at their recorded paths only while a refinement command runs.

    Renames stay on the outputs filesystem, including links to an external GPU scratch disk.
    A killed process can leave a partial checkout; the next invocation reconciles each name.
    """
    cache = workspace / ".refinement-work"
    cache.mkdir(parents=True, exist_ok=True)
    with _lock_run(cache):
        for name in REFINEMENT_WORK_DIRS:
            if os.path.lexists(cache / name) and os.path.lexists(workspace / name):
                raise FileExistsError(f"Conflicting refinement checkpoints: {workspace / name}")
        with _lock_run(workspace):
            for name in REFINEMENT_WORK_DIRS:
                saved = cache / name
                if os.path.lexists(saved):
                    saved.rename(workspace / name)
        try:
            yield
        finally:
            with _lock_run(workspace):
                for name in REFINEMENT_WORK_DIRS:
                    active = workspace / name
                    if os.path.lexists(active):
                        active.rename(cache / name)


def _copy(source, target):
    """Share immutable products on one volume, copy across volumes, and isolate editable text."""
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() in {".blend", ".glb", ".png", ".webp", ".jpg", ".ply"}:
        link_or_copy(source.resolve(strict=True), target)
        return
    shutil.copy2(source, target)


def _member(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid checkpoint product: {name}")
    source = root / path
    if not source.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Checkpoint product escaped its directory: {name}")
    return source


def _verify(root, files):
    for name, expected in files.items():
        if file_sha256(_member(root, name)) != expected:
            raise ValueError(f"Changed checkpoint product: {root / name}")


def _id(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def carry_checkpoints(source: Path, destination: Path) -> None:
    """Attach existing checkpoints after hashing the new adopted room, before its atomic exchange."""
    checkpoints = source / "checkpoints"
    if checkpoints.is_dir():
        shutil.copytree(checkpoints, destination / "checkpoints", copy_function=os.link)


class RefinementCheckpoints:
    """Own the completed room for each step, its provenance and the evidence required for handoff."""

    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()
        self.stage = self.workspace / "scene_refinement"
        self.root = self.stage / "checkpoints"

    def verify(self, checkpoint: Path, step: str, *, preview: bool) -> dict:
        """Check scene identity, upstream inputs, adoption policy and every recorded product."""
        record = _read(checkpoint / "checkpoint.json")
        content = {k: v for k, v in record.items() if k != "id"}
        if (
            record["id"] != _id(content)
            or record["scene"] != self.workspace.name
            or record["step"] != step
        ):
            raise ValueError(f"Invalid {step} checkpoint for {self.workspace.name}")
        if record["adoption"] == "snapshot" or (record["adoption"] != "adopted" and not preview):
            raise ValueError(
                f"{step} checkpoint is {record['adoption']}; cannot use it for this run"
            )
        if not set(ROOM_FILES).issubset(record["files"]) or set(record["inputs"]) != set(UPSTREAM):
            raise ValueError(f"Incomplete {step} checkpoint")
        adopted = record["adoption"] == "adopted"
        receipt = "manifest.json" if adopted else f"previews/{step}/report.json"
        if (
            record["adoption"] not in {"adopted", "candidate"}
            or record["files"].get(receipt) != record["receipt"]
        ):
            raise ValueError(f"Inconsistent {step} checkpoint receipt")
        if adopted and (
            record["base"] != record["receipt"]
            or _read(checkpoint / receipt)["completed"][-1] != step
        ):
            raise ValueError(f"Wrong adopted room for {step}")
        _verify(self.workspace, record["inputs"])
        _verify(checkpoint, record["files"])
        return record

    def preview_input(self, step: str) -> Path | None:
        """Resolve a current candidate with the same adopted base as the active workspace."""
        path = self.root / step
        if not (path / "checkpoint.json").is_file():
            return None
        record = self.verify(path, step, preview=True)
        position = STEPS.index(step)
        if position and record["parent"]:
            parent = self.root / STEPS[position - 1] / "checkpoint.json"
            if parent.is_file() and _read(parent)["id"] != record["parent"]:
                raise ValueError(f"{step} checkpoint belongs to a previous parent version")
        if record["base"] != file_sha256(self.stage / "manifest.json"):
            raise ValueError(f"{step} checkpoint belongs to a different adopted room")
        return path

    def _share_object_assets(self, step: str, folder: Path, files: dict) -> None:
        """Link equal object meshes to a verified predecessor even when a solver cloned its inputs."""
        meshes = {
            name: digest
            for name, digest in files.items()
            if name.startswith("room/Objects/") and name.endswith(".glb")
        }
        for parent in reversed(STEPS[: STEPS.index(step)]):
            previous = self.root / parent
            receipt = previous / "checkpoint.json"
            if not meshes or not receipt.is_file():
                continue
            known = _read(receipt)["files"]
            for name, digest in list(meshes.items()):
                if known.get(name) != digest:
                    continue
                old, current = _member(previous, name), _member(folder, name)
                if not old.samefile(current):
                    if file_sha256(old) != digest or file_sha256(current) != digest:
                        raise ValueError(f"Changed shared object mesh: {name}")
                    with tempfile.TemporaryDirectory(dir=folder) as tmp:
                        replacement = Path(tmp) / "mesh"
                        os.link(old, replacement)
                        replacement.replace(current)
                del meshes[name]

    def save(self, step: str) -> Path | None:
        """Freeze one completed result. A partial or unverified delivery stays explicitly view-only."""
        if step not in STEPS:
            raise ValueError(f"Unknown refinement step: {step}")
        manifest = self.stage / "manifest.json"
        if not manifest.is_file():
            return None
        state = _read(manifest)
        base = file_sha256(manifest)
        if state.get("scene_id") != self.workspace.name or state.get(
            "source_sha256"
        ) != file_sha256(self.workspace / "scene_initialization/manifest.json"):
            raise ValueError("Refinement source does not match this scene initialization")
        completed = state["completed"]
        dest = self.root / step
        old_path = dest / "checkpoint.json"
        old = _read(old_path) if old_path.is_file() else {}
        if step in completed[:-1]:
            return dest if old else None
        source = self.stage
        record_file = manifest
        adoption = "adopted"
        job = self.workspace / ".completion-work"
        if step != completed[-1]:
            adoption = "candidate"
            if step == "completion":
                record_file = job / "progress.json"
            elif step in {"contacts", "appearance"}:
                source = self.workspace / (
                    ".contact-preview" if step == "contacts" else ".appearance-preview"
                )
                record_file = source / "previews" / step / "report.json"
            if not record_file.is_file() or step in {"background", "objects"}:
                return dest if old else None
        report = _read(record_file)
        receipt = file_sha256(record_file)
        if (
            old.get("base") == base
            and old.get("receipt") == receipt
            and old.get("adoption") in {adoption, "snapshot"}
        ):
            self._share_object_assets(step, dest, old["files"])
            return dest
        if adoption == "candidate" and step == "completion":
            if report.get("source") != base:
                raise ValueError("Completion candidate belongs to a different adopted room")
            if report["status"] != "verified_preview":
                if report["status"] != "needs_review" or not report.get("inspection"):
                    return None
                adoption = "snapshot"
        self.root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=self.root) as temporary:
            out = Path(temporary) / step
            out.mkdir()
            if adoption == "adopted":
                _verify(source, state["products_sha256"])
                for name in (*state["products_sha256"], "manifest.json"):
                    _copy(_member(source, name), out / name)
            elif step == "completion":
                build = job / "build"
                saved = _read(job / "observation.json")
                _verify(build, saved["artifacts"])
                if saved["last"]["inspection"] != report["inspection"]:
                    raise ValueError("Completion inspection changed")
                for src, target in (
                    ("Room.blend", "room.blend"),
                    ("baked.glb" if adoption == "candidate" else "Room.glb", "room.glb"),
                    ("room_layout.json", "scene_layout.json"),
                ):
                    _copy(build / src, out / target)
                _copy(record_file, out / "previews/completion/report.json")
                if adoption == "candidate":
                    from ..complete_scene_objects import (
                        install_completion_assets,
                        verified_completion_preview,
                    )

                    additions = verified_completion_preview(job, base)
                    shutil.copytree(self.stage / "room", out / "room", copy_function=_copy)
                    recipe = out / "room/Room.py"
                    recipe.unlink()
                    _copy(job / "candidate/Room.py", recipe)
                    install_completion_assets(job, out / "room", additions, copy_asset=_copy)
                    _copy(job / "delivery.json", out / "previews/completion/delivery.json")
            else:
                if step == "contacts":
                    if (
                        report.get("source_sha256") != base
                        or report.get("input_step") != "completion"
                        or report.get("graph_sha256")
                        != file_sha256(self.workspace / "scene_parsing/graph.json")
                    ):
                        raise ValueError("Contact preview belongs to different inputs")
                    inherited = {
                        n: h
                        for n, h in state["products_sha256"].items()
                        if n.startswith("room/") and n not in report["verified_files"]
                    }
                    _verify(source, inherited)
                    proof = report.get("completion_candidate")
                    if proof:
                        _verify(
                            job,
                            {
                                name: proof[key]
                                for name, key in (
                                    ("review.json", "review_sha256"),
                                    ("candidate/Room.py", "recipe_sha256"),
                                    ("candidates.json", "candidates_sha256"),
                                )
                            },
                        )
                    elif report.get("completion_receipt"):
                        delivery = job / "delivery.json"
                        if not delivery.is_file():
                            delivery = self.root / "completion/previews/completion/delivery.json"
                        if file_sha256(delivery) != report["completion_receipt"]:
                            raise ValueError("Contact preview refers to a different completion")
                    elif "completion" not in completed:
                        raise ValueError("Missing completion provenance for contact preview")
                elif report["source_sha256"] != file_sha256(
                    (
                        self.root / "contacts"
                        if (self.root / "contacts/room.blend").is_file()
                        else self.workspace / ".contact-preview"
                    )
                    / "room.blend"
                ):
                    raise ValueError("Appearance preview refers to a different contact room")
                _verify(source, report["verified_files"])
                for name in ("room.blend", "room.glb", "scene_layout.json"):
                    _copy(source / name, out / name)
                shutil.copytree(source / "room", out / "room", copy_function=_copy)
                _copy(record_file, out / "previews" / step / "report.json")
            if adoption != "snapshot" and any(not (out / name).is_file() for name in ROOM_FILES):
                raise ValueError(f"Incomplete editable room for {step}")
            files = {
                str(p.relative_to(out)): file_sha256(p)
                for p in sorted(out.rglob("*"))
                if p.is_file()
            }
            self._share_object_assets(step, out, files)
            predecessor = STEPS.index(step) - 1
            parent = (
                self.root / STEPS[predecessor] / "checkpoint.json" if predecessor >= 0 else None
            )
            record = dict(
                scene=self.workspace.name,
                step=step,
                adoption=adoption,
                base=base,
                receipt=receipt,
                parent=_read(parent)["id"] if parent and parent.is_file() else None,
                inputs={name: file_sha256(self.workspace / name) for name in UPSTREAM},
                files=files,
            )
            record["id"] = _id(record)
            write_json(out / "checkpoint.json", record)
            if not dest.exists():
                out.rename(dest)
            else:
                archive = self.root / "history" / step / old["id"]
                archive.parent.mkdir(parents=True, exist_ok=True)
                if not archive.exists():
                    archived = Path(temporary) / "old"
                    shutil.copytree(dest, archived, copy_function=os.link)
                    archived.rename(archive)
                publish_directory(out, dest, exchange=True)
        return dest

    def release_appearance_work(self, checkpoint: Path) -> None:
        """Discard solver intermediates only after verifying an independently viewable handoff."""
        record = self.verify(checkpoint, "appearance", preview=True)
        folder = self.stage / "previews/appearance"
        page = _read(folder / "view.json")
        if (
            record["base"] != file_sha256(self.stage / "manifest.json")
            or page["source"] != record["base"]
        ):
            raise ValueError("Appearance checkpoint or gallery belongs to another room")
        url = page["data"].get("blend")
        if (
            not page["room"]
            or not url
            or not (folder / page["assets"][url]).samefile(checkpoint / "room.blend")
        ):
            raise ValueError("Appearance gallery does not reference the verified checkpoint")
        for name in page["assets"].values():
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        work = self.workspace / ".appearance-work"
        preview = self.workspace / ".appearance-preview"
        remove_preview = (
            record["adoption"] == "candidate" and preview.is_dir() and not preview.is_symlink()
        )
        if (
            remove_preview
            and file_sha256(preview / "previews/appearance/report.json") != record["receipt"]
        ):
            raise ValueError("Appearance preview differs from the saved checkpoint")
        folders = (
            "passes",
            "baseline",
            "current",
            "inspect",
            "publish",
            "delivery",
            "light_fixture_evidence",
            "readback",
            "masked_texture_restoration",
        )
        files = (
            "progress.json",
            "inventory.json",
            "views.json",
            "delivery_selection.json",
            "usage_origin.json",
            "run.json",
        )
        ledger = work / "run.json"
        if ledger.is_file():
            state = _read(ledger)
            delivered = work / "delivery/room.blend"
            expected = record["files"]["room.blend"]
            receipt = state["appearance"].get("artifacts", {}).get(str(delivered))
            if receipt is not None and receipt != expected:
                raise ValueError("Appearance work differs from the saved checkpoint")
            if delivered.is_file():
                if (
                    not delivered.samefile(checkpoint / "room.blend")
                    and file_sha256(delivered) != expected
                ):
                    raise ValueError("Appearance work differs from the saved checkpoint")
            elif receipt is None:
                raise ValueError("Appearance work has no matching room for the saved checkpoint")
            if receipt is None:
                # Keep a single proof until all scratch is removed, including across interrupted cleanup.
                state["appearance"]["artifacts"] = {str(delivered): expected}
                write_json(ledger, state)
        elif any(
            (work / name).exists() or (work / name).is_symlink() for name in (*folders, *files)
        ):
            raise ValueError("Missing receipt for the appearance work directory")
        # Preserve unrelated files and an optional workspace mapping to another disk.
        for name in folders:
            directory = work / name
            if directory.is_symlink():
                directory.unlink()
            elif directory.is_dir():
                shutil.rmtree(directory)
        for name in files:
            (work / name).unlink(missing_ok=True)
        if work.is_dir() and not work.is_symlink() and not any(work.iterdir()):
            work.rmdir()
        if remove_preview:
            shutil.rmtree(preview)

    def fork(self, checkpoint: Path, next_step: str, *, preview: bool) -> None:
        """Initialize a new output root for the immediate successor, preserving the original run."""
        checkpoint = checkpoint.resolve(strict=True)
        source_stage = next(
            (
                p
                for p in checkpoint.parents
                if p.name == "scene_refinement" and (p / "checkpoints").is_dir()
            ),
            None,
        )
        if source_stage is None or not checkpoint.is_relative_to(source_stage / "checkpoints"):
            raise ValueError("Select a directory under scene_refinement/checkpoints")
        original = RefinementCheckpoints(source_stage.parent)
        with _lock_run(original.workspace):
            index = STEPS.index(next_step)
            if index == 0 or original.workspace.name != self.workspace.name:
                raise ValueError("Expected the same scene and the immediate predecessor checkpoint")
            expected = STEPS[index - 1]
            record = original.verify(checkpoint, expected, preview=preview)
            if self.workspace.exists():
                raise FileExistsError(
                    "Choose an unused --output-root for the new branch; continue it without --from-checkpoint"
                )
            adopted = checkpoint
            if record["adoption"] != "adopted":
                matches = [
                    p.parent
                    for p in original.root.rglob("checkpoint.json")
                    if _read(p)["adoption"] == "adopted" and _read(p)["receipt"] == record["base"]
                ]
                if not matches:
                    raise ValueError("Missing the adopted base for this candidate")
                adopted = matches[0]
                original.verify(adopted, _read(adopted / "checkpoint.json")["step"], preview=False)
            self.workspace.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".checkpoint-branch-", dir=self.workspace.parent
            ) as tmp:
                branch = Path(tmp) / self.workspace.name
                branch.mkdir()
                for name in ("scene_parsing", "scene_initialization"):
                    # These stages contain calibrated inputs and model assets shared by all branches.
                    shutil.copytree(original.workspace / name, branch / name, copy_function=_copy)
                stage = branch / "scene_refinement"
                state = _read(adopted / "manifest.json")
                stage.mkdir()
                for name in (*state["products_sha256"], "manifest.json"):
                    target = stage / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if name in {"room.blend", "room.glb"} or name.startswith("room/"):
                        clone_editable_file(_member(adopted, name), target)
                    else:
                        _copy(_member(adopted, name), target)
                for path in dict.fromkeys((adopted, checkpoint)):
                    step = _read(path / "checkpoint.json")["step"]
                    shutil.copytree(path, stage / "checkpoints" / step, copy_function=_copy)
                project = _read(original.workspace / "manifest.json")
                project["stages"]["scene_refinement"] = {
                    "manifest": "scene_refinement/manifest.json",
                    "status": state["status"],
                }
                write_json(branch / "manifest.json", project)
                # Check the materialized source before making a partially copied branch discoverable.
                _verify(stage, state["products_sha256"])
                publish_directory(branch, self.workspace, exchange=False)

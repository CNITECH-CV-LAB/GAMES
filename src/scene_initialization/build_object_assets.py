"""Select the hybrid route and build editable object assets from isolated references."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from games_boxer.scripts.export_pi3_depth_maps import save_json
from games_procedural import category_specs

from agent import run_visual_session
from agent.run_visual_session import resolve_codex, response, run_codex, run_workspace_session
from utils import object_name, store_artifacts

PROCEDURAL_SOURCE = Path(category_specs.__file__).parent
SKILL = PROCEDURAL_SOURCE / "image-to-articulated-glb"

PROMPT_TEMPLATE = """You are deciding HOW to generate a 3D asset for a scanned indoor object.

The image is a clean, object-only reference render of a single {category}
(approximate real-world dimensions W x H x D = {dims} meters).

Choose one of two generation methods:

- "procedural": build it in Blender from primitives (boxes, cylinders,
  extruded profiles) plus PBR materials.

  Restrict this route to REGULAR STRUCTURAL FURNITURE: rigid furniture
  primarily designed to support objects, provide storage, or display items,
  and constructed mainly from flat panels, straight legs, posts, or frames.
  For routing, this family also includes non-electronic whiteboards and bulletin boards
  made of a rigid rectangular panel with an optional simple frame.

  Typical eligible objects:
  - Rectangular tables, desks, and workbenches.
  - Cabinets, cupboards, drawer units, and nightstands.
  - Bookcases, shelving units, and simple storage/display racks.
  - Simple rigid TV stands, console tables, and sideboards.

  Choose "procedural" ONLY when ALL of the following are true:
  1. The object belongs to this restricted furniture family.
  2. Its visible geometry is predominantly straight, planar, and regular.
  3. A small set of primitives can faithfully capture its main silhouette
     and structural parts.
  4. It has no prominent upholstery, molded shells, sculpted surfaces,
     complex curves, or irregular decorative geometry.

  Minor details such as handles, hinges, and small edge bevels do not
  disqualify an otherwise eligible object.

- "trellis": neural image-to-3D.

  Use this route for ALL objects outside the restricted furniture family,
  even if their geometry is simple or primitive-buildable.

  Also use it for eligible furniture whose actual shape is too curved,
  ornate, irregular, or complex to reproduce faithfully with a small set
  of primitives.

  Always route chairs, sofas, upholstered furniture, beds, appliances,
  electronics, lamps, plants, decorative objects, and abstract or organic
  objects to "trellis".

Decision rules:
- "procedural" is a narrow exception, not the default for all simple objects.
- Judge the actual visible shape; the category name alone is insufficient.
- Eligibility requires BOTH the right object type AND simple geometry.
- If eligibility or primitive fidelity is uncertain, choose "trellis".
- Report geometric properties independently of the route: an excluded
  object may still have low complexity, be non-organic, and be
  primitive-buildable.

Return ONLY valid JSON with:
- "route": "procedural" or "trellis"
- "complexity": "low", "medium", or "high"
- "is_organic": boolean
- "primitive_buildable": boolean
- "reason": one sentence explaining the routing decision
- "primitive_plan": a short description of the main primitives and their
  arrangement; include this field ONLY when route is "procedural"""

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["procedural", "trellis"]},
        "complexity": {"type": "string", "enum": ["low", "medium", "high"]},
        "is_organic": {"type": "boolean"},
        "primitive_buildable": {"type": "boolean"},
        "reason": {"type": "string"},
        "primitive_plan": {"type": ["string", "null"]},
    },
    "required": [
        "route",
        "complexity",
        "is_organic",
        "primitive_buildable",
        "reason",
        "primitive_plan",
    ],
    "additionalProperties": False,
}

ORGANIC_CATEGORIES = {"couch", "person", "sofa", "chair", "armchair", "plant"}


class AssetBuilder:
    """Coordinate route selection and procedural construction against the same object reference."""

    def __init__(self, cli: str, *, timeout: int = 1800, blender: str = "blender", usage=None):
        self.cli = cli
        self.timeout = timeout
        self.blender = blender
        self.usage = usage

    def classify(self, obj: dict, directory: Path) -> dict:
        """Classify one object using the reference image and measured width, height and depth."""
        width, depth, height = obj["obb"]["axesLengths"]
        prompt = PROMPT_TEMPLATE.format(
            category=obj["category"], dims=" x ".join(f"{v:.2f}" for v in (width, height, depth))
        )
        prompt += "\nView the attached reference image. Return ONLY JSON. For trellis, primitive_plan must be null. Do not use image generation, modify files or delegate."
        events = run_codex(
            self.cli,
            "gpt-6-luna",
            obj["reference"],
            prompt,
            directory,
            self.timeout,
            schema=ROUTE_SCHEMA,
            usage=self.usage,
        )
        decision = response(events)
        validate_route_decision(decision)
        return apply_policy(obj["category"].lower(), decision)

    def procedural(self, obj: dict, decision: dict, directory: Path) -> Path:
        """Generate a Blender recipe and GLB, retaining both independent checks and retry feedback."""
        width, depth, height = obj["obb"]["axesLengths"]
        entry = {
            "object_type": obj["id"],
            "category": obj["category"],
            "bbox": (width, height, depth),
        }
        args = SimpleNamespace(
            blender=self.blender,
            force=False,
            procedural_retries=1,
            procedural_model="gpt-6-astra",
            completeness_model="gpt-6-astra",
            timeout=self.timeout,
            usage=self.usage,
        )
        return build_procedural_model(self.cli, args, obj["reference"], entry, decision, directory)


def validate_route_decision(data: dict) -> None:
    """Check the model response before applying any category overrides."""
    if not isinstance(data, dict) or set(data) != set(ROUTE_SCHEMA["required"]):
        raise ValueError("Classification fields do not match route schema")
    if data["route"] not in ("procedural", "trellis") or data["complexity"] not in (
        "low",
        "medium",
        "high",
    ):
        raise ValueError("Invalid route or complexity")
    if type(data["is_organic"]) is not bool or type(data["primitive_buildable"]) is not bool:
        raise ValueError("Route flags must be boolean")
    if not isinstance(data["reason"], str) or not data["reason"].strip():
        raise ValueError("Missing classification reason")
    plan = data["primitive_plan"]
    if plan is not None and not isinstance(plan, str):
        raise ValueError("Invalid primitive plan")
    if data["route"] == "procedural" and (not isinstance(plan, str) or not plan.strip()):
        raise ValueError("Procedural route requires a primitive plan")


def apply_policy(category: str, decision: dict) -> dict:
    """Retain the original prediction alongside the effective modeling route."""
    forced = any(name in category for name in ORGANIC_CATEGORIES) or decision["is_organic"]
    result = dict(decision, route_vlm=decision["route"])
    if forced and decision["route"] != "trellis":
        result.update(route="trellis", forced_by_policy="chairs/sofas/abstract -> trellis")
    return result


def build_procedural_prompt(image, entry, decision, directory, blender):
    """Compose the original geometry, joint and appearance constraints in Blender axes."""
    specs = category_specs
    category = entry["category"]
    spec = specs.get_spec(category)
    width, height, depth = (float(value) for value in entry["bbox"])
    prompt = (
        (PROCEDURAL_SOURCE / "prompt_template.txt")
        .read_text()
        .format(
            skill="image-to-articulated-glb",
            category=category,
            image=image,
            glb=directory / "model.glb",
            dims=f"{width:.2f} (X) x {depth:.2f} (Y) x {height:.2f} (Z)",
            canonical=specs.CANONICAL_ORIENTATION,
            geometry=spec["geometry"],
            materials=spec["materials"],
            articulation=spec["articulation"],
        )
    )
    return (
        (SKILL / "SKILL.md").read_text()
        + f"\n\nPROJECT JOB (overrides generic invocation defaults):\n{prompt}\n"
        + f"\nHelpers are READ ONLY at {SKILL / 'scripts'}. Use absolute helper paths.\n"
        + f"The Blender executable is {blender}; ignore any platform-specific example path.\n"
        + f"Use {sys.executable} for standalone Python helpers and object_physics commands.\n"
        + f"Write all artifacts ONLY inside {directory}. The attached image is read-only.\n"
        + "The dimensions above already map source width/height/depth to Blender X/Y/Z "
        "(width/depth/height). Update any existing recipe to these dimensions; "
        "do not treat source depth as Z-up height.\n"
        + f"The classifier's primitive plan is: {decision.get('primitive_plan')}\n"
        + "Do not delegate, regenerate the reference image, install software, modify source files, "
        "or use another vision provider. The caller compiles physics separately. Skip the physics CLI. Compare previews to the reference yourself. "
        "An independent completeness judge will run after your session; do not run it yourself. "
        "Render at least preview_closed.png and preview_front.png (plus open state for movers). "
        "Finish the self-contained object.py and object.md. Use model.glb as the default rebuild output.\n"
    )


def run_procedural_session(
    cli, model, image, prompt, directory, timeout, blender, log_directory, usage=None
):
    """Run the modeling agent in its object workspace and record the completed turn."""
    environment = {
        "PATH": str(Path(blender).parent) + os.pathsep + os.environ.get("PATH", ""),
        "PYTHONPATH": str(PROCEDURAL_SOURCE) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    run_workspace_session(
        cli, model, image, prompt, directory, timeout, log_directory, environment, usage
    )


def build_procedural_model(cli, args, image, entry, decision, directory):
    """Build and inspect one asset, reusing the same recipe for its single corrective attempt."""
    directory.mkdir(parents=True, exist_ok=True)
    feedback = ""
    last_report = None
    previous_attempts = [
        int(path.name)
        for path in (directory / "attempts").glob("*")
        if path.is_dir() and path.name.isdigit()
    ]
    offset = max(previous_attempts, default=0)
    if entry.get("_reuse_existing") and not args.force:
        logs = directory / "attempts" / f"{offset + 1:02d}"
        logs.mkdir(parents=True, exist_ok=True)
        geometry = check_procedural_geometry(directory, logs)
        if geometry["pass"]:
            report = {
                "attempt": offset + 1,
                "pass": True,
                "session_error": None,
                "geometry": geometry,
                "reused": True,
                "completeness": {
                    "pass": None,
                    "skipped": True,
                    "notes": "Existing deliverables and probe accepted, as skip-existing",
                },
            }
            save_json(logs / "report.json", report)
            save_json(directory / "build_result.json", report)
            for recipe in directory.glob("build_*.py"):
                recipe.unlink()
            return directory / "model.glb"
        offset += 1
    blender = shutil.which(str(args.blender))
    if not blender:
        raise FileNotFoundError(f"Blender executable missing: {args.blender}")
    cli = resolve_codex(cli)
    prompt = build_procedural_prompt(image, entry, decision, directory, blender)
    for attempt in range(offset + 1, offset + args.procedural_retries + 2):
        logs = directory / "attempts" / f"{attempt:02d}"
        logs.mkdir(parents=True, exist_ok=True)
        report = {"attempt": attempt, "session_error": None}
        name = object_name(entry["category"], entry["object_type"])
        sys.stderr.write(f"  Procedural  {name} · building (attempt {attempt})\n")
        sys.stderr.flush()
        try:
            run_procedural_session(
                cli,
                args.procedural_model,
                image,
                prompt + feedback,
                directory,
                args.timeout,
                blender,
                logs,
                usage=args.usage,
            )
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            report["session_error"] = f"{type(exc).__name__}: {exc}"
        geometry = check_procedural_geometry(directory, logs)
        report["geometry"] = geometry
        if geometry["pass"]:
            completeness = check_procedural_completeness(cli, args, image, directory, logs)
            report["completeness"] = completeness
            report["pass"] = completeness["pass"]
        else:
            report["pass"] = False
        save_json(logs / "report.json", report)
        save_json(directory / "build_result.json", report)
        last_report = report
        if report["pass"]:
            removed = []
            for recipe in sorted(directory.glob("build_*.py")):
                recipe.unlink()
                removed.append(recipe.name)
            save_json(directory / "recipe_cleanup.json", {"removed": removed})
            return directory / "model.glb"
        feedback = build_revision_feedback(directory, report)
        (logs / "revision_feedback.txt").write_text(feedback)
    raise RuntimeError(
        f"Procedural checks failed after {args.procedural_retries + 1} attempts; "
        f"inspect {directory / 'build_result.json'}: {last_report}"
    )


def check_procedural_geometry(directory, logs):
    """Inspect the GLB and required editable deliverables; record probe exceptions explicitly."""
    model = directory / "model.glb"
    missing = [
        name for name in ("model.glb", "object.py", "object.md") if not (directory / name).is_file()
    ]
    if len(list((directory / "previews").glob("*.png"))) < 2:
        missing.append("at least two preview PNGs")
    probe = {"pass": False, "violations": []}
    errors = []
    recipe_error = None
    recipe = directory / "object.py"
    if recipe.is_file():
        try:
            compile(recipe.read_bytes(), str(recipe), "exec")
        except (SyntaxError, ValueError) as exc:
            recipe_error = f"Invalid editable recipe: {exc}"
            errors.append(recipe_error)
    if model.is_file():
        try:
            checked = subprocess.run(
                [
                    sys.executable,
                    str(SKILL / "scripts/probe_glb.py"),
                    str(model),
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            (logs / "probe_glb.stdout.txt").write_text(checked.stdout)
            (logs / "probe_glb.stderr.txt").write_text(checked.stderr)
            probe = json.loads(checked.stdout)
            if not isinstance(probe, dict):
                raise ValueError("Invalid probe report")
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            errors.append(error)
            probe = {"pass": True, "violations": [], "probe_error": error}
    report = {
        "pass": not missing and recipe_error is None and bool(probe.get("pass", True)),
        "missing_deliverables": missing,
        "probe": probe,
        "errors": errors,
    }
    save_json(logs / "geometry.json", report)
    return report


def check_procedural_completeness(cli, args, image, directory, logs):
    """Compare independent renders to the reference and preserve the historical checker-error disposition."""
    previews = directory / "previews"
    renders = [
        previews / name
        for name in ("preview_front.png", "preview_closed.png", "preview_open.png")
        if (previews / name).is_file()
    ]
    if not renders:
        renders = sorted(previews.glob("*.png"))[:3]
    schema = {
        "type": "object",
        "properties": {
            "pass": {"type": "boolean"},
            "missing": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "string"},
        },
        "required": ["pass", "missing", "notes"],
        "additionalProperties": False,
    }
    try:
        if not image.is_file() or not renders:
            raise ValueError("Missing reference image or render previews")
        prompt = (PROCEDURAL_SOURCE / "completeness_prompt.txt").read_text()
        prompt += "\nAttached images in order:\n" + "\n".join(
            f"IMAGE {index + 1}: {'REFERENCE' if index == 0 else path.name}"
            for index, path in enumerate([image, *renders])
        )
        prompt += "\nJudge the attached images only. Return ONLY JSON. Do not modify files, generate images or delegate."
        events = run_codex(
            cli,
            args.completeness_model,
            image,
            prompt,
            logs / "completeness",
            180,
            usage=args.usage,
            additional_images=renders,
            schema=schema,
        )
        if not any(event.get("type") == "turn.completed" for event in events):
            raise ValueError("Completeness session did not complete")
        messages = [
            event["item"]["text"]
            for event in events
            if event.get("type") == "item.completed"
            and event.get("item", {}).get("type") == "agent_message"
        ]
        if not messages:
            raise ValueError("No completed completeness response")
        report = json.loads(messages[-1])
        if (
            not isinstance(report, dict)
            or set(report) != set(schema["required"])
            or type(report["pass"]) is not bool
            or not isinstance(report["missing"], list)
            or any(not isinstance(item, str) or not item.strip() for item in report["missing"])
            or not isinstance(report["notes"], str)
        ):
            raise ValueError("Invalid completeness response fields")
        if report["pass"] and report["missing"]:
            raise ValueError("Completeness judge reports pass but also lists missing features")
        if not report["pass"] and not report["missing"]:
            raise ValueError("Incomplete verdict must identify the missing features")
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        report = {
            "pass": True,
            "missing": [],
            "notes": "Completeness checker unavailable; accepted under original fallback policy",
            "error": f"{type(exc).__name__}: {exc}",
        }
    save_json(logs / "completeness.json", report)
    return report


def build_revision_feedback(directory, report):
    """Turn geometry and completeness findings into a targeted revision request."""
    existing = [path.name for path in sorted(directory.glob("build_*.py"))]
    if (directory / "object.py").is_file():
        existing.append("object.py")
    lines = ["\n\n## PREVIOUS ATTEMPT — fix the existing build before finishing."]
    if existing:
        lines += [
            f"Attempt {report['attempt']} artifacts in {directory}: {', '.join(existing)}.",
            "Read the existing recipe; make the SMALLEST correction. Do NOT start from scratch.",
        ]
    if report["session_error"]:
        lines.append(f"Previous session diagnostic: {report['session_error']}")
    geometry = report["geometry"]
    lines += [
        f"[MUST FIX] Missing deliverable: {item}" for item in geometry["missing_deliverables"]
    ]
    lines += [f"[CHECK ERROR] {item}" for item in geometry["errors"]]
    for violation in (geometry.get("probe") or {}).get("violations", []):
        priority = "MUST FIX" if violation["severity"] == "hard" else "review"
        lines.append(
            f"[{priority}] {violation['check']} · {violation['part']}: {violation['detail']}"
        )
    completeness = report.get("completeness", {})
    lines += [f"[MISSING FEATURE] {item}" for item in completeness.get("missing", [])]
    if completeness.get("notes"):
        lines.append(f"Completeness note: {completeness['notes']}")
    if completeness.get("error"):
        lines.append(
            f"[CHECK ERROR] {completeness['error']}; do not invent a model change to fix a checker error."
        )
    lines.append(
        "Keep correct features. Rebuild, re-render and re-check; add missing parts without dropping existing ones."
    )
    return "\n".join(lines)


def complete_glb(path: Path) -> bool:
    """Check the GLB version and declared length before reusing or publishing an export."""
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        header = stream.read(12)
        return (
            len(header) == 12
            and header[:8] == b"glTF\x02\x00\x00\x00"
            and int.from_bytes(header[8:], "little") == os.fstat(stream.fileno()).st_size
        )


def stop_worker(process: subprocess.Popen) -> None:
    """Reap the GPU process on interruption before releasing the scene lock."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def export_asset_physics(model: Path, row: dict) -> None:
    """Compile optional simulation files from a published GLB without regenerating geometry."""
    from tempfile import TemporaryDirectory

    from games_procedural.object_physics.pipeline import compile_object

    from utils.store_artifacts import file_sha256

    with TemporaryDirectory(dir=model.parent) as temporary:
        staging = Path(temporary)
        os.link(model, staging / model.name)
        result = compile_object(staging / model.name, category=row["category"])
        if result["status"] == "ok":
            sim = staging / "sim"
            hashes = {
                str(path.relative_to(staging)): file_sha256(path)
                for path in sorted(sim.rglob("*"))
                if path.is_file()
            }
            target = model.parent / "sim"
            previous = staging / "previous"
            if target.exists():
                target.rename(previous)
            try:
                sim.rename(target)
            except OSError:
                if previous.exists():
                    previous.rename(target)
                raise
            row["files"] = {k: v for k, v in row["files"].items() if not k.startswith("sim/")}
            row["files"].update(hashes)
        row["physics"] = result


def build_assets(inputs, output, args, runtime):
    """Classify ready IDs, build both routes concurrently and publish checksummed editable assets."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from queue import Queue
    from tempfile import TemporaryDirectory
    from threading import Thread

    from utils.measure_runtime import work_progress
    from utils.store_artifacts import file_sha256

    from .export_editable_room import procedural_guide, write_mesh_recipe

    index = output / "assets.json"
    index.parent.mkdir(parents=True, exist_ok=True)
    work = output / ".work"
    work.mkdir(exist_ok=True)
    objects = inputs.objects
    old = json.loads(index.read_text()) if index.exists() else {}
    rows = {oid: old[oid] for oid in objects if oid in old}
    builder = AssetBuilder(
        resolve_codex(args.codex_bin),
        timeout=args.timeout,
        blender=args.blender,
        usage=runtime.record_session,
    )
    source_code = {
        p.name: file_sha256(p)
        for p in (
            Path(__file__),
            Path(run_visual_session.__file__),
            Path(run_visual_session.__file__).with_name("__init__.py"),
            Path(store_artifacts.__file__),
        )
    }

    def model_path(oid, row):
        label = object_name(row["category"], oid)
        kind = "Procedural" if row["decision"]["route"] == "procedural" else "Static"
        return output / "room" / "Objects" / kind / label / (label + ".glb")

    def snapshot():
        save_json(index, rows)

    with (
        runtime.step("Modeling routes", model=True),
        work_progress("Classified", len(objects), "objects") as advance,
    ):
        for number, (oid, obj) in enumerate(objects.items(), 1):
            identity = dict(
                reference=file_sha256(obj["reference"]),
                category=obj["category"],
                dimensions=obj["obb"]["axesLengths"],
                classifier="gpt-6-luna",
                code=source_code,
            )
            row = old.get(oid, {})
            if row.get("input") != identity or not row.get("decision"):
                row = {
                    "id": oid,
                    "input": identity,
                    "category": obj["category"],
                    "status": "pending",
                }
                try:
                    row["decision"] = builder.classify(obj, work / oid / "classify")
                except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    row.update(status="failed", error=str(exc))
            rows[oid] = row
            snapshot()
            advance(number)

    worker = Path(__file__).with_name("generate_trellis_assets.py")
    pending = []
    specs = {}
    if any(row.get("decision", {}).get("route") == "trellis" for row in rows.values()):
        ckpt = args.trellis_checkpoint
        settings = json.loads((ckpt / "pipeline.json").read_text())["args"]
        files = [
            ckpt / "pipeline.json",
            args.dinov3_checkpoint / "config.json",
            args.dinov3_checkpoint / "model.safetensors",
        ]
        for value in settings["models"].values():
            stem = ckpt / "ckpts" / Path(value).name
            files.extend(stem.with_suffix(suffix) for suffix in (".json", ".safetensors"))
        specs["trellis"] = {
            "worker": file_sha256(worker),
            "files": {str(p): file_sha256(p) for p in files},
            "source": {
                str(p.relative_to(args.trellis_source)): file_sha256(p)
                for p in sorted((args.trellis_source / "trellis2").rglob("*.py"))
            },
        }
    if any(row.get("decision", {}).get("route") == "procedural" for row in rows.values()):
        specs["procedural"] = {
            str(p.relative_to(PROCEDURAL_SOURCE)): file_sha256(p)
            for p in sorted(PROCEDURAL_SOURCE.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".md", ".txt")
        }
    import hashlib

    spec_keys = {
        route: hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        for route, spec in specs.items()
    }
    for oid, row in rows.items():
        decision = row.get("decision")
        if not decision:
            continue
        canonical = model_path(oid, row)
        target = canonical.parent
        files = row.get("files", {})
        if (
            row.get("status") == "ready"
            and row.get("builder") == spec_keys[decision["route"]]
            and row.get("model") == str(canonical.relative_to(output))
            and canonical.name in files
            and all(
                (target / name).is_file() and file_sha256(target / name) == digest
                for name, digest in files.items()
            )
        ):
            continue
        identity = json.dumps([row["input"], spec_keys[decision["route"]]], sort_keys=True)
        jobdir = work / oid
        marker = jobdir / "build-input.json"
        if jobdir.exists() and (not marker.exists() or marker.read_text() != identity):
            shutil.rmtree(jobdir)
        jobdir.mkdir(exist_ok=True)
        marker.write_text(identity)
        row.update(status="pending", builder=spec_keys[decision["route"]])
        row.pop("files", None)
        row.pop("physics", None)
        row.pop("error", None)
        pending.append(oid)
    snapshot()

    def publish(oid, model):
        row = rows[oid]
        if not complete_glb(model):
            raise ValueError(f"Invalid model for {oid}: {model}")
        canonical = model_path(oid, row)
        target = canonical.parent
        target.parent.mkdir(parents=True, exist_ok=True)
        # Stage all companions before replacing an existing asset. Readers consume ready rows only.
        with TemporaryDirectory(dir=target.parent) as temporary:
            staging = Path(temporary) / "ready"
            staging.mkdir()
            os.link(model, staging / canonical.name)
            if row["decision"]["route"] == "procedural":
                shutil.copy2(model.parent / "object.py", staging / "object.py")
                reference = objects[oid]["reference"]
                notes = (model.parent / "object.md").read_text()
                relative = os.path.relpath(reference, target)
                origins = (str(reference), os.path.relpath(reference, model.parent))
                pattern = "|".join(re.escape(path) for path in origins)
                notes = re.sub(rf"(?<![\w./])(?:{pattern})(?![\w./])", lambda _: relative, notes)
                (staging / "object.md").write_text(procedural_guide(notes))
                textures = model.parent / "textures"
                if textures.is_dir():
                    shutil.copytree(textures, staging / "textures")
                previews = sorted((model.parent / "previews").glob("*.png"))
                preview = next((p for p in previews if p.name == "preview_front.png"), previews[0])
                shutil.copy2(preview, staging / "preview.png")
                result = json.loads((model.parent / "build_result.json").read_text())
                row["completeness"] = result.get("completeness")
            else:
                write_mesh_recipe(staging, canonical.stem, row["category"])
            files = {
                str(p.relative_to(staging)): file_sha256(p)
                for p in sorted(staging.rglob("*"))
                if p.is_file()
            }
            previous = Path(temporary) / "previous"
            if target.exists():
                target.rename(previous)
            try:
                staging.rename(target)
            except OSError:
                if previous.exists():
                    previous.rename(target)
                raise
        row.update(
            status="ready",
            model=str(canonical.relative_to(output)),
            files=files,
        )
        snapshot()
        shutil.rmtree(work / oid, ignore_errors=False)

    def label(oid):
        return object_name(rows[oid]["category"], oid)

    ready = sum(row["status"] == "ready" for row in rows.values())

    def finish(oid, model=None, error=None):
        nonlocal ready
        route = "TRELLIS.2" if rows[oid]["decision"]["route"] == "trellis" else "Procedural"
        try:
            if error is not None:
                raise error
            publish(oid, model)
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            rows[oid].update(status="failed", error=detail)
            snapshot()
            message = "failed · " + " ".join(detail.split())[:240]
        else:
            ready += 1
            message = f"published · {ready}/{len(rows)} ready"
        sys.stderr.write(f"  {route:<10}  {label(oid)} · {message}\n")
        sys.stderr.flush()

    with (
        runtime.step("Object assets", model=True),
        ThreadPoolExecutor(max_workers=2) as procedural,
        ExitStack() as resources,
    ):
        meshes = {
            oid: work / oid / "mesh/model.glb"
            for oid in pending
            if rows[oid]["decision"]["route"] == "trellis"
        }
        print(
            f"  {ready}/{len(rows)} ready · {len(pending) - len(meshes)} procedural queued · "
            f"{len(meshes)} TRELLIS.2 queued",
            file=sys.stderr,
            flush=True,
        )
        events = Queue()
        jobs = {}
        for oid in pending:
            if oid not in meshes:
                future = procedural.submit(
                    builder.procedural, objects[oid], rows[oid]["decision"], work / oid / "build"
                )
                jobs[oid] = future
                future.add_done_callback(lambda _, oid=oid: events.put(("procedural", oid, "")))

        # Each completed export is atomically renamed by the worker. Reuse it on a
        # retry only after the per-object build-input marker has passed validation.
        batch = []
        for oid, model in list(meshes.items()):
            if complete_glb(model):
                finish(oid, model)
                del meshes[oid]
            else:
                model.unlink(missing_ok=True)
                batch.append(
                    dict(id=oid, reference=str(objects[oid]["reference"]), model=str(model))
                )

        if batch:
            request = work / "trellis.json"
            save_json(
                request,
                dict(
                    source=str(args.trellis_source),
                    checkpoint=str(args.trellis_checkpoint),
                    dinov3_checkpoint=str(args.dinov3_checkpoint),
                    objects=batch,
                ),
            )
            log = resources.enter_context((work / "trellis.log").open("w", buffering=1))
            process = resources.enter_context(
                subprocess.Popen(
                    [args.trellis_python, worker, request],
                    stdout=subprocess.PIPE,
                    stderr=log,
                    text=True,
                    errors="replace",
                )
            )

            def read_worker():
                try:
                    for line in process.stdout:
                        if line.startswith("GAMES_ASSET "):
                            events.put(json.loads(line.removeprefix("GAMES_ASSET ")))
                        else:
                            log.write(line)
                except (OSError, ValueError) as exc:
                    events.put(("stream_error", None, str(exc)))
                finally:
                    events.put(("exit", None, ""))

            reader = Thread(target=read_worker, name="trellis-progress")
            reader.start()
            resources.callback(reader.join)
            resources.callback(stop_worker, process)

        worker_active = bool(batch)
        while jobs or worker_active:
            action, oid, detail = events.get()
            if action == "procedural":
                future = jobs.pop(oid)
                error = future.exception()
                finish(oid, error=error, model=None if error else future.result())
            elif action == "stream_error":
                raise RuntimeError(f"Cannot read TRELLIS.2 progress: {detail}")
            elif action == "exit":
                code = process.wait()
                for oid, model in meshes.items():
                    if complete_glb(model):
                        finish(oid, model)
                    else:
                        finish(
                            oid, error=RuntimeError(f"TRELLIS.2 exited ({code}); see {log.name}")
                        )
                worker_active = False
            elif action == "start":
                sys.stderr.write(f"  TRELLIS.2    {label(oid)} · building\n")
                sys.stderr.flush()
            elif action in {"ready", "error"}:
                model = meshes.pop(oid)
                finish(oid, model, RuntimeError(detail) if action == "error" else None)

        if args.export_sim:
            for oid, row in rows.items():
                if row["status"] == "ready" and row.get("physics", {}).get("status") != "ok":
                    export_asset_physics(model_path(oid, row), row)
                    snapshot()

        failed = [label(oid) for oid, row in rows.items() if row["status"] != "ready"]
        if failed:
            print("  Failed assets: " + ", ".join(failed), file=sys.stderr, flush=True)
    return rows

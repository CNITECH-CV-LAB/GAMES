"""Parse a training sequence into object evidence, room structure and a visually reviewed graph."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from games_boxer.scripts.export_pi3_depth_maps import save_json

from agent import run_visual_session as visual_session
from utils import store_artifacts
from utils.load_model_config import load_model_config
from utils.measure_runtime import StageRuntime, work_progress
from utils.store_artifacts import file_sha256
from utils.store_artifacts import lock_directory as _lock_run

from .build_scene_graph import (
    RoomStructureExtractor,
    SceneGraphBuilder,
    SceneGraphReviewer,
    validate_decision,
)
from .collect_object_evidence import ObjectEvidenceReviewer, ObjectViewSelector
from .prepare_observations import SceneDepthProjector, sample_training_names
from .segment_instances import BoxerInstanceSegmenter

_PARSING_STEPS = (
    "Depth projection",
    "Instance segmentation & fusion",
    "Complementary views",
    "Room structure",
    "Object review & reference generation",
    "Geometric relations",
    "Relation review & final graph",
)


class SceneParser:
    """Resume independent object decisions against one immutable set of training observations."""

    def __init__(self, evidence_manifest: Path, output: Path):
        self.evidence_path = evidence_manifest.resolve()
        self.output = output.resolve()
        self.evidence = json.loads(self.evidence_path.read_text())
        if (
            self.evidence.get("operation") != "select_object_views"
            or self.evidence.get("status") != "complete"
        ):
            raise ValueError("Expected completed training-view selection")
        self.depth = (self.evidence_path.parent / self.evidence["depth_manifest"]).resolve()
        self.instances = (self.evidence_path.parent / self.evidence["instance_manifest"]).resolve()
        self.index = json.loads(self.instances.read_text())
        if "surface_labels" not in self.index:
            raise ValueError("Re-run games-segment-instances to export the surface vertex labels")
        for path, digest in self.evidence["source_sha256"].items():
            if file_sha256(self.evidence_path.parent / path) != digest:
                raise ValueError(f"Evidence input changed: {path}")
        if (
            self.index["scene_id"] != self.evidence["scene_id"]
            or self.index["observation_split"] != "train"
        ):
            raise ValueError("Inconsistent instance and evidence runs")
        self.obs = {str(r["id"]): r for r in self.evidence["objects"]}
        self.inventory = {str(r["id"]): r for r in self.index["objects"]}
        if self.obs.keys() != self.inventory.keys() or any(
            self.obs[k]["label"] != r["label"] for k, r in self.inventory.items()
        ):
            raise ValueError("Evidence does not cover the instance inventory")

    def run(
        self,
        *,
        model: str,
        cli: str,
        timeout: int,
        jobs: int,
        resume: bool,
        spatial_source: Path | None,
        spatial_python: Path | None,
        weights: Path | None,
        layout: Path | None = None,
        only: int | None = None,
        runtime: StageRuntime | None = None,
    ) -> Path:
        """Publish independent reviews as they complete, then validate and adopt a full graph atomically."""
        if jobs < 1 or timeout < 1 or only is not None and str(only) not in self.obs:
            raise ValueError("Invalid job count, timeout or instance ID")
        if layout is None and not all((spatial_source, spatial_python, weights)):
            raise ValueError("SpatialLM source, Python and weights are required for inference")
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / "manifest.json"
        with _lock_run(self.output):
            if path.exists() != resume:
                raise ValueError(
                    "Use --resume for an existing run and a new directory for a new run"
                )
            roots = [
                self.evidence_path,
                self.depth,
                self.instances,
                self.instances.parent / self.index["surface_labels"],
            ]
            roots.extend(
                self.evidence_path.parent / r["grid"] for r in self.obs.values() if r.get("grid")
            )
            code_dir = Path(__file__).parent
            roots.extend(
                code_dir / name
                for name in (
                    "parse_scene.py",
                    "collect_object_evidence.py",
                    "build_scene_graph.py",
                )
            )
            session_source = Path(visual_session.__file__)
            common_sources = [
                session_source,
                session_source.with_name("__init__.py"),
                Path(store_artifacts.__file__),
            ]
            roots.extend(common_sources)
            roots.extend([self.instances.parent / self.index["surface_mesh"]])
            for obs in self.obs.values():
                roots.extend(Path(v["rgb"]) for v in obs["views"])
            roots = list(dict.fromkeys(roots))
            if layout:
                roots.append(layout.resolve())
            else:
                roots.extend(
                    [
                        spatial_source.resolve() / "inference.py",
                        spatial_source.resolve() / "code_template.txt",
                    ]
                )
                roots.extend(
                    p
                    for p in weights.resolve().iterdir()
                    if p.is_file() and p.suffix in {".txt", ".json", ".safetensors"}
                )
            sources = {
                (
                    f"code/{p.parent.name}/{p.name}"
                    if p.parent == code_dir or p in common_sources
                    else self._source_name(p)
                ): file_sha256(p)
                for p in roots
            }
            settings = {
                "model": model,
                "reasoning_effort": "high" if "astra" in model.lower() else None,
                "provided_layout": str(layout.resolve()) if layout else None,
            }
            if resume:
                state = json.loads(path.read_text())
                if state["sources"] != sources or state["settings"] != settings:
                    raise ValueError("Run inputs or settings changed; start a new run")
                for name, digest in state["products"].items():
                    # Sidecars are atomic checkpoints and can be one write ahead after interruption.
                    if state["status"] != "complete" and name in {
                        "evidence/index.json",
                        "relations/reviews.json",
                    }:
                        continue
                    if file_sha256(self.output / name) != digest:
                        raise ValueError(f"Published output changed: {name}")
                state["objects"] = json.loads((self.output / "evidence/index.json").read_text())[
                    "objects"
                ]
                state["decisions"] = json.loads(
                    (self.output / "relations/reviews.json").read_text()
                )
                for row in state["objects"].values():
                    if row.get("reference"):
                        key = "evidence/" + row["reference"]
                        state["products"].setdefault(key, file_sha256(self.output / key))
                if state["status"] == "complete":
                    return path
            else:
                state = {
                    "scene_id": self.index["scene_id"],
                    "operation": "parse_scene",
                    "settings": settings,
                    "sources": sources,
                    "depth_manifest": self._source_name(self.depth),
                    "instance_manifest": self._source_name(self.instances),
                    "evidence_manifest": self._source_name(self.evidence_path),
                    "objects": {oid: {"status": "pending"} for oid in self.obs},
                    "decisions": {},
                    "products": {},
                }

            standalone = runtime is None
            if standalone:
                runtime = StageRuntime(
                    state.get("runtime"),
                    stage_label=f"{self.index['scene_id']} · scene_parsing",
                    steps=_PARSING_STEPS,
                )
            evidence_dir = self.output / "evidence"
            relations_dir = self.output / "relations"
            for directory in (evidence_dir, relations_dir):
                directory.mkdir(exist_ok=True)

            def checkpoint():
                if standalone:
                    state["runtime"] = runtime.snapshot()
                # Keep model judgments with their subjects. The stage manifest indexes their hashes.
                for destination, record in (
                    (
                        evidence_dir / "index.json",
                        {
                            "views": self._source_name(self.evidence_path, evidence_dir),
                            "instances": self._source_name(self.instances, evidence_dir),
                            "objects": state["objects"],
                        },
                    ),
                    (relations_dir / "reviews.json", state["decisions"]),
                ):
                    if not destination.exists() or json.loads(destination.read_text()) != record:
                        save_json(destination, record)
                    state["products"][str(destination.relative_to(self.output))] = file_sha256(
                        destination
                    )
                save_json(
                    path, {k: v for k, v in state.items() if k not in {"objects", "decisions"}}
                )

            def publish(name, value):
                save_json(self.output / name, value)
                state["products"][name] = file_sha256(self.output / name)
                checkpoint()

            state.update(status="running")
            state.pop("error", None)
            checkpoint()
            try:
                if only is None and "room.json" not in state["products"]:
                    with runtime.step("Room structure"):
                        extractor = RoomStructureExtractor()
                        if layout:
                            room = extractor.parse(layout)
                        else:
                            room = extractor.predict(
                                self.instances.parent / self.index["surface_mesh"],
                                spatial_source,
                                spatial_python,
                                weights,
                                relations_dir,
                            )
                            state["products"]["relations/layout.txt"] = file_sha256(
                                relations_dir / "layout.txt"
                            )
                        publish("room.json", room)
                reviewer = ObjectEvidenceReviewer(cli, model, timeout, usage=runtime.record_session)

                def observe(oid):
                    return reviewer.review(
                        self.obs[oid], self.inventory[oid], self.evidence_path.parent, evidence_dir
                    )

                targets = [
                    oid
                    for oid, r in state["objects"].items()
                    if r["status"] in {"pending", "failed"} and (only is None or oid == str(only))
                ]

                def store(oid, row):
                    state["objects"][oid] = row
                    if row.get("reference"):
                        name = str(Path("evidence") / row["reference"])
                        state["products"][name] = file_sha256(self.output / name)

                if targets:
                    with runtime.step("Object review & reference generation", model=True) as row:
                        self._batch(
                            targets,
                            jobs,
                            observe,
                            store,
                            checkpoint,
                            lambda oid, error: state["objects"].update(
                                {oid: {"status": "failed", "error": error}}
                            ),
                        )
                        row["reviewed"] = sum(
                            outcome["status"] in {"ready", "deferred"}
                            for outcome in state["objects"].values()
                        )
                        row["references"] = sum(
                            bool(outcome.get("reference")) for outcome in state["objects"].values()
                        )
                if only is not None and "graph.json" not in state["products"]:
                    state["status"] = "partial"
                    checkpoint()
                    return path
                room = json.loads((self.output / "room.json").read_text())
                with runtime.step("Geometric relations"):
                    builder = SceneGraphBuilder(
                        room,
                        state["objects"],
                        self.instances,
                        self.evidence,
                        self.depth,
                        self.output,
                    )
                    geometry = builder.build()
                    publish(
                        "relations/geometry.json", builder.relative_paths(geometry, relations_dir)
                    )
                verifier = SceneGraphReviewer(cli, model, timeout, usage=runtime.record_session)
                if state.pop("repeat_relation_review", False):
                    state["decisions"].clear()
                targets = [oid for oid in builder.points if oid not in state["decisions"]]
                with runtime.step("Relation review & final graph", model=True) as row:
                    self._batch(
                        targets,
                        jobs,
                        lambda oid: verifier.review(
                            geometry, oid, builder.references[oid]["views"]
                        ),
                        lambda oid, d: state["decisions"].update({oid: d}),
                        checkpoint,
                    )
                    context = {
                        "nodes": {n["id"]: n for n in geometry["nodes"]},
                        "evidence": {k: v["views"] for k, v in builder.references.items()},
                    }
                    confirmations = [
                        validate_decision(context, oid, state["decisions"][oid])
                        for oid in builder.points
                    ]
                    try:
                        graph = builder.build([r for r in confirmations if r])
                    except ValueError:
                        # Individually valid decisions may conflict once combined (e.g. a cycle).
                        state["repeat_relation_review"] = True
                        raise
                    publish("graph.json", builder.relative_paths(graph, self.output))
                    row["reviewed"] = len(state["decisions"])
                state["status"] = "complete"
            except (Exception, KeyboardInterrupt) as exc:
                state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                checkpoint()
        return path

    def _source_name(self, path: Path, base: Path | None = None) -> str:
        path = path.resolve()
        if path.is_relative_to(self.output):
            return os.path.relpath(path, base or self.output)
        return str(path)

    @staticmethod
    def _batch(targets, jobs, operation, store, checkpoint, on_error=None):
        """Workers compute individual decisions; only the coordinating thread changes the index."""
        with (
            work_progress("Reviewing candidates", len(targets), "objects") as update,
            ThreadPoolExecutor(max_workers=jobs) as pool,
        ):
            tasks = {pool.submit(operation, oid): oid for oid in targets}
            failed = []
            completed = 0
            for task in as_completed(tasks):
                oid = tasks[task]
                if task.cancelled():
                    continue
                try:
                    row = task.result()
                except Exception as exc:
                    failed.append(f"{oid}: {exc}")
                    if on_error:
                        on_error(oid, str(exc))
                    checkpoint()
                    for pending in tasks:
                        pending.cancel()
                    continue
                store(oid, row)
                checkpoint()
                completed += 1
                update(completed)
            if failed:
                raise RuntimeError("Object review failed: " + failed[0])


def parse_scene(args: argparse.Namespace) -> Path:
    """Run the parsing stages in one scene workspace and publish the project index."""
    load_model_config(args)
    root = args.output_root.resolve()
    scene = args.scene.resolve()
    split = json.loads((scene / "dslr/train_test_lists.json").read_text())
    selected_names = sample_training_names(split["train"], args.viewnum)
    workspace = root / scene.name
    out = workspace / "scene_parsing"
    if workspace == scene or scene in workspace.parents or workspace in scene.parents:
        raise ValueError("The output workspace must be separate from the scene inputs")
    workspace.mkdir(parents=True, exist_ok=True)
    entry = workspace / "manifest.json"
    stage_manifest = out / "manifest.json"
    with _lock_run(workspace):
        project = (
            json.loads(entry.read_text())
            if entry.exists()
            else {"scene_id": scene.name, "stages": {}}
        )
        if project["scene_id"] != scene.name:
            raise ValueError("Project and scene IDs differ")
        if stage_manifest.exists() and not args.resume:
            raise FileExistsError("Use --resume to verify and continue this scene")
        previous = project["stages"].get("scene_parsing", {}) if args.resume else {}
        stage = {**previous, "manifest": "scene_parsing/manifest.json", "status": "running"}
        stage.pop("error", None)

        def publish_runtime(summary):
            stage["runtime"] = summary
            save_json(entry, project)

        label = f"{scene.name} · scene_parsing"
        print(
            f"GAMES · {label} · {len(selected_names)} training views", file=sys.stderr, flush=True
        )
        runtime = StageRuntime(
            previous.get("runtime"), publish_runtime, stage_label=label, steps=_PARSING_STEPS
        )
        project["stages"]["scene_parsing"] = stage
        save_json(entry, project)
        try:
            evidence = args.evidence_manifest
            if evidence is None and args.resume and stage_manifest.exists():
                state = json.loads(stage_manifest.read_text())
                evidence = out / state["evidence_manifest"]
            if evidence is None:
                depth = args.depth_manifest or out / "observations/manifest.json"
                if args.depth_manifest is None and (
                    not depth.exists() or json.loads(depth.read_text())["status"] != "complete"
                ):
                    with runtime.step("Depth projection"):
                        depth = SceneDepthProjector(scene).export(
                            root, viewnum=args.viewnum, resume=args.resume and depth.exists()
                        )
                instances = args.instance_manifest or out / "evidence/instances/manifest.json"
                if args.instance_manifest is None and (
                    not instances.exists()
                    or json.loads(instances.read_text())["status"] != "complete"
                ):
                    if not all(
                        (
                            args.boxer_python,
                            args.boxer_checkpoints,
                            args.sam3_root,
                            args.sam3_checkpoint,
                        )
                    ):
                        raise ValueError(
                            "Set Boxer and SAM 3 paths in games.json or pass their CLI options"
                        )
                    with runtime.step("Instance segmentation & fusion"):
                        segmenter = BoxerInstanceSegmenter(
                            boxer_python=args.boxer_python,
                            boxer_checkpoints=args.boxer_checkpoints,
                            sam3_root=args.sam3_root,
                            sam3_python=args.sam3_python,
                            sam3_checkpoint=args.sam3_checkpoint,
                        )
                        instances = segmenter.export(
                            scene, root, viewnum=args.viewnum, resume=args.resume
                        )
                selector = ObjectViewSelector(depth, instances)
                evidence = out / "evidence/views.json"
                if evidence.exists() and json.loads(evidence.read_text())["status"] == "complete":
                    saved = json.loads(evidence.read_text())
                    expected = {
                        str((evidence.parent / k).resolve()): v
                        for k, v in saved["source_sha256"].items()
                    }
                    if expected != selector.source_hashes:
                        raise ValueError("Selected views refer to different depth or instances")
                else:
                    with runtime.step("Complementary views"):
                        evidence = selector.export(root, resume=args.resume)
            for name in (
                "Depth projection",
                "Instance segmentation & fusion",
                "Complementary views",
            ):
                runtime.reuse(name)
            runner = SceneParser(evidence, out)
            if Path(runner.index["source_scene"]).resolve() != scene:
                raise ValueError("The supplied manifests belong to another scene")
            for supplied, recorded in (
                (args.depth_manifest, runner.depth),
                (args.instance_manifest, runner.instances),
            ):
                if supplied is not None and supplied.resolve() != recorded:
                    raise ValueError(f"Evidence uses a different upstream manifest: {recorded}")
            for name, digest in runner.index.get("products", {}).items():
                if file_sha256(runner.instances.parent / name) != digest:
                    raise ValueError(f"Instance output changed: {name}")
            depth_index = json.loads(runner.depth.read_text())
            if [f["original_name"] for f in depth_index["frames"]] != selected_names or [
                Path(f["rgb"]).name for f in runner.index["frames"]
            ] != selected_names:
                raise ValueError("Supplied observations do not match --viewnum and the train split")
            for frame in depth_index["frames"]:
                if file_sha256(runner.depth.parent / frame["depth"]) != frame["sha256"]:
                    raise ValueError(f"Depth image changed: {frame['depth']}")
            for source, digest in runner.index["source_sha256"].items():
                if file_sha256(Path(source)) != digest:
                    raise ValueError(f"Scene input changed: {source}")
            result = runner.run(
                cli=visual_session.resolve_codex(args.codex_bin),
                model=args.model,
                timeout=args.timeout,
                jobs=args.jobs,
                resume=args.resume and stage_manifest.exists(),
                layout=args.layout,
                spatial_source=args.spatial_source,
                spatial_python=args.spatial_python,
                weights=args.weights,
                only=args.object_id,
                runtime=runtime,
            )
            stage["status"] = json.loads(result.read_text())["status"]
            if runtime.executed:
                publish_runtime(runtime.snapshot())
        except (Exception, KeyboardInterrupt) as error:
            stage.update(status="failed", error=str(error))
            for other, record in project["stages"].items():
                if other != "scene_parsing":
                    record["status"] = "outdated"
            raise
        finally:
            save_json(entry, project)
    print(f"[{label}] {stage['status']}", file=sys.stderr, flush=True)
    return entry


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare the same parsing options for both shell entry points."""
    parser.add_argument("scene", type=Path)
    parser.add_argument(
        "--config", type=Path, help="Model paths (default: games.json in the working directory)"
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    for name in (
        "depth-manifest",
        "instance-manifest",
        "evidence-manifest",
        "spatial-source",
        "spatial-python",
        "weights",
        "layout",
        "boxer-python",
        "boxer-checkpoints",
        "sam3-root",
        "sam3-python",
        "sam3-checkpoint",
    ):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument(
        "--viewnum", type=int, default=180, help="Training-view limit (default: 180)"
    )
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--codex-bin")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--object-id", type=int)
    parser.add_argument("--resume", action="store_true")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    print(parse_scene(parser.parse_args()))
    return 0

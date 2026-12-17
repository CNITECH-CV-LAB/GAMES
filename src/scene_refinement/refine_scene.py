"""Dispatch the five refinement steps and publish their checkpoints and viewer index."""

import json
from argparse import Namespace
from pathlib import Path

from viewer.write_candidate_summary import write_refinement_index

from .room.save_refinement_checkpoint import RefinementCheckpoints, refinement_work_session


def refine_scene(args: Namespace, blender: str) -> int:
    """Run the selected step. Return 2 for an unfinished candidate and 0 after publication."""
    config = args.config or Path.cwd() / "games.json"
    settings = (
        {}
        if args.refine == "contacts"
        else json.loads(config.read_text())[
            {
                "objects": "object_refinement",
                "completion": "object_completion",
                "background": "background_refinement",
                "appearance": "appearance_refinement",
            }[args.refine]
        ]
    )
    if (
        args.refine in {"objects", "contacts", "completion", "appearance"}
        and blender == "/snap/bin/blender"
    ):
        executable = Path("/snap/blender/current/blender")
        if executable.is_file():
            blender = str(executable)
    workspace = args.output_root.resolve() / args.scene.resolve().name
    checkpoints = RefinementCheckpoints(workspace)
    if args.from_checkpoint:
        checkpoints.fork(
            Path(args.from_checkpoint),
            args.refine,
            preview=args.appearance_preview or args.contacts_preview or args.completion_preview,
        )
    with refinement_work_session(workspace):
        manifest = checkpoints.stage / "manifest.json"
        if manifest.is_file():
            checkpoints.save(json.loads(manifest.read_text())["completed"][-1])
        try:
            if args.refine == "background":
                from .refine_background import BackgroundRefinement

                print(
                    BackgroundRefinement(workspace, {**settings, "blender": blender}).run(
                        args.resume
                    )
                )
            elif args.refine == "objects":
                from .refine_objects import (
                    HierarchicalObjectRefinement,
                )

                result = HierarchicalObjectRefinement(
                    workspace, {**settings, "blender": blender}
                ).run(args.resume, args.object_ids or ())
                print(result)
                if result.name == "progress.json" and not args.object_ids:
                    return 2
            elif args.refine == "completion":
                from .complete_scene_objects import ObjectCompleter

                result = ObjectCompleter(workspace, {**settings, "blender": blender}).run(
                    resume=args.resume, preview=args.completion_preview
                )
                if (
                    result.name == "progress.json"
                    and json.loads(result.read_text())["status"] != "verified_preview"
                ):
                    return 2
            elif args.refine == "contacts":
                from .correct_scene_contacts import (
                    SceneContactCorrector,
                )

                SceneContactCorrector(workspace, blender).run(
                    preview=args.contacts_preview, resume=args.resume
                )
            elif args.refine == "appearance":
                from .refine_scene_appearance import (
                    AppearanceRefiner,
                )

                result = AppearanceRefiner(workspace, blender, settings).run(
                    preview=args.appearance_preview, resume=args.resume
                )
                if result.name == "progress.json":
                    return 2
            else:
                raise ValueError(f"Unknown refinement step: {args.refine}")
            checkpoint = checkpoints.save(args.refine)
        finally:
            if (workspace / "scene_refinement/manifest.json").is_file():
                index = write_refinement_index(workspace)
                if args.refine not in {"completion", "contacts", "appearance"}:
                    print(index)
        if args.refine == "appearance" and checkpoint is not None:
            checkpoints.release_appearance_work(checkpoint)
        if args.refine in {"completion", "contacts", "appearance"} and checkpoint is not None:
            adopted = (
                json.loads((checkpoint / "checkpoint.json").read_text())["adoption"] == "adopted"
            )
            room = (checkpoints.stage if adopted else checkpoint) / "room.blend"
            label = "Published room" if adopted else "Preview room"
            print(f"[Scene refinement · {args.refine.capitalize()}] {label} · {room}", flush=True)
    return 0

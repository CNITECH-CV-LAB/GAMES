"""Run GAMES scene parsing, hybrid initialization, or hierarchical scene refinement."""

import argparse

from scene_parsing.parse_scene import add_arguments, parse_scene
from scene_refinement.room.save_refinement_checkpoint import STEPS as REFINEMENT_STEPS


def main() -> int:
    """Dispatch the requested stages, preserving the original parsing-only default."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Reconstruct a scene from calibrated observations")
    add_arguments(run)
    run.add_argument(
        "--stage",
        choices=("scene_parsing", "scene_initialization", "scene_refinement", "all", "full"),
        default="scene_parsing",
        help="full runs parsing, initialization and refinement. all runs parsing and initialization.",
    )
    run.add_argument(
        "--from-assets",
        action="store_true",
        help="Start scene initialization at orientation alignment using verified published assets",
    )
    run.add_argument(
        "--refine",
        choices=(*REFINEMENT_STEPS, "all"),
        help="Select one refinement step (default: background) or all five in order",
    )
    run.add_argument(
        "--object-ids", nargs="+", help="Refine these stable IDs and required ancestors"
    )
    run.add_argument(
        "--completion-preview",
        action="store_true",
        help="Inspect an isolated completion batch from the published object refinement",
    )
    run.add_argument(
        "--contacts-preview",
        action="store_true",
        help="Inspect contact corrections on the completed room",
    )
    run.add_argument(
        "--appearance-preview",
        action="store_true",
        help="Refine a verified contact candidate in isolation",
    )
    run.add_argument(
        "--from-checkpoint",
        type=str,
        help="Start the next refinement step in an unused output root from a saved step directory",
    )
    run.add_argument("--blender", default="blender")
    run.add_argument("--render-device", choices=("CPU", "CUDA", "OPTIX"), default="CPU")
    run.add_argument(
        "--export-sim",
        action="store_true",
        help="Export per-object simulation assets during initialization",
    )
    run.add_argument(
        "--repair-initial-contacts",
        action="store_true",
        help="Move assets to repair contacts during initial assembly (default: inspect only)",
    )
    for name in (
        "trellis_source",
        "trellis_python",
        "trellis_checkpoint",
        "orientation_source",
        "orientation_python",
        "orientation_checkpoint",
        "dinov3_python",
        "dinov3_checkpoint",
    ):
        run.set_defaults(**{name: None})
    args = parser.parse_args()
    if (args.refine or args.object_ids) and args.stage != "scene_refinement":
        run.error("--refine and --object-ids require --stage scene_refinement")
    sequence = args.stage == "full" or args.refine == "all"
    if sequence and (args.resume or args.from_checkpoint):
        run.error(
            "For restart or checkpoint input, select the individual stage and refinement step"
        )
    if args.stage == "full" and args.object_id is not None:
        run.error("--stage full requires the complete object inventory")
    args.refine = args.refine or "background"
    if args.from_checkpoint and (args.stage != "scene_refinement" or args.resume):
        run.error(
            "--from-checkpoint starts a new refinement branch; use --resume only on an existing branch"
        )
    if args.appearance_preview and args.refine != "appearance":
        run.error("--appearance-preview requires --refine appearance")
    if args.contacts_preview and args.refine != "contacts":
        run.error("--contacts-preview requires --refine contacts")
    if args.completion_preview and args.refine != "completion":
        run.error("--completion-preview requires --refine completion")
    if args.object_ids and args.refine != "objects":
        run.error("--object-ids requires --refine objects")
    if args.from_assets and (args.stage != "scene_initialization" or args.export_sim):
        run.error("--from-assets requires --stage scene_initialization and existing assets")
    if args.stage in ("scene_parsing", "all", "full"):
        print(parse_scene(args))
    if args.stage in ("scene_initialization", "all", "full"):
        from scene_initialization.initialize_scene import initialize_scene

        print(initialize_scene(args))
    if args.stage in ("scene_refinement", "full"):
        import shutil

        from scene_refinement.refine_scene import refine_scene

        blender = shutil.which(args.blender)
        if not blender:
            run.error(f"Blender not found: {args.blender}")
        for step in REFINEMENT_STEPS if sequence else (args.refine,):
            args.refine = step
            status = refine_scene(args, blender)
            if status:
                return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

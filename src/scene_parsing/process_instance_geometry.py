"""Prepare and fuse Boxer geometry for scene parsing.

The scene-parsing command launches this file in a child process so Open3D, Torch
and the fork's legacy absolute imports remain local to the model runtime.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def prepare_working_cloud(raw: Path, registration: Path, destination: Path) -> None:
    """Apply the recorded similarity once, then write the original 1 cm voxel sampling.

    The PLY is in producer coordinates. The registration maps it to metric ScanNet++
    world coordinates. Open3D's voxel ordering defines the index of every working label.
    """
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(raw))
    record = json.loads(registration.read_text())
    if not len(cloud.points) or len(cloud.points) != record["original_points"]:
        raise ValueError(f"Point count disagrees with registration: {raw}")
    cloud.transform(record["source_to_original_world"])
    reduced = cloud.voxel_down_sample(0.01)
    if not len(reduced.points) or not o3d.io.write_point_cloud(str(destination), reduced):
        raise OSError(f"Could not write working cloud: {destination}")


def main() -> None:
    """Dispatch an isolated geometry operation; incomplete products belong to its failed run."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    prepare = sub.add_parser("prepare")
    for name in ("raw", "registration", "destination"):
        prepare.add_argument(name, type=Path)
    for name in ("consolidate", "clean"):
        command = sub.add_parser(name)
        for arg in ("vendor", "source", "destination"):
            command.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare_working_cloud(args.raw, args.registration, args.destination)
        return

    # The fork imports its own 'scripts' and 'utils' by their original absolute names.
    sys.path.insert(0, str(args.vendor))
    if args.operation == "consolidate":
        from scripts.consolidate_pi3_instances import BOXER_PREFERRED, consolidate_working_run

        consolidate_working_run(args.source, args.destination, BOXER_PREFERRED, "boxer")
    else:
        from scripts.clean_semantic_overlaps import cleanup_working_run
        from utils.semantic_overlap import OverlapConfig

        cleanup_working_run(args.source, args.destination, OverlapConfig(iou=0.5))


if __name__ == "__main__":
    main()

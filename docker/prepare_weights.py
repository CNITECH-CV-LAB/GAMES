"""Materialize only the pinned inference files, reusing verified local weights."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path


def matches(path, spec):
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        return False
    # The Hub exposes SHA-256 for LFS and Git blob IDs for regular files.
    with path.open("rb") as stream:
        if len(spec["digest"]) == 64:
            digest = hashlib.file_digest(stream, "sha256")
        else:
            digest = hashlib.sha1(f"blob {spec['bytes']}\0".encode())
            digest.update(stream.read())
    return digest.hexdigest() == spec["digest"]


def prepare(root, groups):
    from huggingface_hub import hf_hub_download

    state = root / ".games"
    state.mkdir(parents=True, exist_ok=True)
    with (state / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for group in groups:
            for spec in group["files"]:
                dest = root / group["directory"] / spec.get("target", spec["path"])
                if matches(dest, spec):
                    continue
                print(f"Downloading {group['repo']}/{spec['path']}", flush=True)
                downloaded = hf_hub_download(
                    repo_id=group["repo"],
                    revision=group["revision"],
                    filename=spec["path"],
                    local_dir=state / "downloads" / group["repo"],
                )
                local = Path(downloaded)
                if not matches(local, spec):
                    local.unlink()
                    raise ValueError(f"Checksum mismatch for {spec['path']}. Rerun to retry.")
                dest.parent.mkdir(parents=True, exist_ok=True)
                local.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    prepare(args.directory, json.loads(Path(__file__).with_name("weights.json").read_text()))

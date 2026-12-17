"""Resolve the model locations shared by the scene and instance commands."""

import argparse
import json
import os
import sys
from pathlib import Path

_PATH_OPTIONS = {
    "trellis2": {
        "source": "trellis_source",
        "python": "trellis_python",
        "checkpoint": "trellis_checkpoint",
    },
    "orient_anything_v2": {
        "source": "orientation_source",
        "python": "orientation_python",
        "checkpoint": "orientation_checkpoint",
    },
    "dinov3": {"python": "dinov3_python", "checkpoint": "dinov3_checkpoint"},
    "boxer": {"python": "boxer_python", "checkpoints": "boxer_checkpoints"},
    "sam3": {"python": "sam3_python", "source": "sam3_root", "checkpoint": "sam3_checkpoint"},
    "spatiallm": {"python": "spatial_python", "source": "spatial_source", "weights": "weights"},
}

SPATIALLM_COMPAT = Path("share/games/spatiallm")
_DOCKER_WORKER_PATHS = {
    ".envs/spatiallm/bin/python",
    ".envs/trellis2/bin/python",
    ".envs/orientation/bin/python",
}


def spatiallm_environment(python: Path) -> dict[str, str] | None:
    """Select SpatialLM's pinned Transformers and tokenizer in the native venv."""
    compat = python.absolute().parent.parent / SPATIALLM_COMPAT
    if not compat.is_dir():
        return None
    paths = [str(compat)]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    return dict(os.environ, PYTHONPATH=os.pathsep.join(paths))


def load_model_config(args: argparse.Namespace) -> None:
    """Apply config-relative model paths to omitted CLI options; keep Python venv symlinks intact."""
    supplied = getattr(args, "config", None)
    path = supplied or Path.cwd() / "games.json"
    native = (Path(sys.prefix) / ".games-native-ready").is_file()
    if supplied is not None or path.exists():
        try:
            config = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read model configuration {path}: {exc}") from exc
        if isinstance(config, dict):
            for stage in (
                "background_refinement",
                "object_refinement",
                "object_completion",
                "appearance_refinement",
            ):
                config.pop(stage, None)
        if not isinstance(config, dict) or config.keys() - _PATH_OPTIONS.keys():
            raise ValueError(f"{path}: expected model sections {', '.join(_PATH_OPTIONS)}")
        for model, settings in config.items():
            options = _PATH_OPTIONS[model]
            if not isinstance(settings, dict) or settings.keys() - options.keys():
                raise ValueError(
                    f"{path}: invalid settings for {model}; expected {', '.join(options)}"
                )
            for key, value in settings.items():
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{path}: expected a path for {model}.{key}")
                dest = options[key]
                if hasattr(args, dest) and getattr(args, dest) is None:
                    resolved = path.absolute().parent / Path(value).expanduser()
                    if native and key == "python" and value in _DOCKER_WORKER_PATHS:
                        resolved = Path(sys.executable)
                    setattr(args, dest, resolved)
    if hasattr(args, "boxer_python") and args.boxer_python is None:
        args.boxer_python = Path(sys.executable)

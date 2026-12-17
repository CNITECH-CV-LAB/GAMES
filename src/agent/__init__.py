"""Authenticated model sessions shared across scene processing stages."""

import os
import re
from pathlib import Path


def find_rollout(thread_id: str | None) -> Path | None:
    """Locate the signed-in CLI's native event log for a completed thread."""
    if not thread_id:
        return None
    if not isinstance(thread_id, str) or not re.fullmatch(r"[A-Za-z0-9-]+", thread_id):
        raise ValueError("Unexpected Codex thread ID")
    root = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "sessions"
    return max(root.glob(f"*/*/*/rollout-*-{thread_id}.jsonl"), default=None)

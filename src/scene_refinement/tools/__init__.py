"""Bind stage-scoped MCP tools to a refinement session."""

import json
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class ToolParamsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def scene_tool_arguments(
    directory: Path, *, server: str = "cap", names: tuple[str, ...] = ("render", "select_views")
) -> list[str]:
    """Configure a stdio server for one room or object job with the stage's tool allowlist."""
    pythonpath = str(Path(__file__).resolve().parents[2])
    job_flag = {"cap": "--scene", "refine": "--object-job", "complete": "--completion-job"}[server]
    args = ["-m", "scene_refinement.tools.serve_scene_tools", job_flag, str(directory)]
    if server == "cap":
        args.extend(("--tools", ",".join(names)))
    extra = [
        "-c",
        f"mcp_servers.{server}.command={json.dumps(sys.executable)}",
        "-c",
        f"mcp_servers.{server}.args={json.dumps(args)}",
        "-c",
        f"mcp_servers.{server}.env.PYTHONPATH={json.dumps(pythonpath)}",
        "-c",
        f"mcp_servers.{server}.cwd={json.dumps(pythonpath)}",
        "-c",
        f"mcp_servers.{server}.tool_timeout_sec=1800",
        "-c",
        f"mcp_servers.{server}.required=true",
    ]
    for name in names:
        extra += ["-c", f'mcp_servers.{server}.tools.{name}.approval_mode="approve"']
    return extra

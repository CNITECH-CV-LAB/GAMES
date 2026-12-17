"""Serve room, object and completion tools over a job-scoped stdio transport."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from pydantic import ValidationError

from utils.store_artifacts import file_sha256

from ..refine_background import register_background_round
from ..room.render_observations import record_edit_preview, render_target, select_views
from . import ToolParamsModel


class RenderParams(ToolParamsModel):
    target: str  # "room" | "Wall<N>" | object name
    frames: list[int] | None = None  # omit → auto-select via select_views
    n: int = 4


class SelectViewsParams(ToolParamsModel):
    target: str  # "room" | "Wall<N>" | an object name (Table0, ...)
    n: int = 4


SCHEMAS = {
    "render": {
        "description": "Render the current room paired with the real photo for ONE target layer: 'room' (everything labelled), a wall ('Wall3' — only it outlined), or an object ('Table0' — bbox). Omit `frames` to auto-pick the best views. Returns {frames, images:{label: png}}. Render only a room that currently compiles.",
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "'room', a wall (Wall3), or an object (Table0).",
                },
                "frames": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Frame indices; omit to auto-select the best.",
                },
                "n": {
                    "type": "integer",
                    "description": "How many auto-selected frames (default 4).",
                },
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    },
    "select_views": {
        "description": "Pick the BEST capture frames for a target — never guess frame numbers. target='room' → the minimal set covering every wall; target='Wall3' → frames seeing that wall largest; target='Table0' → frames where that object is clearest (needs one prior render of the room). Returns {frames:[{frame,score}]}.",
        "input_schema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "'room', a wall (Wall3), or an object (Table0).",
                },
                "n": {"type": "integer", "description": "How many frames (default 4, max 10)."},
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    },
}


async def serve(
    room: Path, names: tuple[str, ...], job: Path | None = None, *, completion=False
) -> None:
    import mcp.types as types
    from mcp.server import Server
    from mcp.server.stdio import stdio_server

    schemas = SCHEMAS
    if job is not None:
        if completion:
            from ..complete_scene_objects import completion_tools, run_completion_tool

            tools, dispatch = completion_tools(), run_completion_tool
        else:
            from .measure_observations import OBJECT_TOOLS, run_object_tool

            tools, dispatch = OBJECT_TOOLS, run_object_tool
        schemas = {
            name: {"description": desc, "input_schema": model.model_json_schema()}
            for name, (model, desc) in tools.items()
        }
        names = tuple(schemas)
    if set(names) - schemas.keys() or not (room / "Room.py").is_file():
        raise ValueError("Invalid room or tools")
    lock = asyncio.Lock()

    async def list_tools(_context, _params):
        return types.ListToolsResult(
            tools=[types.Tool(name=name, **schemas[name]) for name in names]
        )

    async def call_tool(_context, params):
        async with lock:
            with redirect_stdout(sys.stderr):
                try:
                    name = params.name
                    if name not in names:
                        raise ValueError(f"tool not exposed: {name}")
                    if job is not None:
                        result = await asyncio.to_thread(
                            dispatch, job, name, params.arguments or {}
                        )
                        return types.CallToolResult(
                            content=[
                                types.TextContent(type="text", text=json.dumps({"result": result}))
                            ]
                        )
                    model, func = (
                        (RenderParams, render_target)
                        if name == "render"
                        else (SelectViewsParams, select_views)
                    )
                    args = model.model_validate(
                        {k: v for k, v in (params.arguments or {}).items() if v is not None}
                    ).model_dump()
                    recipe_hash = file_sha256(room / "Room.py") if name == "render" else None
                    rounds = register_background_round(room) if name == "render" else None
                    output = await asyncio.to_thread(func, room, **args)
                    if name == "render":
                        record_edit_preview(room, args["target"], output, recipe_hash)
                        if rounds is not None:
                            output["edit_rounds"] = rounds
                    payload = {"result": output}
                except ValidationError as exc:
                    payload = {"error": f"ValidationError: {exc}"}
                except Exception as exc:
                    if name == "render":
                        payload = {"error": f"render failed: {type(exc).__name__}: {exc}"}
                    else:
                        payload = {"error": str(exc)}
            return types.CallToolResult(
                is_error="error" in payload,
                content=[types.TextContent(type="text", text=json.dumps(payload))],
            )

    server = Server(
        "complete" if completion else "refine" if job else "cap",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scene", type=Path)
    group.add_argument("--object-job", type=Path)
    group.add_argument("--completion-job", type=Path)
    parser.add_argument("--tools", default="render,select_views")
    args = parser.parse_args()
    job = args.completion_job or args.object_job
    job = job.resolve() if job else None
    room = job / ("candidate" if args.completion_job else "room") if job else args.scene.resolve()
    asyncio.run(
        serve(room, tuple(args.tools.split(",")), job, completion=bool(args.completion_job))
    )

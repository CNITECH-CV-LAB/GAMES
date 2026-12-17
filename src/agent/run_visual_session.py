"""Run image-conditioned reviews, native image generation and scoped asset authoring."""

import base64
import binascii
import hashlib
import io
import json
import logging
import os
import re
import shutil
import signal
import subprocess
from contextlib import suppress
from pathlib import Path

from PIL import Image

from agent import find_rollout
from utils.store_artifacts import write_json


def resolve_codex(binary=None):
    cli = shutil.which(str(binary or "codex"))
    if not cli:
        raise RuntimeError("Codex CLI missing; set --codex-bin and run codex login")
    status = subprocess.run([cli, "login", "status"], capture_output=True, text=True, timeout=30)
    if status.returncode or "chatgpt" not in (status.stdout + status.stderr).lower():
        raise RuntimeError("Requires Codex CLI logged in using ChatGPT; run codex login")
    return cli


def _command(cli, directory, *, writable):
    """Bind a CLI invocation to its working directory and explicit sandbox."""
    command = [
        str(cli),
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--cd",
        str(directory),
        "--sandbox",
        "workspace-write" if writable else "read-only",
        "-c",
        'approval_policy="never"',
    ]
    if writable:
        command += ["-c", "sandbox_workspace_write.writable_roots=" + json.dumps([str(directory)])]
    return command


def _execute(command, prompt, timeout, usage, *, environment=None, log_directory=None):
    """Send the prompt on stdin and account for emitted turns, including partial failures."""
    env = os.environ.copy()
    if environment:
        env.update(environment)
    for name in ("OPENAI_API_KEY", "OPENAI_ACCESS_TOKEN"):
        env.pop(name, None)
    if log_directory is not None:
        log_directory.mkdir(parents=True, exist_ok=True)
        (log_directory / "prompt.txt").write_text(prompt)
        write_json(log_directory / "command.json", {"command": command, "api_used": False})
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(prompt, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
    if log_directory is not None:
        (log_directory / "events.jsonl").write_text(stdout)
        (log_directory / "stderr.log").write_text(stderr)
    events = read_codex_events(stdout.splitlines())
    if usage is not None:
        usage(
            events,
            completed=process.returncode == 0
            and not timed_out
            and any(e.get("type") == "turn.completed" for e in events),
        )
    if timed_out:
        raise RuntimeError(f"Codex exceeded {timeout}s; session terminated")
    return process.returncode, events, stderr


def run_workspace_session(
    cli, model, image, prompt, directory, timeout, log_directory, environment, usage=None
):
    """Edit one asset workspace and keep the invocation, raw events and diagnostics together."""
    command = _command(cli, directory, writable=True)
    command += [
        "--disable",
        "multi_agent",
        "--disable",
        "image_generation",
        "--model",
        model,
        "--image",
        str(image),
    ]
    if "astra" in model.lower():
        command += ["-c", 'model_reasoning_effort="high"']
    command += ["--", "-"]
    status, events, _ = _execute(
        command, prompt, timeout, usage, environment=environment, log_directory=log_directory
    )
    completed = any(event.get("type") == "turn.completed" for event in events)
    failed = any(event.get("type") == "turn.failed" for event in events)
    if status or not completed or failed:
        raise RuntimeError(f"Procedural build failed; inspect {log_directory}")


def run_codex(
    cli,
    model,
    image,
    prompt,
    directory,
    timeout,
    *,
    image_generation=False,
    schema=None,
    additional_images=(),
    usage=None,
):
    """Run a read-only session, enforcing timeout and checking native tool events."""
    directory.mkdir(parents=True, exist_ok=True)
    command = _command(cli, directory, writable=False)
    command += ["--disable", "multi_agent", "--model", model, "--image", str(image)]
    for extra_image in additional_images:
        command += ["--image", str(extra_image)]
    if "astra" in model.lower():
        command += ["-c", 'model_reasoning_effort="high"']
    if image_generation:
        command += ["--enable", "image_generation"]
    else:
        command += ["--disable", "image_generation"]
    if schema is not None:
        write_json(directory / "response_schema.json", schema, allow_nan=True)
        command += ["--output-schema", str(directory / "response_schema.json")]
    command += ["--", "-"]
    status, events, stderr = _execute(command, prompt, timeout, usage)
    thread = next((e.get("thread_id") for e in events if e.get("type") == "thread.started"), None)
    if thread and image_generation:
        rollout = find_rollout(thread)
        if rollout is not None:
            with rollout.open() as stream:
                events.extend(read_codex_events(stream))
    completed = any(e.get("type") == "turn.completed" for e in events)
    failures = [
        e
        for e in events
        if e.get("type") == "turn.failed" or (e.get("type") == "error" and not completed)
    ]
    if not completed and not failures and not status:
        raise RuntimeError("Codex exited before the turn completed")
    if status or failures:
        raise RuntimeError(f"Codex session failed: {(stderr[-800:] or str(failures[-1:]))}")
    return events


def read_codex_events(lines):
    events = []
    for number, line in enumerate(lines, 1):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            logging.warning("Non-JSON Codex event at line %d", number)
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def response(events):
    """Read the final structured CLI response, ignoring diagnostic and rollout events."""
    for event in reversed(events):
        item = event.get("item", {})
        if event.get("type") == "item.completed" and item.get("type") == "agent_message":
            return json.loads(item["text"])
    raise ValueError("Missing structured visual review")


IMAGE_TYPES = {"image_generation", "imageGeneration", "image_generation_call"}


def generated_blobs(events):
    """Resolve images only from authenticated native generation events in this session."""
    blobs = []
    proof = []
    generation_calls = set()
    call_times = {}
    successful_calls = []
    thread_ids = set()
    native_root = (
        Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "generated_images"
    )

    def add_saved(path, call_id=None):
        path = Path(path).resolve()
        if not path.is_relative_to(native_root.resolve()) or not path.is_file():
            return
        try:
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            blobs.append(raw)
            proof.append(
                {
                    "type": "native_saved_file",
                    "call_id": call_id,
                    "path": str(path),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        except (OSError, ValueError) as exc:
            logging.warning("Invalid native image: %s", exc)

    def decode(value):
        if not isinstance(value, str) or not value:
            return
        if value.startswith("data:image/"):
            try:
                value = value.split(",", 1)[1]
            except IndexError as exc:
                logging.warning("Invalid native data URI: %s", exc)
                return
        try:
            raw = base64.b64decode(value, validate=True)
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            blobs.append(raw)
        except (ValueError, binascii.Error, OSError) as exc:
            logging.warning("Invalid native image payload: %s", exc)

    def native(node):
        if isinstance(node, list):
            for value in node:
                native(value)
        elif isinstance(node, dict):
            typ = node.get("type")
            if typ == "thread.started" and re.fullmatch(
                r"[A-Za-z0-9-]+", str(node.get("thread_id", ""))
            ):
                thread_ids.add(node["thread_id"])
            if (
                typ in IMAGE_TYPES
                and node.get("status") in {"completed", "complete", "succeeded", "success"}
                and not node.get("failure")
            ):
                proof.append({"type": typ, "status": node.get("status"), "id": node.get("id")})
                for key in ["result", "b64_json", "image_url"]:
                    decode(node.get(key))
                for key in ["savedPath", "saved_path"]:
                    path = node.get(key)
                    if isinstance(path, str) and Path(path).is_file():
                        try:
                            raw = Path(path).read_bytes()
                            with Image.open(io.BytesIO(raw)) as im:
                                im.verify()
                            blobs.append(raw)
                        except OSError as exc:
                            logging.warning("Cannot read native image: %s", exc)
            if typ in {"custom_tool_call", "function_call"} and (
                re.fullmatch(
                    r"(?:[A-Za-z0-9_]+\.)?(?:image_gen(?:__imagegen|\.imagegen|\.text2im)?|imagegen|image_generation)",
                    str(node.get("name", "")),
                )
                or re.search(
                    r"(?<![A-Za-z0-9_])(?:tools\.)?(?:image_gen(?:__imagegen|\.imagegen|\.text2im)?|imagegen|image_generation)\s*\(",
                    str(node.get("input", "")) + " " + str(node.get("arguments", "")),
                )
            ):
                generation_calls.add(node.get("call_id"))
                call_times[node.get("call_id")] = node.get(
                    "internal_chat_message_metadata_passthrough", {}
                ).get("create_time")
                proof.append(
                    {
                        "type": typ,
                        "call_id": node.get("call_id"),
                        "name": node.get("name"),
                    }
                )
            if (
                typ in {"custom_tool_call_output", "function_call_output"}
                and node.get("call_id") in generation_calls
            ):
                output = node.get("output")
                if isinstance(output, list):
                    for item in output:
                        if isinstance(item, dict) and item.get("type") in {
                            "input_image",
                            "image",
                        }:
                            decode(item.get("image_url") or item.get("data"))
                        if isinstance(item, dict) and item.get("type") == "input_text":
                            value = item.get("text", "")
                            for match in re.finditer(
                                r'"output_hint"\s*:\s*("(?:\\.|[^"\\])*")', value
                            ):
                                try:
                                    hint = json.loads(match.group(1))
                                except json.JSONDecodeError as exc:
                                    logging.warning("Invalid output hint: %s", exc)
                                    continue
                                saved = re.search(r" as (.+?) by default", hint)
                                if not saved:
                                    continue
                                path = Path(saved.group(1)).resolve()
                                add_saved(path, node.get("call_id"))
                if isinstance(output, str):
                    if output.lstrip().startswith(("{", "[")):
                        try:
                            native(json.loads(output))
                        except json.JSONDecodeError as exc:
                            logging.warning("Invalid JSON tool output: %s", exc)
                    elif output.startswith("Script completed"):
                        started = call_times.get(node.get("call_id"))
                        finished = node.get("internal_chat_message_metadata_passthrough", {}).get(
                            "create_time"
                        )
                        if isinstance(started, (int, float)) and isinstance(finished, (int, float)):
                            successful_calls.append((node["call_id"], started, finished))
            if (
                typ in {"agent_message", "message"}
                and isinstance(node.get("text"), str)
                and node["text"].lstrip().startswith("{")
            ):
                try:
                    payload = json.loads(node["text"])
                    for path in payload.get("generated_paths", []):
                        add_saved(path)
                except (json.JSONDecodeError, AttributeError, TypeError) as exc:
                    logging.warning("Unusable native path response: %s", exc)
            for key, value in node.items():
                if key not in {"result", "image_url", "input", "arguments"}:
                    native(value)

    for event in events:
        native(event)
    if not blobs and len(thread_ids) == 1:
        directory = native_root / next(iter(thread_ids))
        for path in sorted(directory.glob("*.png")):
            for call_id, started, finished in successful_calls:
                if started <= path.stat().st_mtime <= finished + 5:
                    add_saved(path, call_id)
                    break
    unique = {hashlib.sha256(b).hexdigest(): b for b in blobs}
    return list(unique.values()), proof

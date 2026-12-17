"""Run bounded Codex sessions for editable rooms and read-only visual reviews."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from agent import find_rollout
from utils.store_artifacts import write_stage_record

SRC_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class TextBlock:
    """Model prose / reasoning."""

    text: str


@dataclass
class ToolUseBlock:
    """A tool the model decided to call. `id` pairs it with its ToolResultBlock."""

    id: str
    name: str
    input: dict


@dataclass
class ToolResultBlock:
    """Pair a tool response with its call ID."""

    tool_use_id: str
    content: Any
    is_error: bool = False


@dataclass
class AgentMessage:
    """One streamed message: a list of blocks, plus the harness's own object for the raw trace."""

    content: list = field(default_factory=list)
    raw: Any = None


@dataclass
class SessionResult:
    """Terminal message. `stopped` is non-empty when the HARNESS ended the run deliberately
    (step budget) rather than the model finishing — a graceful landing, not a failure."""

    result: str = ""
    is_error: bool = False
    stopped: str = ""
    raw: Any = None


@dataclass
class SessionSpec:
    """Bind a writable OPEN session to one candidate room and the configured hard budgets."""

    prompt: str
    cwd: Path
    model: str
    reasoning_effort: str
    timeout_seconds: float
    step_budget: int
    log: Callable[[str], None] = print
    writable_root: Path | None = None
    tool_arguments: tuple[str, ...] = ()


@dataclass
class ReviewSessionSpec:
    """Images, response schema and execution limits for one read-only appearance review."""

    prompt: str
    cwd: Path
    model: str
    reasoning_effort: str
    input_images: tuple[Path, ...]
    output_schema: Path
    step_budget: int
    timeout_seconds: float
    log: Callable[[str], None] = print
    on_rate_limit: Callable[[float], None] | None = None


_EDIT_TOOL = "Edit"
_SHELL_TOOL = "Bash"

# One `codex exec --json` event is one line, and an event carries whole command output — a
# `cat Room.py` or a stitch listing runs to hundreds of KB. asyncio's StreamReader defaults to a
# 64 KiB line cap and raises `ValueError: Separator is found, but chunk is longer than limit` on
# the first line over it, which killed the session a couple of tool calls in and reported success.
# The cap has to clear the largest event a session can emit, not the typical one.
_EVENT_LINE_LIMIT = 64 * 1024 * 1024

_ARGV_PROMPT_LIMIT_BYTES = 16 * 1024


def _budgeted_prompt(spec: SessionSpec | ReviewSessionSpec, seconds: float) -> str:
    limits = []
    if seconds > 0 and isinstance(spec, ReviewSessionSpec) and spec.on_rate_limit:
        limits.append(f"{seconds:g} active seconds, excluding provider rate-limit waits")
    elif seconds > 0:
        deadline = datetime.now(timezone.utc) + timedelta(seconds=seconds)
        limits.append(f"{seconds:g} wall-clock seconds; deadline {deadline.isoformat()}")
    if spec.step_budget > 0:
        limits.append(f"{spec.step_budget} tool calls")
    if not limits:
        return spec.prompt
    return (
        "SESSION LIMITS (hard stop): " + "; ".join(limits) + ".\n"
        "Prioritize required task correctness/build checks over optional detail. Reserve the final "
        "20% of your time for verification and your final response. Do not start optional work "
        "that prevents finishing. Never skip required checks or claim unfinished work passed "
        "to fit the budget; report remaining issues honestly.\n\n" + spec.prompt
    )


def _session_processes(root):
    """Include shell/MCP helpers that created separate process groups (Linux runner)."""
    table = {}
    if not Path("/proc").is_dir():
        return table  # POSIX process-group cleanup still applies outside Linux
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                table[int(entry.name)] = (int(fields[1]), fields[19])
            except (OSError, IndexError):
                pass
    found = {root}
    while True:
        extra = {pid for pid, (parent, _) in table.items() if parent in found} - found
        if not extra:
            return {pid: table[pid][1] for pid in found if pid in table}
        found.update(extra)


def _signal_session(processes, sig):
    for pid, started in processes.items():
        try:
            current = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
            if current == started:
                os.kill(pid, sig)
        except (OSError, IndexError):
            pass


def _text_of(value) -> str:
    """Flatten a Codex field to text, unwrapping the MCP result envelope.

    An `mcp_tool_call` result arrives as the raw MCP payload —
    `{"content": [{"type": "text", "text": "<our json>"}], "isError": false}` — and stringifying
    that verbatim buried our tool's actual output inside a Python dict repr, which is what both
    the live trace line and the model's own view of the result would then show.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if "content" in value:
            return _text_of(value["content"])
        if "text" in value:
            return _text_of(value["text"])
        return json.dumps(value, default=str)
    if isinstance(value, list):
        return " ".join(
            _text_of(v.get("text", "")) if isinstance(v, dict) else str(v) for v in value
        )
    return "" if value is None else str(value)


def _mcp_failed(item: dict) -> bool:
    """A tool call fails either at the Codex layer (`status`) or inside MCP (`isError`)."""
    if (item.get("status") or "") == "failed":
        return True
    result = item.get("result")
    return bool(isinstance(result, dict) and result.get("isError"))


def _normalise(event: dict, counter: dict) -> list:
    """Translate recognized CLI events and pair tool calls with their results."""

    def next_id(prefix: str) -> str:
        counter["n"] = counter.get("n", 0) + 1
        return f"{prefix}_{counter['n']:04d}"

    # Family A: {"msg": {"type": ...}} — the older experimental stream.
    msg = event.get("msg")
    if isinstance(msg, dict):
        kind = msg.get("type") or ""
        if kind in ("agent_message", "agent_reasoning"):
            return [TextBlock(text=_text_of(msg.get("message") or msg.get("text")))]
        if kind == "exec_command_begin":
            command = msg.get("command")
            command = " ".join(command) if isinstance(command, list) else _text_of(command)
            call_id = msg.get("call_id") or next_id("cmd")
            counter[call_id] = _SHELL_TOOL
            return [ToolUseBlock(id=call_id, name=_SHELL_TOOL, input={"command": command})]
        if kind == "exec_command_end":
            call_id = msg.get("call_id") or next_id("cmd")
            return [
                ToolResultBlock(
                    tool_use_id=call_id,
                    content=_text_of(msg.get("stdout") or msg.get("aggregated_output")),
                    is_error=bool(msg.get("exit_code")),
                )
            ]
        if kind == "patch_apply_begin":
            blocks = []
            changes = msg.get("changes") or {}
            paths = changes.keys() if isinstance(changes, dict) else changes
            for path in paths:
                blocks.append(
                    ToolUseBlock(
                        id=next_id("edit"), name=_EDIT_TOOL, input={"file_path": str(path)}
                    )
                )
            return blocks
        if kind == "task_complete":
            return [TextBlock(text=_text_of(msg.get("last_agent_message")))]
        return []

    # Family B: {"type": "item.completed", "item": {...}} — the current stream.
    etype = event.get("type") or ""
    item = event.get("item")
    if etype.startswith("item.") and isinstance(item, dict):
        itype = item.get("type") or ""
        started = etype == "item.started"
        if itype in ("agent_message", "reasoning"):
            return [TextBlock(text=_text_of(item.get("text")))] if not started else []
        if itype == "command_execution":
            call_id = item.get("id") or next_id("cmd")
            command = item.get("command")
            command = " ".join(command) if isinstance(command, list) else _text_of(command)
            if started:
                return [ToolUseBlock(id=call_id, name=_SHELL_TOOL, input={"command": command})]
            return [
                ToolResultBlock(
                    tool_use_id=call_id,
                    content=_text_of(item.get("aggregated_output")),
                    is_error=bool(item.get("exit_code")),
                )
            ]
        if itype == "file_change":
            if started:
                return []
            blocks = []
            for change in item.get("changes") or []:
                path = change.get("path") if isinstance(change, dict) else change
                cid = next_id("edit")
                blocks.append(ToolUseBlock(id=cid, name=_EDIT_TOOL, input={"file_path": str(path)}))
                blocks.append(ToolResultBlock(tool_use_id=cid, content="applied"))
            return blocks
        if itype == "mcp_tool_call":
            call_id = item.get("id") or next_id("mcp")
            name = f"mcp__{item.get('server') or 'cap'}__{item.get('tool') or '?'}"
            if started:
                return [ToolUseBlock(id=call_id, name=name, input=item.get("arguments") or {})]
            return [
                ToolResultBlock(
                    tool_use_id=call_id,
                    content=_text_of(item.get("result") or item.get("output")),
                    is_error=_mcp_failed(item),
                )
            ]
        return []

    if etype in {"turn.failed", "error"}:
        error = event.get("error") or event.get("message") or {}
        if not isinstance(error, dict):
            return [TextBlock(text=f"[codex error] {_text_of(error)}")]
        return [TextBlock(text=f"[codex error] {_text_of(error.get('message') or error)}")]
    # thread.started / turn.started / turn.completed carry no per-step content; `run` reads
    # turn.completed's token usage directly.
    return []


def rate_limit_delay(diagnostic: str) -> float | None:
    if re.search(
        r"insufficient[_ ]quota|billing[_ ]hard[_ ]limit|invalid[_ ]api[_ ]key", diagnostic, re.I
    ):
        return None
    if not re.search(
        r"\b429\b|too many requests|rate[_ -]limit(?:ed|[_ -]exceeded| reached)", diagnostic, re.I
    ):
        return None
    date = re.search(r'retry-after[":\s]+([A-Z][a-z]{2}, [^\r\n"]+? GMT)', diagnostic, re.I)
    if date:
        try:
            return max(
                0.0, (parsedate_to_datetime(date[1]) - datetime.now(timezone.utc)).total_seconds()
            )
        except (ValueError, TypeError, OverflowError):
            pass  # An invalid header can still carry a numeric CLI retry interval.
    delay = re.search(
        r'(?:retry[-_ ]after[":=\s]+|(?:try again |retry |\d+/\d+ )in\s+)(\d+(?:\.\d+)?)\s*(ms|milliseconds?|minutes?|min|m|hours?|h|seconds?|s)?\b',
        diagnostic,
        re.I,
    )
    if not delay:
        return 0.0
    unit = (delay[2] or "s").lower()
    scale = (
        0.001
        if unit == "ms" or unit.startswith("milli")
        else 60
        if unit.startswith("m")
        else 3600
        if unit.startswith("h")
        else 1
    )
    return float(delay[1]) * scale


class CodexHarness:
    """Stream the model response and clean up the complete child process tree on termination."""

    async def run(
        self, spec: SessionSpec | ReviewSessionSpec
    ) -> AsyncIterator[AgentMessage | SessionResult]:
        if shutil.which("codex") is None:
            raise RuntimeError(
                "codex CLI not on PATH — install it (`npm install -g @openai/codex`) and sign in, "
                "and verify it is on the current PATH."
            )

        review = isinstance(spec, ReviewSessionSpec)
        on_rate_limit = spec.on_rate_limit if review else None
        cmd = [
            "codex",
            "exec",
            "--json",
            "--cd",
            str(spec.cwd),
            # A room directory is not a git checkout, and without this Codex refuses to start at
            # all: "Not inside a trusted directory  and --skip-git-repo-check was not specified."
            "--skip-git-repo-check",
            "--sandbox",
            "read-only" if review else "workspace-write",
            "-c",
            'approval_policy="never"',
        ]
        if not review:
            cmd.extend(["--add-dir", str(spec.writable_root or spec.cwd)])
        cmd += [
            "-c",
            f"model_reasoning_effort={json.dumps(spec.reasoning_effort)}",
            "-c",
            "features.multi_agent=false",
            *(["--disable", "image_generation"] if review else spec.tool_arguments),
        ]
        cmd += ["-m", spec.model]
        seconds = spec.timeout_seconds
        if review:
            cmd += ["--output-schema", str(spec.output_schema.resolve(strict=True))]
            for image in spec.input_images:
                if not image.is_file():
                    raise FileNotFoundError(f"Missing review image: {image}")
                cmd += ["--image", str(image)]
            if spec.input_images:
                cmd.append("--")
            seconds = seconds or float(os.environ.get("LR_CODEX_SESSION_SECONDS", "1800"))
        prompt = _budgeted_prompt(spec, seconds)
        prompt_bytes = prompt.encode("utf-8")
        prompt_on_stdin = len(prompt_bytes) > _ARGV_PROMPT_LIMIT_BYTES
        cmd.append("-" if prompt_on_stdin else prompt)

        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(SRC_ROOT), env.get("PYTHONPATH"))))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            stdin=asyncio.subprocess.PIPE if prompt_on_stdin else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_EVENT_LINE_LIMIT,
            start_new_session=True,
        )
        deadline = asyncio.get_running_loop().time() + seconds if seconds > 0 else None

        # Keep raw diagnostics in the session trace while observing transport cooldowns.
        native_cooldown_until = 0.0
        last_transport_error = ""

        def observe_line(data):
            nonlocal deadline, native_cooldown_until, last_transport_error
            diagnostic = data.decode(errors="replace")
            delay = rate_limit_delay(diagnostic)
            if delay is not None or "error" in diagnostic.lower():
                last_transport_error = diagnostic
            if delay is None:
                return
            delay = delay or 60.0
            now = asyncio.get_running_loop().time()
            until = now + delay
            if deadline is not None:
                deadline += max(0.0, until - max(now, native_cooldown_until))
            native_cooldown_until = max(native_cooldown_until, until)
            on_rate_limit(delay)

        async def relay_stderr():
            tail = bytearray()
            pending = b""
            while True:
                chunk = await proc.stderr.read(4096)
                if not chunk:
                    if pending and on_rate_limit:
                        observe_line(pending)
                    return bytes(tail)
                if on_rate_limit:
                    *lines, pending = (pending + chunk).split(b"\n")
                    pending = pending[-20000:]
                    for diagnostic in lines:
                        observe_line(diagnostic)
                tail.extend(chunk)
                if len(tail) > 20000:
                    del tail[:-20000]
                if review:
                    spec.log("  [Codex/MCP] " + chunk.decode(errors="replace").rstrip())

        stderr_task = asyncio.create_task(relay_stderr())

        async def send_prompt():
            assert proc.stdin is not None
            try:
                proc.stdin.write(prompt_bytes)
                await proc.stdin.drain()
                return ""
            except (BrokenPipeError, ConnectionResetError) as exc:
                message = f"Could not write the Codex prompt to stdin: {type(exc).__name__}: {exc}"
                spec.log(message)
                return message
            finally:
                proc.stdin.close()

        stdin_task = asyncio.create_task(send_prompt()) if prompt_on_stdin else None

        counter: dict = {}
        calls = 0
        stopped = ""
        summary = ""
        unparsed = 0
        matched = 0
        usage: dict = {}
        thread_id = ""
        terminal_error = False
        turn_failed = False
        turn_completed = False
        error_events = []
        try:
            assert proc.stdout is not None
            while True:
                try:
                    remaining = (
                        max(0, deadline - asyncio.get_running_loop().time()) if deadline else None
                    )
                    line = await asyncio.wait_for(
                        proc.stdout.readline(), min(remaining, 30) if remaining is not None else 30
                    )
                except asyncio.TimeoutError:
                    if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                        stopped = f"wall time budget {seconds:g}s reached"
                        break
                    continue
                if not line:
                    break
                raw = line.decode(errors="replace").strip()
                if not raw:
                    continue
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    # Not every line is an event (banners, progress). Keep it as prose so the
                    # trace still shows what the session said.
                    unparsed += 1
                    yield AgentMessage(content=[TextBlock(text=raw)], raw=raw)
                    continue
                # A completed turn can recover a transient transport error. A failed turn stays failed.
                if event.get("type") == "turn.started":
                    turn_completed = False
                if event.get("type") == "turn.completed":
                    usage = event.get("usage") or usage
                    turn_completed = True
                    terminal_error = False
                if event.get("type") in {"turn.failed", "error"}:
                    terminal_error = True
                    error_events.append(event)
                    if on_rate_limit and event.get("type") == "error":
                        observe_line(raw.encode())
                    if event.get("type") == "turn.failed":
                        turn_failed = True
                if event.get("type") == "thread.started":
                    thread_id = str(event.get("thread_id") or "")
                blocks = _normalise(event, counter)
                if blocks:
                    matched += 1
                for block in blocks:
                    if isinstance(block, TextBlock) and block.text.strip():
                        summary = block.text
                if blocks:
                    yield AgentMessage(content=blocks, raw=event)

                # Step budget, emulated: no hook exists, so the only lever is ending the session.
                calls += sum(1 for b in blocks if isinstance(b, ToolUseBlock))
                if spec.step_budget > 0 and calls >= spec.step_budget:
                    stopped = f"step budget {spec.step_budget} reached"
                    spec.log(
                        f"\n  ⛔ step budget {spec.step_budget} reached ({calls} tool-calls) — "
                        f"terminating the codex session (no wind-down: codex has no pre-tool hook)."
                    )
                    break

        except BaseException:
            # A cancelled consumer or malformed event must not leave a paid session running.
            processes = _session_processes(proc.pid)
            _signal_session(processes, signal.SIGKILL)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            stderr_task.cancel()
            if stdin_task is not None:
                stdin_task.cancel()
                await asyncio.gather(stdin_task, return_exceptions=True)
            raise
        if stopped:
            processes = _session_processes(proc.pid)
            _signal_session(processes, signal.SIGTERM)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(proc.wait(), 5 if stopped else None)
        except asyncio.TimeoutError:
            os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
        if stopped:
            _signal_session(processes, signal.SIGKILL)
        try:
            err = await asyncio.wait_for(stderr_task, 5)
        except asyncio.TimeoutError:
            err = b"stderr remained open after session termination"

        if matched == 0 and unparsed == 0:
            spec.log(
                "  ⚠ codex produced no recognisable events — the --json event shape may have "
                "changed; inspect the CLI event format"
            )

        stdin_error = ""
        if stdin_task is not None:
            try:
                stdin_error = await asyncio.wait_for(stdin_task, 5)
            except asyncio.TimeoutError:
                stdin_error = "Codex prompt writer did not exit"
                spec.log(stdin_error)
        failed = (
            bool(stdin_error)
            or turn_failed
            or terminal_error
            or not turn_completed
            or (proc.returncode not in (0, None) and not stopped)
        )
        if not review and failed and err.strip():
            spec.log(f"  [Codex · {spec.cwd}] {err.decode(errors='replace')[-2000:].strip()}")
        yield SessionResult(
            result=summary,
            is_error=failed,
            stopped=stopped,
            raw={
                "prompt_transport": "stdin" if prompt_on_stdin else "argv",
                "stdin_error": stdin_error,
                "returncode": proc.returncode,
                "usage": usage,
                "stderr": err.decode(errors="replace")[-2000:],
                "thread_id": thread_id,
                "turn_completed": turn_completed,
                "error_events": error_events,
                **(
                    {
                        "last_transport_error": last_transport_error,
                        "rollout": str(path) if (path := find_rollout(thread_id)) else None,
                    }
                    if review
                    else {}
                ),
            },
        )


class ReviewSessions:
    """Share service cooldowns across concurrent visual reviews and record their usage."""

    def __init__(self, label: str, check_budget: Callable[[], None] | None = None):
        self.label = label
        self.check_budget = check_budget
        self.retry_at = 0.0

    async def run(self, spec: ReviewSessionSpec, phase: str) -> SessionResult | None:
        """Persist one response receipt and retry transport limits against the shared cooldown."""
        directory = spec.cwd
        wait_path = directory / "rate_limit.json"
        previous = json.loads(wait_path.read_text()) if wait_path.exists() else {}
        attempts = previous.get("closed_attempts", 0)
        started = time.monotonic()

        def cooldown(seconds):
            now = time.time()
            if now >= self.retry_at:
                print(
                    f"[{self.label}] Model rate limit · waiting {seconds:.0f}s before retry",
                    flush=True,
                )
            retry_at = now + seconds
            self.retry_at = max(self.retry_at, retry_at)
            write_stage_record(
                wait_path,
                dict(
                    status="waiting",
                    retry_at=self.retry_at,
                    closed_attempts=attempts,
                ),
            )

        spec.on_rate_limit = cooldown
        if previous.get("status") == "waiting":
            self.retry_at = max(self.retry_at, previous["retry_at"])
        with (directory / "trace.jsonl").open("a" if previous else "w") as stream:

            def diagnostic(message):
                stream.write(json.dumps({"diagnostic": message}, ensure_ascii=False) + "\n")
                stream.flush()

            spec.log = diagnostic
            while True:
                waited = False
                while (remaining := self.retry_at - time.time()) > 0:
                    waited = True
                    await asyncio.sleep(remaining)
                if (attempts or waited) and self.check_budget:
                    self.check_budget()
                terminal = None
                try:
                    async for message in CodexHarness().run(spec):
                        stream.write(
                            json.dumps(asdict(message), default=str, ensure_ascii=False) + "\n"
                        )
                        stream.flush()
                        if isinstance(message, SessionResult):
                            terminal = message
                except Exception:
                    write_stage_record(
                        directory / "session.json",
                        dict(
                            phase=phase,
                            seconds=time.monotonic() - started,
                            usage={},
                            total_tokens=None,
                            complete=False,
                        ),
                    )
                    raise
                raw = (terminal.raw or {}) if terminal else {}
                usage = raw.get("usage") or {}
                tokens = usage.get("total_tokens")
                if tokens is None and "input_tokens" in usage and "output_tokens" in usage:
                    tokens = usage["input_tokens"] + usage["output_tokens"]
                complete = bool(terminal and not terminal.is_error and not terminal.stopped)
                delay = None
                if (
                    terminal
                    and terminal.is_error
                    and not terminal.stopped
                    and not raw.get("stdin_error")
                ):
                    errors = raw.get("error_events") or []
                    diagnostic = (
                        json.dumps(errors[-1])
                        if errors
                        else raw.get("last_transport_error") or raw.get("stderr", "")
                    )
                    delay = rate_limit_delay(diagnostic)
                record = dict(phase=phase, usage=usage, total_tokens=tokens, complete=complete)
                if delay is None:
                    if wait_path.exists():
                        write_stage_record(
                            wait_path,
                            dict(
                                status="resumed" if complete else "ended", closed_attempts=attempts
                            ),
                        )
                    write_stage_record(
                        directory / "session.json", dict(record, seconds=time.monotonic() - started)
                    )
                    return terminal
                attempts += 1
                attempt = directory / "rate_limit_waits" / f"{attempts:04}"
                attempt.mkdir(parents=True, exist_ok=True)
                write_stage_record(
                    attempt / "session.json",
                    dict(record, transport_rate_limited=True, thread_id=raw.get("thread_id")),
                )
                cooldown(max(1.0, delay or min(900, 60 * 2 ** min(attempts - 1, 4))))

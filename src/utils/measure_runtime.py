"""Measure elapsed stage time and aggregate the token usage reported by concurrent model calls."""

import sys
from contextlib import contextmanager
from copy import deepcopy
from threading import Lock
from time import monotonic


@contextmanager
def work_progress(label: str, total: int, unit: str):
    """Display completed work in-place on a terminal or at milestones in a log."""
    stream = sys.stderr
    interactive = stream.isatty()
    last = -1

    def update(done: int) -> None:
        nonlocal last
        if done <= last or done > total:
            return
        if not interactive and done not in (0, 1, total) and 4 * done // total == 4 * last // total:
            return
        prefix = "\r" if interactive and last >= 0 else ""
        print(
            f"{prefix}  {label} · {done}/{total} {unit}",
            file=stream,
            end="" if interactive else "\n",
            flush=True,
        )
        last = done

    if total:
        update(0)
    try:
        yield update
    finally:
        if interactive and last >= 0:
            print(file=stream, flush=True)


class StageRuntime:
    """Accumulate measured work across retries. Only aggregate counters are persisted."""

    def __init__(self, previous=None, publish=None, *, stage_label="", steps=()):
        previous = previous or {}
        self.steps = deepcopy(previous.get("steps", {}))
        self.previous_seconds = previous.get("seconds", 0.0)
        self.started = monotonic()
        self.executed = False
        self.active = None
        self.lock = Lock()
        self.publish = publish
        self.stage_label = stage_label
        self.step_order = steps
        for row in self.steps.values():
            if row["status"] == "running":
                row.update(status="partial", incomplete=True)

    def snapshot(self):
        """Return a detached summary, including elapsed work in the current invocation."""
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        now = monotonic()
        seconds = self.previous_seconds + (now - self.started if self.executed else 0)
        steps = deepcopy(self.steps)
        if self.active is not None:
            steps[self.name]["seconds"] = round(
                self.active.get("seconds", 0) + now - self.step_start, 3
            )
        return {"seconds": round(seconds, 3), "steps": steps}

    def _save(self):
        if self.publish:
            self.publish(self._snapshot())

    def reuse(self, name):
        """A supplied upstream product has no measurable work in this stage."""
        self.steps.setdefault(name, {"status": "reused"})

    @contextmanager
    def step(self, name, *, model=False):
        """Measure the entire batch once, including worker overlap, and print its summary."""
        start = monotonic()
        row = self.steps.setdefault(name, {})
        self.executed = True
        self.active = row
        self.name, self.step_start = name, start
        row["status"] = "running"
        if model:
            row.setdefault("input_tokens", 0)
            row.setdefault("output_tokens", 0)
        self._save()
        heading = name
        if self.step_order:
            ordinal = self.step_order.index(name) + 1
            heading = f"[{self.stage_label} {ordinal}/{len(self.step_order)}] {name}"
        print(heading, file=sys.stderr, flush=True)
        try:
            yield row
        except BaseException:
            row["status"] = "partial"
            raise
        else:
            row["status"] = "complete"
        finally:
            row["seconds"] = round(row.get("seconds", 0.0) + monotonic() - start, 3)
            self.active = None
            self._save()
            fields = [f"{row['seconds']:.1f}s"]
            if "reviewed" in row:
                fields.append(f"{row['reviewed']} reviewed")
            if "references" in row:
                fields.append(f"{row['references']} references")
            if model:
                total = row["input_tokens"] + row["output_tokens"]
                fields.append(
                    "Tokens not recorded"
                    if row.get("incomplete") and not total
                    else f"{total:,} reported tokens ({row['input_tokens']:,} input, {row['output_tokens']:,} output)"
                )
            if model and row.get("incomplete"):
                fields.append("Partial usage")
            state = "Incomplete" if row["status"] == "partial" else "Finished"
            stream = sys.stderr if self.stage_label == "scene_initialization" else sys.stdout
            print(f"  {state} · " + " · ".join(fields), file=stream, flush=True)

    def record_session(self, events, *, completed):
        """Count CLI turn receipts once before rollout events are appended for image verification."""
        turns = [event.get("usage") for event in events if event.get("type") == "turn.completed"]
        with self.lock:
            row = self.active
            if not completed or not turns:
                row["incomplete"] = True
            for usage in turns:
                keys = ("input_tokens", "output_tokens")
                if not isinstance(usage, dict) or any(
                    type(usage.get(key)) is not int or usage[key] < 0 for key in keys
                ):
                    row["incomplete"] = True
                    continue
                for key in keys:
                    row[key] += usage[key]
            self._save()

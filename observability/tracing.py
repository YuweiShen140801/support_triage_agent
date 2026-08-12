"""
Structured tracing: newline-delimited JSON spans with a trace id, parent/child
nesting, timings, and arbitrary attributes.

Emitting NDJSON rather than pretty text is deliberate — traces are meant to
be grepped, loaded into a dataframe, or shipped to a log aggregator, not read
by eye. `trace_summary()` is the human-readable view.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Span:
    span_id: str
    trace_id: str
    name: str
    parent_id: str | None
    start_ts: float
    end_ts: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        return ((self.end_ts or time.time()) - self.start_ts) * 1000.0

    def to_json(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "error": self.error,
            "attributes": self.attributes,
        }


class Tracer:
    def __init__(self, log_path: str | None = None) -> None:
        self.log_path = log_path
        self.trace_id = uuid.uuid4().hex[:16]
        self.spans: list[Span] = []
        self._stack: list[str] = []
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def new_trace(self) -> str:
        self.trace_id = uuid.uuid4().hex[:16]
        self.spans = []
        self._stack = []
        return self.trace_id

    @contextmanager
    def span(self, name: str, **attributes):
        s = Span(
            span_id=uuid.uuid4().hex[:12],
            trace_id=self.trace_id,
            name=name,
            parent_id=self._stack[-1] if self._stack else None,
            start_ts=time.time(),
            attributes=dict(attributes),
        )
        self.spans.append(s)
        self._stack.append(s.span_id)
        try:
            yield s
        except Exception as e:
            s.status = "error"
            s.error = repr(e)
            raise
        finally:
            s.end_ts = time.time()
            self._stack.pop()
            self._emit(s)

    def _emit(self, s: Span) -> None:
        if not self.log_path:
            return
        with open(self.log_path, "a") as f:
            f.write(json.dumps(s.to_json()) + "\n")

    def trace_summary(self) -> str:
        depth: dict[str | None, int] = {None: 0}
        lines = [f"trace {self.trace_id}"]
        for s in self.spans:
            d = depth.get(s.parent_id, 0)
            depth[s.span_id] = d + 1
            mark = "x" if s.status == "error" else "-"
            attrs = " ".join(f"{k}={v}" for k, v in s.attributes.items() if k != "prompt")
            lines.append(f"{'  ' * d}{mark} {s.name} [{s.duration_ms:.0f}ms] {attrs}".rstrip())
        return "\n".join(lines)

    def total_ms(self) -> float:
        roots = [s for s in self.spans if s.parent_id is None]
        return sum(s.duration_ms for s in roots)

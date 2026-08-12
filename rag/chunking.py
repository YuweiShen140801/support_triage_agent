"""
Markdown-aware chunking.

Splits on paragraph boundaries but PREPENDS the nearest preceding heading to
every chunk. Without this, a retrieved chunk like "must be escalated to Trust
and Safety" loses the context of which section it came from, and the model
cannot tell whether it applies to logins, billing, or shipping. Carrying the
heading costs a few tokens and measurably improves answer attribution.
"""
from __future__ import annotations

import re

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def chunk_markdown(text: str, max_chars: int = 700) -> list[str]:
    lines = text.split("\n")
    current_heading = ""
    blocks: list[tuple[str, str]] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            body = "\n".join(buf).strip()
            if body:
                blocks.append((current_heading, body))
            buf.clear()

    for line in lines:
        m = HEADING_RE.match(line.strip())
        if m:
            flush()
            current_heading = m.group(2).strip()
        elif not line.strip():
            flush()
        else:
            buf.append(line)
    flush()

    chunks: list[str] = []
    for heading, body in blocks:
        prefix = f"[{heading}] " if heading else ""
        if len(body) <= max_chars:
            chunks.append(prefix + body)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", body)
            cur = ""
            for s in sentences:
                if len(cur) + len(s) + 1 <= max_chars:
                    cur = f"{cur} {s}".strip()
                else:
                    if cur:
                        chunks.append(prefix + cur)
                    cur = s
            if cur:
                chunks.append(prefix + cur)
    return chunks

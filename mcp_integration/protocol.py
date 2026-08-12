"""
Minimal MCP wire protocol helpers (JSON-RPC 2.0 over newline-delimited JSON
on stdio).

This implements the subset of the Model Context Protocol this project needs:
`initialize`, `tools/list`, and `tools/call`. It is written from the protocol
shape rather than wrapping an SDK so the mechanics are visible — the same
reason the agent loop is hand-rolled. A production system would use the
official `mcp` SDK; the client here speaks the same wire format, so swapping
it is a contained change.
"""
from __future__ import annotations

import json
from typing import Any, BinaryIO

PROTOCOL_VERSION = "2024-11-05"


def make_request(req_id: int, method: str, params: dict | None = None) -> dict:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def make_response(req_id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def make_error(req_id: Any, code: int, message: str, data: Any = None) -> dict:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def write_message(stream: BinaryIO, msg: dict) -> None:
    stream.write((json.dumps(msg) + "\n").encode("utf-8"))
    stream.flush()


def read_message(stream: BinaryIO) -> dict | None:
    line = stream.readline()
    if not line:
        return None
    line = line.decode("utf-8").strip()
    if not line:
        return None
    return json.loads(line)


# JSON-RPC standard error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

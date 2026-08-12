"""
MCP server exposing a ticketing system (the "business system" the agent
integrates with).

Runs as a subprocess speaking JSON-RPC 2.0 over stdin/stdout. This stands in
for a real Zendesk/Jira/ServiceNow MCP server: the agent talks to it purely
over the protocol and has no knowledge of its internals, so pointing the
client at a real vendor server is a configuration change, not a code change.

State is backed by data/processed/tickets_clean.jsonl (the pipeline output)
plus an in-process mutation log, so writes are visible within a session
without requiring a database.

Run standalone for debugging:
    echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | python -m mcp_integration.servers.ticket_server
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from mcp_integration.protocol import (  # noqa: E402
    INTERNAL_ERROR,
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    PROTOCOL_VERSION,
    make_error,
    make_response,
    read_message,
    write_message,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TICKETS_PATH = os.path.join(ROOT, "data", "processed", "tickets_clean.jsonl")

SERVER_INFO = {"name": "ticket-system", "version": "1.0.0"}

TOOLS = [
    {
        "name": "lookup_ticket",
        "description": (
            "Fetches a single support ticket by its exact ticket ID (format "
            "TCK-XXXXXX). Use when the user references a specific ticket "
            "number and you need its category, priority, status, or body."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"ticket_id": {"type": "string"}},
            "required": ["ticket_id"],
        },
    },
    {
        "name": "search_tickets",
        "description": (
            "Searches historical tickets by free-text keyword and optional "
            "category filter, returning the most recent matches. Use to find "
            "how similar past issues were handled, or to check whether an "
            "issue is widespread."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "category": {
                    "type": "string",
                    "enum": ["billing", "login_auth", "shipping", "bug_report", "feature_request"],
                },
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "update_ticket",
        "description": (
            "Updates a ticket's priority and/or adds an internal note. This "
            "WRITES to the ticket system — only call it when the user has "
            "explicitly asked for a ticket to be updated or escalated."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string"},
                "priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
                "note": {"type": "string"},
            },
            "required": ["ticket_id"],
        },
    },
    {
        "name": "category_stats",
        "description": (
            "Returns ticket counts and resolution rates grouped by category, "
            "optionally filtered to a priority. Use for questions about "
            "volume, trends, or which areas generate the most tickets."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]}},
        },
    },
]


class TicketStore:
    def __init__(self) -> None:
        self.tickets: dict[str, dict] = {}
        if os.path.exists(TICKETS_PATH):
            with open(TICKETS_PATH, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        t = json.loads(line)
                        self.tickets[t["ticket_id"]] = t
        self.audit_log: list[dict] = []

    def lookup(self, ticket_id: str) -> dict | None:
        return self.tickets.get(ticket_id.strip().upper())

    def search(self, query: str, category: str | None = None, limit: int = 5) -> list[dict]:
        terms = [w for w in query.lower().split() if len(w) > 2]
        scored = []
        for t in self.tickets.values():
            if category and t["category"] != category:
                continue
            body = t["body"].lower()
            score = sum(body.count(w) for w in terms)
            if score:
                scored.append((score, t))
        scored.sort(key=lambda x: (-x[0], x[1]["created_at"]), reverse=False)
        scored.sort(key=lambda x: -x[0])
        return [t for _, t in scored[:limit]]

    def update(self, ticket_id: str, priority: str | None, note: str | None) -> dict:
        tid = ticket_id.strip().upper()
        t = self.tickets.get(tid)
        if not t:
            raise KeyError(f"ticket {tid} not found")
        before = {"priority": t["priority"]}
        if priority:
            t["priority"] = priority
        entry = {
            "ticket_id": tid,
            "at": datetime.now(timezone.utc).isoformat(),
            "before": before,
            "after": {"priority": t["priority"]},
            "note": note,
        }
        self.audit_log.append(entry)
        return entry

    def stats(self, priority: str | None = None) -> dict:
        out: dict[str, dict] = {}
        for t in self.tickets.values():
            if priority and t["priority"] != priority:
                continue
            c = out.setdefault(t["category"], {"count": 0, "resolved": 0})
            c["count"] += 1
            if t.get("resolved"):
                c["resolved"] += 1
        for c in out.values():
            c["resolution_rate"] = round(c["resolved"] / c["count"], 3) if c["count"] else 0.0
        return {"total_tickets": sum(c["count"] for c in out.values()), "by_category": out}


def _text_result(payload) -> dict:
    body = payload if isinstance(payload, str) else json.dumps(payload, indent=2, default=str)
    return {"content": [{"type": "text", "text": body}], "isError": False}


def _error_result(msg: str) -> dict:
    return {"content": [{"type": "text", "text": f"ERROR: {msg}"}], "isError": True}


def handle_tool_call(store: TicketStore, name: str, args: dict) -> dict:
    if name == "lookup_ticket":
        t = store.lookup(args["ticket_id"])
        return _text_result(t) if t else _error_result(f"ticket {args['ticket_id']} not found")

    if name == "search_tickets":
        results = store.search(args["query"], args.get("category"), int(args.get("limit", 5)))
        if not results:
            return _text_result("No matching tickets found.")
        return _text_result(
            [
                {
                    "ticket_id": r["ticket_id"],
                    "category": r["category"],
                    "priority": r["priority"],
                    "created_at": r["created_at"][:10],
                    "excerpt": r["body"][:180],
                }
                for r in results
            ]
        )

    if name == "update_ticket":
        try:
            entry = store.update(args["ticket_id"], args.get("priority"), args.get("note"))
        except KeyError as e:
            return _error_result(str(e))
        return _text_result({"updated": True, "audit_entry": entry})

    if name == "category_stats":
        return _text_result(store.stats(args.get("priority")))

    return _error_result(f"unknown tool '{name}'")


def serve(stdin=None, stdout=None) -> None:
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    store = TicketStore()

    while True:
        try:
            msg = read_message(stdin)
        except json.JSONDecodeError:
            continue
        if msg is None:
            break

        req_id, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}

        try:
            if method == "initialize":
                write_message(stdout, make_response(req_id, {
                    "protocolVersion": PROTOCOL_VERSION,
                    "serverInfo": SERVER_INFO,
                    "capabilities": {"tools": {}},
                }))
            elif method == "tools/list":
                write_message(stdout, make_response(req_id, {"tools": TOOLS}))
            elif method == "tools/call":
                name = params.get("name")
                if not name:
                    write_message(stdout, make_error(req_id, INVALID_PARAMS, "missing tool name"))
                    continue
                result = handle_tool_call(store, name, params.get("arguments") or {})
                write_message(stdout, make_response(req_id, result))
            elif method == "shutdown":
                write_message(stdout, make_response(req_id, {"ok": True}))
                break
            elif req_id is not None:
                write_message(stdout, make_error(req_id, METHOD_NOT_FOUND, f"unknown method {method}"))
        except Exception as e:  # noqa: BLE001
            if req_id is not None:
                write_message(stdout, make_error(req_id, INTERNAL_ERROR, repr(e)))


if __name__ == "__main__":
    serve()

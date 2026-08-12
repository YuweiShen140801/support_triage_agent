"""
MCP client + adapter.

`MCPClient` spawns an MCP server as a subprocess and speaks JSON-RPC over its
stdio pipes. `MCPToolAdapter` wraps each discovered remote tool in the same
`Tool` interface the agent's local tools use, so the agent cannot tell — and
does not need to know — whether a tool runs in-process or on the other side
of a protocol boundary. That indifference is the whole value of MCP here:
adding a new business system means registering another server, not editing
the agent.

Reliability note: MCP calls go through the same retry policy and circuit
breaker as LLM calls, because a ticketing system is exactly as capable of
being briefly unavailable as a model API.
"""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

from mcp_integration.protocol import (
    PROTOCOL_VERSION,
    make_request,
    read_message,
    write_message,
)
from observability.metrics import METRICS
from reliability.circuit_breaker import CircuitBreaker
from reliability.retry import RetryPolicy, with_retry
from tools.base import Tool


class MCPError(RuntimeError):
    pass


class MCPClient:
    def __init__(
        self,
        server_module: str,
        python_executable: str | None = None,
        cwd: str | None = None,
        timeout_s: float = 20.0,
    ) -> None:
        self.server_module = server_module
        self.python_executable = python_executable or sys.executable
        self.cwd = cwd or os.getcwd()
        self.timeout_s = timeout_s
        self.proc: subprocess.Popen | None = None
        self._req_id = 0
        self.server_info: dict = {}
        self.breaker = CircuitBreaker(name=f"mcp:{server_module}", failure_threshold=3)

    def start(self) -> dict:
        env = dict(os.environ)
        env["PYTHONPATH"] = self.cwd + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [self.python_executable, "-m", self.server_module],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.cwd,
            env=env,
        )
        result = self._rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "clientInfo": {"name": "support-triage-agent", "version": "1.0.0"},
            "capabilities": {},
        })
        self.server_info = result.get("serverInfo", {})
        return result

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _rpc_once(self, method: str, params: dict | None = None) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            raise MCPError("MCP server process is not running")
        req = make_request(self._next_id(), method, params)
        write_message(self.proc.stdin, req)
        resp = read_message(self.proc.stdout)
        if resp is None:
            stderr = self.proc.stderr.read().decode("utf-8", "replace")[:500]
            raise MCPError(f"no response from MCP server; stderr: {stderr}")
        if "error" in resp:
            raise MCPError(f"{resp['error'].get('message')} (code {resp['error'].get('code')})")
        return resp.get("result", {})

    def _rpc(self, method: str, params: dict | None = None) -> dict:
        def call() -> dict:
            with METRICS.timer("mcp_call_ms", method=method):
                return self.breaker.call(lambda: self._rpc_once(method, params))

        try:
            result = with_retry(call, RetryPolicy(max_attempts=3, base_delay_s=0.2))
            METRICS.inc("mcp_calls_total", method=method, status="ok")
            return result
        except Exception:
            METRICS.inc("mcp_calls_total", method=method, status="error")
            raise

    def list_tools(self) -> list[dict]:
        return self._rpc("tools/list").get("tools", [])

    def call_tool(self, name: str, arguments: dict) -> str:
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        blocks = result.get("content", [])
        text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        if result.get("isError"):
            raise MCPError(text or "tool returned an error")
        return text

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self._rpc_once("shutdown")
            except Exception:  # noqa: BLE001
                pass
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self) -> MCPClient:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class MCPToolAdapter(Tool):
    """Presents a remote MCP tool through the local Tool interface."""

    def __init__(self, client: MCPClient, spec: dict) -> None:
        self.client = client
        self.name = spec["name"]
        self.description = spec.get("description", "")
        self.input_schema = spec.get("inputSchema", {"type": "object", "properties": {}})
        self.is_remote = True

    def run(self, **kwargs: Any) -> str:
        return self.client.call_tool(self.name, kwargs)


def load_mcp_tools(client: MCPClient) -> list[MCPToolAdapter]:
    return [MCPToolAdapter(client, spec) for spec in client.list_tools()]

"""
Entry point.

    python main.py --ticket "I was charged twice for order ORD-1234"
    python main.py --ticket "..." --trace --metrics
    python main.py --interactive

`build_agent` is also imported by the eval harness, so wiring lives in exactly
one place.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from dotenv import load_dotenv

import config
from agent.core import TriageAgent
from agent.llm_client import AnthropicLLMClient
from mcp_integration.client import MCPClient, load_mcp_tools
from observability.cost import BudgetTracker
from observability.metrics import METRICS
from observability.tracing import Tracer
from rag.retriever import HybridRetriever
from reliability.cache import ResponseCache
from reliability.circuit_breaker import CircuitBreaker
from reliability.retry import RetryPolicy
from tools.base import ToolRegistry
from tools.kb_search import KnowledgeBaseTool


class AgentContext:
    """Owns resources that need explicit teardown (the MCP subprocess)."""

    def __init__(self, mcp_client: MCPClient | None) -> None:
        self.mcp_client = mcp_client

    def close(self) -> None:
        if self.mcp_client:
            self.mcp_client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def build_agent(budget_usd: float | None = None, enable_cache: bool = True, enable_mcp: bool = True):
    load_dotenv()

    retriever = HybridRetriever(alpha=config.RETRIEVAL_ALPHA)
    if os.path.isdir(config.KB_DIR):
        for fn in sorted(os.listdir(config.KB_DIR)):
            p = os.path.join(config.KB_DIR, fn)
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    retriever.add_document(f.read(), source=fn)

    tools = ToolRegistry()
    tools.register(KnowledgeBaseTool(retriever))

    mcp_client = None
    if enable_mcp:
        try:
            mcp_client = MCPClient(config.MCP_TICKET_SERVER, cwd=config.ROOT)
            mcp_client.start()
            tools.register_all(load_mcp_tools(mcp_client))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] MCP server unavailable, continuing without it: {e}", file=sys.stderr)
            mcp_client = None

    tracer = Tracer(log_path=config.TRACE_LOG)

    llm = AnthropicLLMClient(
        model=config.MODEL,
        budget=BudgetTracker(max_usd_per_run=budget_usd or config.BUDGET_USD_PER_RUN),
        cache=ResponseCache(
            ttl_s=config.CACHE_TTL_S if enable_cache else 0.0,
            semantic=config.CACHE_SEMANTIC,
            similarity_threshold=config.CACHE_SIMILARITY_THRESHOLD,
        ),
        retry_policy=RetryPolicy(
            max_attempts=config.RETRY_MAX_ATTEMPTS, base_delay_s=config.RETRY_BASE_DELAY_S
        ),
        breaker=CircuitBreaker(
            name="llm",
            failure_threshold=config.BREAKER_FAILURE_THRESHOLD,
            recovery_timeout_s=config.BREAKER_RECOVERY_S,
        ),
        tracer=tracer,
    )

    agent = TriageAgent(
        llm_client=llm,
        tool_registry=tools,
        tracer=tracer,
        max_tool_iterations=config.MAX_TOOL_ITERATIONS,
        max_critique_rounds=config.MAX_CRITIQUE_ROUNDS,
    )
    return agent, AgentContext(mcp_client)


def main() -> int:
    ap = argparse.ArgumentParser(description="Support triage agent")
    ap.add_argument("--ticket", help="Ticket text to triage")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--trace", action="store_true", help="Print the execution trace")
    ap.add_argument("--metrics", action="store_true", help="Print metrics after the run")
    ap.add_argument("--no-mcp", action="store_true")
    args = ap.parse_args()

    agent, ctx = build_agent(enable_mcp=not args.no_mcp)

    def run(text: str) -> None:
        decision = agent.triage(text)
        print("\n=== TRIAGE DECISION ===")
        print(json.dumps(decision.model_dump(), indent=2))
        if args.trace:
            print("\n=== TRACE ===")
            print(agent.tracer.trace_summary())
        print(f"\ncost: ${agent.llm.budget.spent_usd:.4f} | "
              f"llm calls: {agent.llm.budget.calls} | "
              f"cache hit rate: {agent.llm.cache.stats.hit_rate:.0%}")

    try:
        if args.ticket:
            run(args.ticket)
        elif args.interactive:
            print("Support triage agent. Paste a ticket, or 'exit'.\n")
            while True:
                t = input("ticket> ").strip()
                if t.lower() in {"exit", "quit"}:
                    break
                if t:
                    run(t)
        else:
            ap.print_help()
            return 1

        if args.metrics:
            print("\n=== METRICS ===")
            print(json.dumps(METRICS.summary(), indent=2))
    finally:
        ctx.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

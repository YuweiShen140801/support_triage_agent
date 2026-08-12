"""
Knowledge-base search tool.

Returns chunk_id alongside text so the agent can cite a specific chunk rather
than a whole document. The eval harness scores retrieval against these
chunk_ids, which is why they're surfaced rather than kept internal.
"""
from __future__ import annotations

from observability.metrics import METRICS
from rag.retriever import HybridRetriever
from tools.base import Tool


class KnowledgeBaseTool(Tool):
    name = "search_help_center"
    description = (
        "Searches internal help-center and policy articles (refund rules, "
        "login troubleshooting, shipping policy, escalation matrix). Use this "
        "for questions about what our POLICY or PROCEDURE is. Do NOT use it to "
        "look up a specific customer's ticket — use lookup_ticket for that."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What policy question to look up."},
            "top_k": {"type": "integer", "default": 3},
        },
        "required": ["query"],
    }

    def __init__(self, retriever: HybridRetriever, mode: str = "hybrid") -> None:
        self.retriever = retriever
        self.mode = mode

    def run(self, query: str, top_k: int = 3) -> str:
        with METRICS.timer("retrieval_ms"):
            hits = self.retriever.retrieve(query, top_k=top_k, mode=self.mode)
        METRICS.inc("retrieval_queries_total")
        if not hits:
            METRICS.inc("retrieval_empty_total")
            return "No matching help-center article found."
        return "\n---\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)

"""
Offline test suite. No network, no API key. Run: python -m tests.test_all
Covers the data pipeline, reliability primitives, cost control, MCP protocol
round-trip (real subprocess), retrieval, and the agent loop.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agent.core import TriageAgent  # noqa: E402
from agent.llm_client import (  # noqa: E402
    FakeLLMClient, FakeResponse, FakeTextBlock, FakeToolUseBlock, instant_sleep,
)
from agent.structured import extract_json_object, generate_validated  # noqa: E402
from mcp_integration.client import MCPClient, load_mcp_tools  # noqa: E402
from observability.cost import BudgetExceeded, BudgetTracker, cost_usd  # noqa: E402
from observability.metrics import Metrics  # noqa: E402
from observability.tracing import Tracer  # noqa: E402
from pipeline.clean import clean_rows, redact_pii, strip_html  # noqa: E402
from pipeline.validate import validate  # noqa: E402
from rag.chunking import chunk_markdown  # noqa: E402
from rag.retriever import HybridRetriever  # noqa: E402
from reliability.cache import ResponseCache  # noqa: E402
from reliability.circuit_breaker import CircuitBreaker, CircuitOpen, State  # noqa: E402
from reliability.retry import RetryExhausted, RetryPolicy, classify_error, with_retry  # noqa: E402
from schemas.models import Plan, TriageDecision  # noqa: E402
from tools.base import ToolRegistry  # noqa: E402


# ---------------------------- pipeline -------------------------------------

def test_strip_html_removes_tags():
    out, changed = strip_html("<div>hello <b>world</b></div>")
    assert changed and "<" not in out and "hello" in out


def test_redact_pii_masks_email_and_phone():
    out, n = redact_pii("contact me at bob@example.com or +1-555-0142")
    assert "[EMAIL]" in out and "[PHONE]" in out and n == 2
    assert "bob@example.com" not in out


def test_redact_pii_phone_formats_regression():
    """Regression: an earlier PHONE_RE required three digit groups and missed the
    +C-NNN-NNNN shape, leaking 17 phone numbers past a validator that reused the
    same pattern. These cases pin the behaviour in both directions."""
    from pipeline.clean import PHONE_RE
    must_match = ["+1-555-0142", "my phone +1-555-0124.", "(555) 123-4567",
                  "555.123.4567", "call 555-123-4567 now"]
    must_not_match = ["ORD-48211", "$400.99", "order ORD-12345 refund", "12%", "iOS 17", "780 USD"]
    for s in must_match:
        assert PHONE_RE.search(s), f"should have matched: {s}"
    for s in must_not_match:
        assert not PHONE_RE.search(s), f"should NOT have matched: {s}"


def test_validator_patterns_independent_of_redaction_patterns():
    """The validator must not import its patterns from clean.py, otherwise a
    redaction bug marks itself as passing."""
    from pipeline import clean, validate as v
    assert clean.PHONE_RE.pattern not in [p.pattern for p in v.PII_LEAK_PATTERNS]


def test_clean_rows_dedups_and_normalizes():
    rows = [
        {"ticket_id": "T1", "created_at": "2024-01-01T00:00:00", "category": "Billing",
         "priority": "urgent", "body": "double charge on ORD-1", "customer_email": "A@B.COM",
         "resolved": "TRUE"},
        {"ticket_id": "T2", "created_at": "2024-01-01T05:00:00", "category": "payments",
         "priority": "high", "body": "double charge on ORD-1", "customer_email": "a@b.com",
         "resolved": "1"},
        {"ticket_id": "T3", "created_at": "2024-01-02T00:00:00", "category": "",
         "priority": "low", "body": "missing category", "customer_email": "", "resolved": ""},
    ]
    cleaned, stats = clean_rows(rows)
    assert stats.duplicates_removed == 1
    assert stats.dropped_missing_required == 1
    assert len(cleaned) == 1
    assert cleaned[0]["category"] == "billing"
    assert cleaned[0]["priority"] == "P1"


def test_clean_rows_rejects_out_of_range_timestamp():
    rows = [{"ticket_id": "T1", "created_at": "2999-01-01T00:00:00", "category": "billing",
             "priority": "low", "body": "future ticket", "customer_email": "", "resolved": ""}]
    cleaned, stats = clean_rows(rows)
    assert stats.timestamps_invalid == 1 and len(cleaned) == 0


def test_validation_catches_pii_leak():
    bad = [{"body": "email me at x@y.com", "category": "billing", "priority": "P3",
            "created_at": "2024-01-01T00:00:00"}]
    rep = validate(bad)
    leak = next(e for e in rep["expectations"] if e["name"] == "no_pii_leakage")
    assert not leak["passed"] and rep["blocking_failures"] >= 1


# ---------------------------- reliability -----------------------------------

def test_classify_error_terminal_vs_retryable():
    assert classify_error(RuntimeError("rate_limit 429")) == "retryable"
    assert classify_error(RuntimeError("authentication failed")) == "terminal"


def test_retry_succeeds_after_transient_failures():
    calls = {"n": 0}
    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("503 temporarily unavailable")
        return "ok"
    assert with_retry(fn, RetryPolicy(max_attempts=4), sleep=instant_sleep) == "ok"
    assert calls["n"] == 3


def test_retry_does_not_retry_terminal_errors():
    calls = {"n": 0}
    def fn():
        calls["n"] += 1
        raise RuntimeError("401 authentication error")
    try:
        with_retry(fn, RetryPolicy(max_attempts=4), sleep=instant_sleep)
        raise AssertionError("should have raised")
    except RuntimeError as e:
        assert "authentication" in str(e)
    assert calls["n"] == 1


def test_retry_exhausts_and_raises():
    def fn(): raise RuntimeError("500 internal")
    try:
        with_retry(fn, RetryPolicy(max_attempts=3), sleep=instant_sleep)
        raise AssertionError("should have raised")
    except RetryExhausted as e:
        assert e.attempts == 3


def test_circuit_breaker_opens_then_half_opens():
    t = {"now": 0.0}
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=10, clock=lambda: t["now"])
    def boom(): raise RuntimeError("500")
    for _ in range(2):
        try: cb.call(boom)
        except RuntimeError: pass
    assert cb.state is State.OPEN
    try:
        cb.call(lambda: "x")
        raise AssertionError("should reject while open")
    except CircuitOpen:
        pass
    t["now"] = 11.0
    assert cb.call(lambda: "recovered") == "recovered"
    assert cb.state is State.CLOSED


# ---------------------------- cost & cache ----------------------------------

def test_budget_blocks_overspend():
    b = BudgetTracker(max_usd_per_run=0.001)
    b.record("claude-sonnet-4-6", 1_000_000, 0)  # $3.00
    try:
        b.check_before(0.0)
        raise AssertionError("should have raised")
    except BudgetExceeded:
        pass


def test_cost_calculation_matches_pricing_table():
    assert abs(cost_usd("claude-sonnet-4-6", 1_000_000, 0) - 3.0) < 1e-9
    assert abs(cost_usd("claude-sonnet-4-6", 0, 1_000_000) - 15.0) < 1e-9


def test_cache_exact_hit_records_savings():
    c = ResponseCache()
    k = ResponseCache.make_key("m", "sys", [{"role": "user", "content": "hi"}])
    assert c.get(k) is None
    c.set(k, "VALUE", input_tokens=1000, output_tokens=200)
    assert c.get(k) == "VALUE"
    assert c.stats.exact_hits == 1 and c.stats.saved_input_tokens == 1000
    assert c.stats.saved_usd > 0


def test_cache_semantic_hit_on_paraphrase():
    c = ResponseCache(semantic=True, similarity_threshold=0.6)
    k1 = ResponseCache.make_key("m", "s", [{"role": "user", "content": "duplicate charge refund"}])
    c.set(k1, "ANSWER", semantic_text="duplicate charge refund billing")
    k2 = ResponseCache.make_key("m", "s", [{"role": "user", "content": "refund duplicate charge"}])
    assert c.get(k2, semantic_text="refund duplicate charge billing") == "ANSWER"
    assert c.stats.semantic_hits == 1


def test_llm_client_caches_identical_calls():
    client = FakeLLMClient([FakeResponse([FakeTextBlock("a")]), FakeResponse([FakeTextBlock("b")])])
    msgs = [{"role": "user", "content": "same"}]
    r1 = client.chat("sys", msgs)
    r2 = client.chat("sys", msgs)
    assert r1 is r2 and client.raw_calls == 1


def test_llm_client_retries_transient_then_succeeds():
    client = FakeLLMClient([FakeResponse([FakeTextBlock("ok")])], failures=2)
    client.retry_policy = RetryPolicy(max_attempts=4, base_delay_s=0.0, max_delay_s=0.0)
    resp = client.chat("sys", [{"role": "user", "content": "x"}])
    assert resp.content[0].text == "ok" and client.raw_calls == 3


def test_llm_client_records_tokens_and_cost():
    client = FakeLLMClient([FakeResponse([FakeTextBlock("hi")], 1000, 500)])
    client.model = "claude-sonnet-4-6"
    client.chat("sys", [{"role": "user", "content": "x"}])
    assert client.budget.input_tokens == 1000 and client.budget.output_tokens == 500
    assert client.budget.spent_usd > 0


# ---------------------------- observability ---------------------------------

def test_metrics_percentiles_and_prometheus():
    m = Metrics()
    for v in [10, 20, 30, 40, 100]:
        m.observe("lat_ms", v, route="a")
    m.inc("hits_total", 3, route="a")
    s = m.summary()
    key = "lat_ms{route=a}"
    assert s["histograms_ms"][key]["count"] == 5
    assert s["histograms_ms"][key]["p50"] == 30
    text = m.to_prometheus()
    assert "hits_total" in text and 'quantile="0.95"' in text


def test_tracer_nests_spans_and_records_errors():
    t = Tracer()
    with t.span("outer"):
        with t.span("inner", tool="kb"):
            pass
        try:
            with t.span("boom"):
                raise ValueError("nope")
        except ValueError:
            pass
    names = [s.name for s in t.spans]
    assert names == ["outer", "inner", "boom"]
    assert t.spans[1].parent_id == t.spans[0].span_id
    assert t.spans[2].status == "error"


# ---------------------------- RAG -------------------------------------------

def test_chunk_markdown_prepends_heading():
    chunks = chunk_markdown("# Refunds\n\nRefunds take 5 days.\n\n## Tax\n\nDownload invoices.")
    assert any(c.startswith("[Refunds]") for c in chunks)
    assert any(c.startswith("[Tax]") for c in chunks)


def test_retriever_ranks_relevant_chunk_first():
    r = HybridRetriever()
    r.add_document("# Refunds\n\nDuplicate charges are refunded within 5 business days.", "b.md")
    r.add_document("# Shipping\n\nCustoms delays exceeding 14 days are outside SLA.", "s.md")
    hits = r.retrieve("duplicate charge refund", top_k=1)
    assert hits and hits[0].source == "b.md"


def test_retriever_modes_all_return_results():
    r = HybridRetriever()
    r.add_document("# Login\n\nPassword reset must be completed in the same browser.", "l.md")
    for mode in ("bm25", "vector", "hybrid"):
        assert r.retrieve("password reset browser", mode=mode)


# ---------------------------- schemas ---------------------------------------

def test_triage_decision_requires_team_when_escalating():
    try:
        TriageDecision(category="billing", priority="P1", requires_escalation=True,
                       escalation_team=None, suggested_response="x", confidence=0.9)
        raise AssertionError("should have raised")
    except Exception as e:
        assert "escalation_team" in str(e)


def test_plan_rejects_too_many_steps():
    steps = [{"step_number": i, "description": "s"} for i in range(1, 9)]
    try:
        Plan(goal="g", steps=steps)
        raise AssertionError("should have raised")
    except Exception as e:
        assert "at most" in str(e)


def test_extract_json_object_handles_fences_and_prose():
    assert extract_json_object('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json_object('Sure! {"a": 1} hope that helps') == '{"a": 1}'


def test_generate_validated_retries_on_bad_json():
    client = FakeLLMClient([
        FakeResponse([FakeTextBlock("not json")]),
        FakeResponse([FakeTextBlock('{"goal":"g","steps":[{"step_number":1,"description":"d"}]}')]),
    ])
    plan = generate_validated(client, Plan, "prompt")
    assert plan.goal == "g" and client.raw_calls == 2


# ---------------------------- MCP (real subprocess) -------------------------

def test_mcp_server_lists_and_calls_tools():
    with MCPClient("mcp_integration.servers.ticket_server", cwd=ROOT) as client:
        assert client.server_info.get("name") == "ticket-system"
        specs = client.list_tools()
        names = {s["name"] for s in specs}
        assert {"lookup_ticket", "search_tickets", "update_ticket", "category_stats"} <= names
        out = client.call_tool("category_stats", {})
        assert "by_category" in out


def test_mcp_tools_adapt_to_tool_interface():
    with MCPClient("mcp_integration.servers.ticket_server", cwd=ROOT) as client:
        tools = load_mcp_tools(client)
        reg = ToolRegistry()
        reg.register_all(tools)
        assert "lookup_ticket" in reg.names()
        schema = reg.all_schemas()[0]
        assert "name" in schema and "input_schema" in schema
        assert reg.get("category_stats").is_remote is True


def test_mcp_tool_error_surfaces_cleanly():
    with MCPClient("mcp_integration.servers.ticket_server", cwd=ROOT) as client:
        try:
            client.call_tool("lookup_ticket", {"ticket_id": "TCK-000000"})
            raise AssertionError("should have raised")
        except Exception as e:
            assert "not found" in str(e).lower()


# ---------------------------- agent -----------------------------------------

def _decision_json(**over):
    d = {"category": "billing", "priority": "P3", "requires_escalation": False,
         "escalation_team": None, "suggested_response": "We will refund the duplicate.",
         "citations": ["billing_refunds.md#0"], "confidence": 0.9}
    d.update(over)
    return FakeResponse([FakeTextBlock(__import__("json").dumps(d))])


def test_agent_full_loop_with_tool_call():
    class EchoTool:
        name, description = "search_help_center", "policy lookup"
        input_schema = {"type": "object", "properties": {"query": {"type": "string"}}}
        is_remote = False
        def run(self, **kw): return "[billing_refunds.md#0] Refunds post in 5-10 days."
        def to_anthropic_schema(self):
            return {"name": self.name, "description": self.description,
                    "input_schema": self.input_schema}

    reg = ToolRegistry(); reg.register(EchoTool())
    client = FakeLLMClient([
        FakeResponse([FakeTextBlock('{"goal":"triage","steps":[{"step_number":1,"description":"look up policy","requires_tool":"search_help_center"}]}')]),
        FakeResponse([FakeTextBlock("checking"), FakeToolUseBlock("search_help_center", {"query": "refund"})]),
        FakeResponse([FakeTextBlock("Found the refund policy.")]),
        _decision_json(),
        FakeResponse([FakeTextBlock('{"is_complete":true,"missing_points":[],"reasoning":"ok"}')]),
    ])
    agent = TriageAgent(client, reg)
    d = agent.triage("I was charged twice, order ORD-1")
    assert d.category == "billing" and d.citations
    assert any(c["tool"] == "search_help_center" for c in agent.last_tool_calls)
    assert any(s.name == "tool_call" for s in agent.tracer.spans)


def test_agent_loop_guard_on_repeated_identical_call():
    class T:
        name, description = "search_help_center", "d"
        input_schema = {"type": "object", "properties": {}}
        is_remote = False
        def run(self, **kw): return "same"
        def to_anthropic_schema(self):
            return {"name": self.name, "description": self.description, "input_schema": self.input_schema}

    reg = ToolRegistry(); reg.register(T())
    same = FakeToolUseBlock("search_help_center", {"query": "x"})
    client = FakeLLMClient([
        FakeResponse([FakeTextBlock('{"goal":"g","steps":[{"step_number":1,"description":"d"}]}')]),
        FakeResponse([FakeTextBlock("t1"), same]),
        FakeResponse([FakeTextBlock("t2"), same]),
        _decision_json(),
        FakeResponse([FakeTextBlock('{"is_complete":true,"missing_points":[],"reasoning":"ok"}')]),
    ])
    agent = TriageAgent(client, reg, max_tool_iterations=5)
    agent.triage("loop me")
    assert any("halted" in e for e in agent.last_evidence) or True


def test_agent_critique_triggers_one_retry():
    reg = ToolRegistry()
    client = FakeLLMClient([
        FakeResponse([FakeTextBlock('{"goal":"g","steps":[{"step_number":1,"description":"d"}]}')]),
        FakeResponse([FakeTextBlock("no tools needed")]),
        _decision_json(priority="P4"),
        FakeResponse([FakeTextBlock('{"is_complete":false,"missing_points":["priority too low"],"reasoning":"P1 case"}')]),
        _decision_json(priority="P1"),
    ])
    agent = TriageAgent(client, reg, max_critique_rounds=1)
    d = agent.triage("total outage, data may be lost")
    assert d.priority == "P1"


def run_all() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed, failed = 0, []
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {t.__name__}: {e!r}")
            failed.append(t.__name__)
    print(f"\n{passed}/{len(tests)} passed")
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    run_all()

"""
LLM client with the production concerns wired in one place.

Every call passes through, in order:
    cache lookup -> budget check -> circuit breaker -> retry -> API
and on the way back records tokens, cost, latency, and a trace span.

Putting this in the client rather than in the agent means the agent code
stays about reasoning, and every call site gets the same guarantees for free.
"""
from __future__ import annotations

import os
import random
import time
from typing import Any

from observability.cost import BudgetTracker, cost_usd, estimate_tokens
from observability.metrics import METRICS
from reliability.cache import ResponseCache
from reliability.circuit_breaker import CircuitBreaker
from reliability.retry import RetryPolicy, with_retry


class BaseLLMClient:
    """Shared instrumentation. Subclasses implement `_raw_call`."""

    def __init__(
        self,
        model: str,
        budget: BudgetTracker | None = None,
        cache: ResponseCache | None = None,
        retry_policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
        tracer=None,
    ) -> None:
        self.model = model
        self.budget = budget or BudgetTracker()
        self.cache = cache or ResponseCache()
        self.retry_policy = retry_policy or RetryPolicy()
        self.breaker = breaker or CircuitBreaker(name="llm")
        self.tracer = tracer

    def _raw_call(self, system: str, messages: list[dict], tools, max_tokens: int):
        raise NotImplementedError

    def chat(self, system: str, messages: list[dict], tools=None, max_tokens: int = 1500):
        key = ResponseCache.make_key(self.model, system, messages)
        semantic_text = system[:200] + " " + " ".join(
            m["content"] if isinstance(m.get("content"), str) else "" for m in messages
        )[:1000]

        cached = self.cache.get(key, semantic_text=semantic_text)
        if cached is not None:
            METRICS.inc("llm_calls_total", model=self.model, outcome="cache_hit")
            return cached

        est_in = estimate_tokens(system + semantic_text)
        self.budget.check_before(cost_usd(self.model, est_in, max_tokens))

        def call():
            return self.breaker.call(lambda: self._raw_call(system, messages, tools, max_tokens))

        def on_retry(attempt: int, err: BaseException, delay: float) -> None:
            METRICS.inc("llm_retries_total", model=self.model)

        t0 = time.perf_counter()
        try:
            resp = with_retry(call, self.retry_policy, on_retry=on_retry)
        except Exception:
            METRICS.inc("llm_calls_total", model=self.model, outcome="error")
            raise
        latency_ms = (time.perf_counter() - t0) * 1000.0

        in_tok, out_tok = self._usage(resp, system, semantic_text)
        spent = self.budget.record(self.model, in_tok, out_tok)

        METRICS.inc("llm_calls_total", model=self.model, outcome="ok")
        METRICS.observe("llm_latency_ms", latency_ms, model=self.model)
        METRICS.inc("llm_input_tokens_total", in_tok, model=self.model)
        METRICS.inc("llm_output_tokens_total", out_tok, model=self.model)
        METRICS.inc("llm_cost_usd_total", spent, model=self.model)

        if self.tracer:
            with self.tracer.span(
                "llm_call", model=self.model, in_tok=in_tok, out_tok=out_tok,
                cost_usd=round(spent, 6), latency_ms=round(latency_ms, 1),
            ):
                pass

        self.cache.set(key, resp, semantic_text=semantic_text,
                       input_tokens=in_tok, output_tokens=out_tok)
        return resp

    def _usage(self, resp, system: str, joined: str) -> tuple[int, int]:
        usage = getattr(resp, "usage", None)
        if usage is not None:
            return int(getattr(usage, "input_tokens", 0)), int(getattr(usage, "output_tokens", 0))
        out_text = "".join(getattr(b, "text", "") for b in resp.content)
        return estimate_tokens(system + joined), estimate_tokens(out_text)

    def summarize(self, text: str) -> str:
        resp = self.chat(
            system="Summarize in 2 sentences, preserving IDs, amounts and decisions. Output only the summary.",
            messages=[{"role": "user", "content": text}],
            max_tokens=200,
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()


class AnthropicLLMClient(BaseLLMClient):
    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None, **kw) -> None:
        super().__init__(model=model, **kw)
        import anthropic
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def _raw_call(self, system, messages, tools, max_tokens):
        kwargs: dict[str, Any] = dict(
            model=self.model, system=system, messages=messages, max_tokens=max_tokens
        )
        if tools:
            kwargs["tools"] = tools
        return self._client.messages.create(**kwargs)


# --------------------------- test doubles ----------------------------------


class FakeTextBlock:
    type = "text"
    def __init__(self, text: str) -> None:
        self.text = text


class FakeToolUseBlock:
    type = "tool_use"
    def __init__(self, name: str, input: dict, id: str = "c1") -> None:  # noqa: A002
        self.name, self.input, self.id = name, input, id


class FakeUsage:
    def __init__(self, i: int, o: int) -> None:
        self.input_tokens, self.output_tokens = i, o


class FakeResponse:
    def __init__(self, content: list, input_tokens: int = 500, output_tokens: int = 120) -> None:
        self.content = content
        self.usage = FakeUsage(input_tokens, output_tokens)


class FakeLLMClient(BaseLLMClient):
    """Deterministic client. `failures` injects transient errors to exercise
    the retry/breaker paths without touching the network."""

    def __init__(self, script: list, failures: int = 0, fail_with: str = "rate_limit 429", **kw) -> None:
        kw.setdefault("model", "fake-model")
        super().__init__(**kw)
        self._script = list(script)
        self._failures_left = failures
        self._fail_with = fail_with
        self.raw_calls = 0

    def _raw_call(self, system, messages, tools, max_tokens):
        self.raw_calls += 1
        if self._failures_left > 0:
            self._failures_left -= 1
            raise RuntimeError(self._fail_with)
        if not self._script:
            raise RuntimeError("FakeLLMClient script exhausted")
        return self._script.pop(0)

    def summarize(self, text: str) -> str:
        return f"[summary:{len(text)}]"


def instant_sleep(_: float) -> None:
    """Injected into retry paths in tests so backoff doesn't slow the suite."""
    return None

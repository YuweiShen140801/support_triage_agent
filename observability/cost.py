"""
Token accounting and budget enforcement.

Prices are USD per million tokens and are set in ONE place so they can be
updated when vendor pricing changes. Verify current pricing against the
vendor's pricing page before relying on absolute cost figures — these are
the rates as configured, not a live feed.
"""
from __future__ import annotations

from dataclasses import dataclass, field


PRICING_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    # model_name: (input_price, output_price)
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "fake-model": (0.0, 0.0),
}
_DEFAULT_PRICE = (3.00, 15.00)


class BudgetExceeded(RuntimeError):
    """Raised when a run would exceed its configured spend cap."""


def estimate_tokens(text: str) -> int:
    """Rough char/4 heuristic. Used only when the API doesn't return usage
    (e.g. under the fake client). Real runs use reported usage."""
    return max(1, len(text) // 4)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICING_USD_PER_MTOK.get(model, _DEFAULT_PRICE)
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


@dataclass
class BudgetTracker:
    """Enforces a hard per-run spend cap. `check_before` is called prior to
    each LLM call so we refuse to start a call that would blow the budget,
    rather than discovering it afterwards."""

    max_usd_per_run: float = 0.50
    spent_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    by_model: dict[str, float] = field(default_factory=dict)

    def check_before(self, projected_usd: float = 0.0) -> None:
        if self.spent_usd + projected_usd > self.max_usd_per_run:
            raise BudgetExceeded(
                f"Run budget ${self.max_usd_per_run:.4f} would be exceeded "
                f"(spent ${self.spent_usd:.4f}, projected +${projected_usd:.4f})"
            )

    def record(self, model: str, input_tokens: int, output_tokens: int) -> float:
        c = cost_usd(model, input_tokens, output_tokens)
        self.spent_usd += c
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls += 1
        self.by_model[model] = self.by_model.get(model, 0.0) + c
        return c

    def reset(self) -> None:
        self.spent_usd = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self.by_model = {}

    def snapshot(self) -> dict:
        return {
            "spent_usd": round(self.spent_usd, 6),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "llm_calls": self.calls,
            "by_model": {k: round(v, 6) for k, v in self.by_model.items()},
        }

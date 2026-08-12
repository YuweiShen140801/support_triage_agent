"""
End-to-end agent evaluation.

Measures triage accuracy (category / priority / escalation), plus latency,
token cost, cache hit rate and retry counts, over the labelled set.

Requires ANTHROPIC_API_KEY (it makes real LLM calls). Estimated cost is
printed before the run and the BudgetTracker enforces a hard ceiling, so an
accidental loop cannot run up a bill.

Run: python -m eval.run_agent_eval [--limit N] [--no-cache]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from main import build_agent  # noqa: E402
from observability.metrics import METRICS  # noqa: E402

LABELS = os.path.join(ROOT, "eval", "labeled_set.json")
OUT = os.path.join(ROOT, "eval", "agent_report.json")

ESCALATION_SENSITIVE = {"EV07", "EV13", "EV14", "EV20", "EV06"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--budget", type=float, default=2.0)
    args = ap.parse_args()

    with open(LABELS) as f:
        cases = json.load(f)["cases"]
    if args.limit:
        cases = cases[: args.limit]

    agent, ctx = build_agent(budget_usd=args.budget, enable_cache=not args.no_cache)
    llm = agent.llm

    rows, latencies = [], []
    t_start = time.perf_counter()

    try:
        for c in cases:
            t0 = time.perf_counter()
            err = None
            try:
                d = agent.triage(c["ticket"])
                pred = d.model_dump()
            except Exception as e:  # noqa: BLE001
                pred, err = None, repr(e)
            dt = (time.perf_counter() - t0) * 1000
            latencies.append(dt)

            rows.append({
                "id": c["id"],
                "error": err,
                "latency_ms": round(dt, 1),
                "expected": {
                    "category": c["expected_category"],
                    "priority": c["expected_priority"],
                    "escalation": c["expected_escalation"],
                },
                "predicted": pred,
                "category_correct": bool(pred and pred["category"] == c["expected_category"]),
                "priority_correct": bool(pred and pred["priority"] == c["expected_priority"]),
                "escalation_correct": bool(pred and pred["requires_escalation"] == c["expected_escalation"]),
                "cited": bool(pred and pred.get("citations")),
            })
            status = "ERR" if err else ("OK " if rows[-1]["category_correct"] else "MISS")
            print(f"[{status}] {c['id']} {dt:7.0f}ms  {c['ticket'][:60]}")
    finally:
        ctx.close()

    n = len(rows)
    ok = [r for r in rows if not r["error"]]
    def rate(key): return sum(1 for r in ok if r[key]) / len(ok) if ok else 0.0

    # Escalation recall on the safety-critical subset: missing an escalation is
    # the expensive error, so it is reported separately from overall accuracy.
    esc_cases = [r for r in ok if r["id"] in ESCALATION_SENSITIVE]
    esc_recall = (sum(1 for r in esc_cases if r["predicted"] and r["predicted"]["requires_escalation"])
                  / len(esc_cases)) if esc_cases else 0.0

    summary = {
        "cases": n,
        "completed": len(ok),
        "errors": n - len(ok),
        "category_accuracy": round(rate("category_correct"), 4),
        "priority_accuracy": round(rate("priority_correct"), 4),
        "escalation_accuracy": round(rate("escalation_correct"), 4),
        "escalation_recall_critical_subset": round(esc_recall, 4),
        "citation_rate": round(rate("cited"), 4),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 1),
            "p50": round(sorted(latencies)[len(latencies) // 2], 1),
            "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
        },
        "cost": llm.budget.snapshot(),
        "cost_per_ticket_usd": round(llm.budget.spent_usd / n, 6) if n else 0.0,
        "cache": llm.cache.stats.as_dict(),
        "breaker": llm.breaker.snapshot(),
        "wall_clock_s": round(time.perf_counter() - t_start, 1),
    }

    with open(OUT, "w") as f:
        json.dump({"summary": summary, "rows": rows, "metrics": METRICS.summary()}, f, indent=2)

    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"{k:38} {v}")
    print(f"\nWrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

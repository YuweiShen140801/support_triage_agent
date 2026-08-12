"""
Triage agent.

Flow: plan -> gather evidence via tools (ReAct loop) -> structured decision
-> critique -> bounded retry. Every stage is a trace span, so a slow or
failing run can be attributed to a stage without re-running it.

The output is a validated `TriageDecision`, not prose — that's what makes
this consumable by a ticket system rather than only by a human reader.
"""
from __future__ import annotations

import json

from agent.prompts import CRITIQUE_PROMPT, PLANNER_PROMPT, SYSTEM_PROMPT, TRIAGE_PROMPT
from agent.structured import generate_validated
from observability.metrics import METRICS
from observability.tracing import Tracer
from schemas.models import CritiqueResult, Plan, TriageDecision


class TriageAgent:
    def __init__(
        self,
        llm_client,
        tool_registry,
        tracer: Tracer | None = None,
        max_tool_iterations: int = 5,
        max_critique_rounds: int = 1,
    ) -> None:
        self.llm = llm_client
        self.tools = tool_registry
        self.tracer = tracer or Tracer()
        self.max_tool_iterations = max_tool_iterations
        self.max_critique_rounds = max_critique_rounds
        self.last_evidence: list[str] = []
        self.last_tool_calls: list[dict] = []

    def _system(self) -> str:
        return SYSTEM_PROMPT.format(tool_descriptions=self.tools.describe())

    def triage(self, ticket: str) -> TriageDecision:
        self.tracer.new_trace()
        self.last_evidence, self.last_tool_calls = [], []
        METRICS.inc("triage_requests_total")

        with self.tracer.span("triage", ticket_chars=len(ticket)):
            with self.tracer.span("plan"):
                plan = generate_validated(
                    self.llm, Plan,
                    PLANNER_PROMPT.format(tool_names=", ".join(self.tools.names()), ticket=ticket),
                    max_tokens=600,
                )

            with self.tracer.span("gather_evidence", steps=len(plan.steps)):
                evidence = self._gather(ticket, plan)

            with self.tracer.span("decide"):
                decision = generate_validated(
                    self.llm, TriageDecision,
                    TRIAGE_PROMPT.format(ticket=ticket, evidence=evidence or "(none)"),
                )

            for _ in range(self.max_critique_rounds):
                with self.tracer.span("critique"):
                    crit = generate_validated(
                        self.llm, CritiqueResult,
                        CRITIQUE_PROMPT.format(ticket=ticket, decision=decision.model_dump_json()),
                        max_tokens=500,
                    )
                if crit.is_complete:
                    break
                METRICS.inc("triage_critique_rejections_total")
                with self.tracer.span("decide_retry"):
                    decision = generate_validated(
                        self.llm, TriageDecision,
                        TRIAGE_PROMPT.format(
                            ticket=ticket,
                            evidence=(evidence or "(none)")
                            + f"\n\nGaps to address: {'; '.join(crit.missing_points)}",
                        ),
                    )

        METRICS.observe("triage_total_ms", self.tracer.total_ms())
        METRICS.inc("triage_completed_total", escalated=str(decision.requires_escalation).lower())
        return decision

    def _gather(self, ticket: str, plan: Plan) -> str:
        plan_text = "\n".join(f"{s.step_number}. {s.description}" for s in plan.steps)
        messages = [{"role": "user", "content":
                     f"Ticket:\n{ticket}\n\nPlan:\n{plan_text}\n\n"
                     "Gather the evidence you need using tools. When you have enough, "
                     "reply with a short summary of what you found."}]
        last_sig = None
        collected: list[str] = []

        for _ in range(self.max_tool_iterations):
            resp = self.llm.chat(system=self._system(), messages=messages,
                                 tools=self.tools.all_schemas())
            texts = [b.text for b in resp.content if b.type == "text"]
            calls = [b for b in resp.content if b.type == "tool_use"]

            if not calls:
                if texts:
                    collected.append("".join(texts))
                break

            messages.append({"role": "assistant", "content": resp.content})
            results = []

            for c in calls:
                sig = (c.name, json.dumps(c.input, sort_keys=True))
                if sig == last_sig:
                    METRICS.inc("tool_loop_guard_triggered_total", tool=c.name)
                    collected.append(f"(halted: repeated identical call to {c.name})")
                    return "\n".join(collected)
                last_sig = sig

                tool = self.tools.get(c.name)
                with self.tracer.span("tool_call", tool=c.name, remote=getattr(tool, "is_remote", False)):
                    if tool is None:
                        out, ok = f"ERROR: unknown tool {c.name}", False
                    else:
                        try:
                            out, ok = tool.run(**c.input), True
                        except Exception as e:  # noqa: BLE001
                            out, ok = f"ERROR: {e}", False

                METRICS.inc("tool_calls_total", tool=c.name, status="ok" if ok else "error")
                self.last_tool_calls.append({"tool": c.name, "input": c.input, "ok": ok})
                collected.append(f"[{c.name}] {out}")
                results.append({"type": "tool_result", "tool_use_id": c.id,
                                "content": out, "is_error": not ok})

            messages.append({"role": "user", "content": results})

        self.last_evidence = collected
        return "\n".join(collected)

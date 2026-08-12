# Support Triage Agent

An LLM agent that triages customer support tickets: it classifies them,
assigns priority, decides whether they need escalation, and drafts a
policy-grounded response — with the data pipeline, reliability engineering,
business-system integration, and measurement infrastructure that separate a
running system from a demo.

**Every number in this README was produced by running the code in this repo.**
The offline portions (data pipeline, retrieval evaluation, test suite) are
reproducible without an API key: `make all`.

---

## Scope and honesty notes

Read this section before using anything here as a claim.

- **The dataset is synthetic.** `scripts/generate_raw_data.py` produces it. What
  is realistic is the *defect distribution* — duplicated exports, HTML from an
  email gateway, mojibake from a bad encoding round-trip, PII in free text,
  inconsistent category labels, out-of-range timestamps. The cleaning pipeline
  is written against those defects and its counts are real. The data is not.
- **The metrics are system metrics, not business metrics.** Retrieval
  precision, latency percentiles, cost per ticket, and cache hit rate are
  measured. There is no claim about deflection rate, handling time, or CSAT,
  because nothing here has been deployed to real users and inventing such a
  number would not survive one follow-up question.
- **The MCP server is real protocol against a local backend.** It speaks
  JSON-RPC 2.0 over stdio and is exercised by tests that spawn it as a
  subprocess. It stands in for Zendesk/Jira/ServiceNow; it is not one of them.

---

## What it does

Given a ticket, the agent:

1. **Plans** 2–4 steps (validated against a Pydantic schema, retried on
   invalid JSON with the validation error fed back)
2. **Gathers evidence** in a ReAct loop, calling help-center retrieval (local)
   and ticket-system tools (remote, over MCP)
3. **Emits a structured `TriageDecision`** — category, priority, escalation
   flag, escalation team, drafted response, citations, confidence — not prose,
   so a downstream system can act on it
4. **Critiques its own decision** against the ticket and retries once if the
   critique finds gaps
5. Records a **trace, metrics, and cost** for the whole run

---

## Measured results

### Data pipeline (`make data pipeline`)

| Metric | Value |
|---|---|
| Raw rows → clean rows | 452 → 376 (83.2% retained) |
| Exact/near duplicates removed | 46 |
| Dropped: missing required fields | 20 |
| Dropped: out-of-range timestamps | 10 |
| HTML stripped | 173 rows |
| Encoding corruption repaired | 24 rows |
| Signatures / quoted replies removed | 292 rows |
| **PII redacted** | **63 rows (63 spans)** |
| Category labels normalized | 327 rows |
| Throughput | ~20,500 rows/sec (0.022s) |
| Data-quality gate | **7/7 expectations passed** |

The gate exits non-zero on a blocking failure, so it can sit in CI and stop
bad data reaching the knowledge base.

### A real defect found during development

The first version of `PHONE_RE` required three digit groups and therefore
missed the very common `+1-555-0142` shape. **17 phone numbers leaked into the
cleaned dataset.** The failure was invisible because `pipeline/validate.py`
reused the *same* regex — the check that was supposed to catch the bug shared
the bug.

Two fixes, both retained as tests:

1. The phone pattern was corrected and pinned by
   `test_redact_pii_phone_formats_regression` with 5 must-match and 6
   must-not-match cases (order IDs, currency amounts, percentages, OS versions
   must not be treated as phone numbers).
2. `validate.py` now uses **deliberately independent, broader** patterns, and
   `test_validator_patterns_independent_of_redaction_patterns` asserts they are
   not shared. A validator that imports its patterns from the code it validates
   can only ever confirm that code's assumptions.

PII spans redacted went from 40 to 63 after the fix.

### Retrieval quality (`make eval-retrieval`)

20 hand-labelled cases against 16 chunks from 4 policy documents; 18 cases
carry gold chunk ids.

| Ranking mode | P@3 | R@3 | MRR | Hit rate | Mean latency |
|---|---|---|---|---|---|
| **BM25 only** | **0.407** | **0.861** | **0.815** | 0.889 | 0.18 ms |
| Hybrid (α=0.7) | 0.352 | 0.833 | 0.759 | 0.889 | 0.17 ms |
| Vector only | 0.259 | 0.667 | 0.667 | 0.722 | 0.16 ms |

**The simpler method won, and the code ships the measured winner.** The α sweep
is monotonic — every unit of weight moved from BM25 to the vector signal makes
retrieval worse:

| α (BM25 weight) | 0.0 | 0.3 | 0.5 | 0.7 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|
| P@3 | 0.259 | 0.315 | 0.352 | 0.352 | 0.352 | **0.407** |
| MRR | 0.667 | 0.722 | 0.759 | 0.759 | 0.787 | **0.815** |

This is the expected result given the embedding is a lexical hashing
projection, not a semantic model (`rag/embeddings.py` documents this): it adds
noise to a signal BM25 already captures better. `config.RETRIEVAL_ALPHA`
therefore defaults to **1.0**. The fusion machinery is retained because
swapping in a real sentence-embedding model should flip this — at which point
the sweep is re-run and α is chosen empirically rather than by preference.

k sweep (precision/recall tradeoff, hybrid): k=1 → P@1 0.667 / R@1 0.611;
k=3 → P@3 0.352 / R@3 0.833; k=5 → P@5 0.266 / R@5 0.889.

### Agent evaluation (`make eval-agent`, requires API key)

`eval/run_agent_eval.py` measures category / priority / escalation accuracy,
citation rate, p50 and p95 latency, cost per ticket, cache hit rate, and
retry counts over the same labelled set, writing `eval/agent_report.json`.
Escalation recall is reported separately on the safety-critical subset
(EV06, EV07, EV13, EV14, EV20) because a missed escalation is the expensive
error and averaging hides it.

**No numbers are quoted here** because this requires live API calls and would
differ per run and per model. Run it and read your own report. The
`BudgetTracker` enforces a hard ceiling (`--budget`, default $2.00) so an
accidental loop cannot run up a bill.

### Test suite (`make test`)

**34/34 passing, fully offline, no API key.** Coverage includes the cleaning
transforms, the data-quality gate, retry classification and exhaustion,
circuit-breaker state transitions, budget enforcement, cost arithmetic against
the pricing table, exact and semantic cache hits, metric percentiles and
Prometheus export, trace nesting and error capture, chunking, retrieval
ranking, schema validators, JSON extraction and retry, **a real MCP subprocess
round-trip**, and three agent-loop scenarios including the repeated-tool-call
guard and critique-triggered retry.

---

## Architecture

```
support_triage_agent/
├── scripts/generate_raw_data.py   synthetic messy-data generator
├── pipeline/
│   ├── clean.py                   transforms; each returns (value, defect_flag)
│   ├── validate.py                data-quality gate (independent patterns)
│   └── run.py                     CLI; non-zero exit on blocking failure
├── observability/
│   ├── metrics.py                 counters, histograms, Prometheus export
│   ├── tracing.py                 nested spans -> NDJSON
│   └── cost.py                    pricing table, BudgetTracker
├── reliability/
│   ├── retry.py                   exponential backoff + full jitter
│   ├── circuit_breaker.py         closed / open / half-open
│   └── cache.py                   exact + semantic, records savings
├── mcp_integration/
│   ├── protocol.py                JSON-RPC 2.0 framing
│   ├── client.py                  subprocess client + Tool adapter
│   └── servers/ticket_server.py   ticket system over MCP
├── rag/                           chunking, embeddings, hybrid retriever
├── agent/                         llm_client, prompts, structured, core
├── schemas/models.py              TriageDecision, Plan, CritiqueResult
├── eval/                          labelled set + retrieval and agent harnesses
└── tests/test_all.py              34 offline tests
```

### Design decisions worth defending

**Reliability lives in the LLM client, not the agent.** Every call passes
through cache → budget check → circuit breaker → retry → API, and records
tokens, cost, latency, and a span on the way back. The agent code stays about
reasoning; every call site gets the same guarantees without repeating them.

**Retry classifies errors before retrying.** A 401 fails immediately; a 429 or
503 is retried. Retrying a terminal error wastes latency and quota to reach the
same outcome. Backoff uses full jitter, because synchronized retries turn a
brief upstream blip into a thundering herd.

**A circuit breaker sits above retry.** Retries alone don't help when a
dependency is genuinely down. The breaker trips after consecutive failures,
rejects immediately during recovery, then admits limited trial calls.

**Semantic caching is off by default.** It trades correctness risk for cost —
too low a threshold returns a neighbouring answer to a different question. The
machinery and its measurement exist; enabling it should follow measurement, so
`CACHE_SEMANTIC=false` and the threshold is a conservative 0.95.

**MCP tools are indistinguishable from local ones.** `MCPToolAdapter` presents
remote tools through the same `Tool` interface, so the agent doesn't know
whether a tool runs in-process or across a protocol boundary. Adding a second
business system means registering another server, not editing the agent.

**Output is a validated schema, not prose.** `TriageDecision` includes a
validator requiring `escalation_team` whenever `requires_escalation` is true —
an escalation with nowhere to go is not a valid decision, and that constraint
belongs in the type, not in a prompt.

**Chunks carry their heading.** A retrieved fragment reading "must be escalated
to Trust and Safety" is useless without knowing which section it came from.

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env      # add ANTHROPIC_API_KEY for the agent (not needed for `make all`)

make all                  # generate data, run pipeline, run tests, run retrieval eval
```

Then:

```bash
python main.py --ticket "I was charged twice for order ORD-48211" --trace --metrics
python main.py --interactive
make eval-agent           # requires API key
```

---

## Limitations

- Synthetic data; no production traffic has run through this.
- The embedding is lexical, not semantic — documented in
  `rag/embeddings.py`, and the reason BM25 wins above.
- The labelled set is 20 cases. Enough to detect a large regression, not
  enough for a confident absolute accuracy claim.
- `classify_failure`-style heuristics and the labelled set were written by the
  same author as the system, which is a known source of optimistic bias.
- The MCP server holds mutations in process memory; restarting loses them.
- Single agent, no orchestrator-worker decomposition — not needed at this scope.

## Extending

Swap `rag/embeddings.py::embed()` for a sentence-transformers model or an
embeddings API, then re-run the α sweep and set `RETRIEVAL_ALPHA` from the
result. Point `MCPClient` at a vendor MCP server to replace the local ticket
backend. Both are contained changes by construction.

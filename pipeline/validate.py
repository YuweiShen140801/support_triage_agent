"""
Data-quality validation gate.

Expectations are declared, evaluated, and reported. A FAILING expectation
marked `blocking=True` makes the pipeline exit non-zero, so this can sit in
CI and stop bad data from reaching the knowledge base — that's the point of
having it as a separate stage rather than assertions buried in clean.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

VALID_CATEGORIES = {"billing", "login_auth", "shipping", "bug_report", "feature_request"}
VALID_PRIORITIES = {"P1", "P2", "P3", "P4"}
# DELIBERATELY INDEPENDENT of the redaction patterns in pipeline/clean.py.
# These are intentionally broader (higher false-positive rate is acceptable in a
# validator) so that a bug in a redaction regex cannot also blind the check that
# is supposed to catch it. A previous version shared the patterns and therefore
# reported "no PII leakage" while 17 phone numbers were passing through.
PII_LEAK_PATTERNS = [
    re.compile(r"[\w\.\-\+]+@[\w\-]+\.[\w\.\-]+"),          # any email shape
    re.compile(r"\+?\d[\d\-\.\s\(\)]{6,}\d"),                # any long digit run
    re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+\s+(?:St|Street|Ave|Avenue|Rd|Road)\b"),
]


@dataclass
class Expectation:
    name: str
    fn: Callable[[list[dict]], tuple[bool, str]]
    blocking: bool = True


def _expect_non_empty(rows: list[dict]) -> tuple[bool, str]:
    return len(rows) > 0, f"row_count={len(rows)}"


def _expect_no_null_required(rows: list[dict]) -> tuple[bool, str]:
    bad = [r for r in rows if not r.get("body") or not r.get("category") or not r.get("created_at")]
    return len(bad) == 0, f"{len(bad)} rows with null required fields"


def _expect_valid_categories(rows: list[dict]) -> tuple[bool, str]:
    bad = {r["category"] for r in rows} - VALID_CATEGORIES
    return not bad, f"unexpected categories: {sorted(bad)}"


def _expect_valid_priorities(rows: list[dict]) -> tuple[bool, str]:
    bad = {r["priority"] for r in rows} - VALID_PRIORITIES
    return not bad, f"unexpected priorities: {sorted(bad)}"


def _expect_no_pii_leak(rows: list[dict]) -> tuple[bool, str]:
    leaks = 0
    for r in rows:
        for pat in PII_LEAK_PATTERNS:
            if pat.search(r["body"]):
                leaks += 1
                break
    return leaks == 0, f"{leaks} rows still contain PII-shaped strings"


def _expect_unique_content(rows: list[dict]) -> tuple[bool, str]:
    keys = [(r["body"][:200], r["category"], r["created_at"][:10]) for r in rows]
    dupes = len(keys) - len(set(keys))
    return dupes == 0, f"{dupes} duplicate content keys remain"


def _expect_min_body_length(rows: list[dict]) -> tuple[bool, str]:
    short = [r for r in rows if len(r["body"]) < 15]
    ratio = len(short) / len(rows) if rows else 0
    return ratio < 0.05, f"{len(short)} rows ({ratio:.1%}) shorter than 15 chars"


EXPECTATIONS = [
    Expectation("non_empty_dataset", _expect_non_empty),
    Expectation("no_null_required_fields", _expect_no_null_required),
    Expectation("categories_in_allowed_set", _expect_valid_categories),
    Expectation("priorities_in_allowed_set", _expect_valid_priorities),
    Expectation("no_pii_leakage", _expect_no_pii_leak),
    Expectation("content_deduplicated", _expect_unique_content),
    Expectation("body_length_reasonable", _expect_min_body_length, blocking=False),
]


def validate(rows: list[dict]) -> dict[str, Any]:
    results = []
    blocking_failures = 0
    for exp in EXPECTATIONS:
        ok, detail = exp.fn(rows)
        if not ok and exp.blocking:
            blocking_failures += 1
        results.append(
            {"name": exp.name, "passed": ok, "blocking": exp.blocking, "detail": detail}
        )
    return {
        "expectations": results,
        "passed": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "blocking_failures": blocking_failures,
    }

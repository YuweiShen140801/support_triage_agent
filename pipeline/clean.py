"""
Cleaning stage of the ingestion pipeline.

Each transform is a pure function returning (value, defect_flag) so the
pipeline can COUNT what it fixed rather than silently mutating data. Those
counts are what data_quality_report.json is built from, and they're the
honest source of the "data quality" numbers quoted in the README.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# --- PII patterns -----------------------------------------------------------
EMAIL_RE = re.compile(r"[\w\.\-\+]+@[\w\-]+\.[\w\.\-]+")
# Matches: +1-555-0142, (555) 123-4567, 555.123.4567, 5551234567, +44 20 7946 0958
# NOTE: an earlier version required three digit groups after the country code and
# silently missed the very common +C-NNN-NNNN shape. That defect leaked 17 phone
# numbers into the cleaned output and was invisible because validate.py reused
# the same pattern. Validation now uses an INDEPENDENT, deliberately broader
# pattern (pipeline/validate.py) so a redaction bug cannot mark itself as passing.
PHONE_RE = re.compile(
    r"(?<![\d.$])(?:\+\d{1,3}[-.\s])?(?:\(\d{3}\)\s?|\d{3}[-.\s])\d{3,4}(?:[-.\s]?\d{4})?(?!\d)"
)
CARD_TAIL_RE = re.compile(r"\b(?:card ending|ending in|ending)\s*(\d{4})\b", re.I)
ADDRESS_RE = re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+\s+(?:St|Street|Ave|Avenue|Rd|Road)\b")

HTML_TAG_RE = re.compile(r"<[^>]+>")
QUOTE_BLOCK_RE = re.compile(r"On .{0,60}wrote:.*", re.S)
SIGNATURE_RE = re.compile(r"\n--\s*\n.*", re.S)

MOJIBAKE_FIXES = {
    "â€™": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€”": "—",
    "Ã©": "é",
    "Â": "",
}

CATEGORY_CANON = {
    "billing": "billing", "payments": "billing",
    "login_auth": "login_auth", "login": "login_auth", "auth": "login_auth",
    "login/auth": "login_auth", "account_access": "login_auth",
    "shipping": "shipping", "delivery": "shipping", "shipping/delivery": "shipping",
    "bug_report": "bug_report", "bug": "bug_report", "bug report": "bug_report",
    "defect": "bug_report",
    "feature_request": "feature_request", "feature": "feature_request",
    "feature request": "feature_request", "enhancement": "feature_request",
}

PRIORITY_CANON = {
    "p1": "P1", "urgent": "P1", "high": "P2", "p2": "P2",
    "medium": "P3", "normal": "P3", "low": "P4",
}

BOOL_CANON = {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}

MAX_VALID_DATE = datetime(2030, 1, 1)
MIN_VALID_DATE = datetime(2015, 1, 1)


@dataclass
class CleanStats:
    total_in: int = 0
    total_out: int = 0
    dropped_missing_required: int = 0
    duplicates_removed: int = 0
    html_stripped: int = 0
    mojibake_fixed: int = 0
    signatures_removed: int = 0
    pii_redacted: int = 0
    pii_spans_redacted: int = 0
    category_normalized: int = 0
    priority_normalized: int = 0
    timestamps_invalid: int = 0
    per_field_nulls: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        if self.total_in:
            d["retention_rate"] = round(self.total_out / self.total_in, 4)
        return d


def fix_mojibake(text: str) -> tuple[str, bool]:
    original = text
    for bad, good in MOJIBAKE_FIXES.items():
        text = text.replace(bad, good)
    return text, text != original


def strip_html(text: str) -> tuple[str, bool]:
    if "<" not in text and "&" not in text:
        return text, False
    out = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    out = HTML_TAG_RE.sub("", out)
    out = html.unescape(out)
    return out, out != text


def remove_quoted_and_signature(text: str) -> tuple[str, bool]:
    out = QUOTE_BLOCK_RE.sub("", text)
    out = SIGNATURE_RE.sub("", out)
    out = re.sub(r"\n(?:Best regards|Thanks|Regards),?\n.*", "", out, flags=re.S)
    out = re.sub(r"Sent from my \w+", "", out, flags=re.I)
    return out, out != text


def redact_pii(text: str) -> tuple[str, int]:
    n = 0
    def sub_count(pattern, repl, s):
        nonlocal n
        s2, k = pattern.subn(repl, s)
        n += k
        return s2

    text = sub_count(EMAIL_RE, "[EMAIL]", text)
    text = sub_count(PHONE_RE, "[PHONE]", text)
    text = sub_count(ADDRESS_RE, "[ADDRESS]", text)
    text = sub_count(CARD_TAIL_RE, "card ending [CARD]", text)
    return text, n


def normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def canon_category(raw: str) -> tuple[str | None, bool]:
    key = (raw or "").strip().lower()
    canon = CATEGORY_CANON.get(key)
    return canon, (canon is not None and canon != raw)


def canon_priority(raw: str) -> tuple[str, bool]:
    key = (raw or "").strip().lower()
    canon = PRIORITY_CANON.get(key, "P3")
    return canon, canon != raw


def parse_timestamp(raw: str) -> tuple[str | None, bool]:
    try:
        dt = datetime.fromisoformat((raw or "").strip())
    except ValueError:
        return None, True
    if not (MIN_VALID_DATE <= dt <= MAX_VALID_DATE):
        return None, True
    return dt.isoformat(), False


def clean_rows(rows: list[dict]) -> tuple[list[dict], CleanStats]:
    stats = CleanStats(total_in=len(rows))
    seen: set[tuple] = set()
    out: list[dict] = []
    null_counts: dict[str, int] = {}

    for row in rows:
        for k, v in row.items():
            if not str(v).strip():
                null_counts[k] = null_counts.get(k, 0) + 1

        body = str(row.get("body", ""))
        category_raw = str(row.get("category", ""))
        created_raw = str(row.get("created_at", ""))

        if not body.strip() or not category_raw.strip() or not created_raw.strip():
            stats.dropped_missing_required += 1
            continue

        body, did_moji = fix_mojibake(body)
        if did_moji:
            stats.mojibake_fixed += 1

        body, did_html = strip_html(body)
        if did_html:
            stats.html_stripped += 1

        body, did_sig = remove_quoted_and_signature(body)
        if did_sig:
            stats.signatures_removed += 1

        body, n_pii = redact_pii(body)
        if n_pii:
            stats.pii_redacted += 1
            stats.pii_spans_redacted += n_pii

        body = normalize_whitespace(body)
        if not body:
            stats.dropped_missing_required += 1
            continue

        cat, cat_changed = canon_category(category_raw)
        if cat is None:
            stats.dropped_missing_required += 1
            continue
        if cat_changed:
            stats.category_normalized += 1

        prio, prio_changed = canon_priority(str(row.get("priority", "")))
        if prio_changed:
            stats.priority_normalized += 1

        ts, ts_bad = parse_timestamp(created_raw)
        if ts_bad:
            stats.timestamps_invalid += 1
            continue

        email = str(row.get("customer_email", "")).strip().lower()
        resolved = BOOL_CANON.get(str(row.get("resolved", "")).strip().lower())

        # Content-based dedup: same body + category + day, regardless of ticket_id.
        key = (body[:200], cat, ts[:10])
        if key in seen:
            stats.duplicates_removed += 1
            continue
        seen.add(key)

        out.append(
            {
                "ticket_id": str(row.get("ticket_id", "")).strip(),
                "created_at": ts,
                "category": cat,
                "priority": prio,
                "body": body,
                "customer_email_domain": email.split("@")[-1] if "@" in email else None,
                "resolved": resolved,
            }
        )

    stats.total_out = len(out)
    stats.per_field_nulls = null_counts
    return out, stats

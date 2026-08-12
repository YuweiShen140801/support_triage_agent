"""
Pipeline entry point: raw CSV -> cleaned JSONL + data-quality report.

Run:  python -m pipeline.run
Exits non-zero if a blocking data-quality expectation fails (CI-friendly).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

from pipeline.clean import clean_rows
from pipeline.validate import validate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(ROOT, "data", "raw", "tickets_raw.csv")
OUT_DIR = os.path.join(ROOT, "data", "processed")


def main() -> int:
    if not os.path.exists(RAW_PATH):
        print(f"Raw data not found at {RAW_PATH}. Run: python scripts/generate_raw_data.py")
        return 1

    t0 = time.perf_counter()
    with open(RAW_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    cleaned, stats = clean_rows(rows)
    report = validate(cleaned)
    elapsed = time.perf_counter() - t0

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "tickets_clean.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in cleaned:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    full_report = {
        "cleaning_stats": stats.as_dict(),
        "validation": report,
        "elapsed_seconds": round(elapsed, 3),
        "rows_per_second": round(len(rows) / elapsed, 1) if elapsed else None,
    }
    report_path = os.path.join(OUT_DIR, "data_quality_report.json")
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2)

    s = stats
    print(f"Ingested {s.total_in} raw rows -> {s.total_out} clean rows "
          f"({s.total_out / s.total_in:.1%} retained) in {elapsed:.2f}s")
    print(f"  duplicates removed      : {s.duplicates_removed}")
    print(f"  dropped (missing/invalid): {s.dropped_missing_required + s.timestamps_invalid}")
    print(f"  HTML stripped           : {s.html_stripped}")
    print(f"  mojibake repaired       : {s.mojibake_fixed}")
    print(f"  signatures removed      : {s.signatures_removed}")
    print(f"  rows with PII redacted  : {s.pii_redacted} ({s.pii_spans_redacted} spans)")
    print(f"  category labels normed  : {s.category_normalized}")
    print(f"\nData quality: {report['passed']}/{report['total']} expectations passed")
    for r in report["expectations"]:
        mark = "PASS" if r["passed"] else ("FAIL" if r["blocking"] else "WARN")
        print(f"  [{mark}] {r['name']}: {r['detail']}")

    print(f"\nWrote {out_path}\nWrote {report_path}")
    return 1 if report["blocking_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())

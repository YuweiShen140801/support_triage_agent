"""
Retrieval evaluation + ranking ablation.

Runs FULLY OFFLINE with no API key: retrieval quality does not depend on the
LLM, so these numbers are reproducible by anyone who clones the repo. This is
deliberate — it is the part of the system whose performance can be stated
honestly without qualification.

Metrics: Precision@k, Recall@k, MRR, and mean latency, computed over the
labelled set in labeled_set.json, for three ranking modes (bm25 / vector /
hybrid) so the fusion choice is justified by measurement rather than asserted.

Run: python -m eval.run_retrieval_eval
"""
from __future__ import annotations

import json
import os
import statistics
import time

from rag.retriever import HybridRetriever

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB_DIR = os.path.join(ROOT, "data", "knowledge_base")
LABELS = os.path.join(ROOT, "eval", "labeled_set.json")
OUT = os.path.join(ROOT, "eval", "retrieval_report.json")


def build_retriever(alpha: float = 0.7) -> HybridRetriever:
    r = HybridRetriever(alpha=alpha)
    for fn in sorted(os.listdir(KB_DIR)):
        p = os.path.join(KB_DIR, fn)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                r.add_document(f.read(), source=fn)
    return r


def evaluate(retriever: HybridRetriever, cases: list[dict], mode: str, k: int = 3) -> dict:
    precisions, recalls, rr, lat = [], [], [], []
    scored_cases = 0

    for c in cases:
        gold = set(c["relevant_chunks"])
        t0 = time.perf_counter()
        hits = retriever.retrieve(c["ticket"], top_k=k, mode=mode)
        lat.append((time.perf_counter() - t0) * 1000)
        got = [h.chunk_id for h in hits]

        if not gold:
            continue  # no-gold cases don't contribute to P/R
        scored_cases += 1
        tp = len(gold & set(got))
        precisions.append(tp / len(got) if got else 0.0)
        recalls.append(tp / len(gold))
        rank = next((i + 1 for i, cid in enumerate(got) if cid in gold), None)
        rr.append(1.0 / rank if rank else 0.0)

    return {
        "mode": mode,
        "k": k,
        "scored_cases": scored_cases,
        f"precision@{k}": round(statistics.mean(precisions), 4) if precisions else 0.0,
        f"recall@{k}": round(statistics.mean(recalls), 4) if recalls else 0.0,
        "mrr": round(statistics.mean(rr), 4) if rr else 0.0,
        "hit_rate": round(sum(1 for x in rr if x > 0) / len(rr), 4) if rr else 0.0,
        "mean_latency_ms": round(statistics.mean(lat), 3),
        "p95_latency_ms": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 3),
    }


def main() -> None:
    with open(LABELS) as f:
        cases = json.load(f)["cases"]

    retriever = build_retriever()
    results = [evaluate(retriever, cases, m, k=3) for m in ("bm25", "vector", "hybrid")]

    alpha_sweep = []
    for a in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0):
        r = build_retriever(alpha=a)
        res = evaluate(r, cases, "hybrid", k=3)
        alpha_sweep.append({"alpha": a, "precision@3": res["precision@3"],
                            "recall@3": res["recall@3"], "mrr": res["mrr"]})

    k_sweep = [evaluate(retriever, cases, "hybrid", k=k) for k in (1, 3, 5)]

    report = {
        "corpus": {"documents": len(set(retriever.sources)), "chunks": len(retriever.chunks)},
        "labelled_cases": len(cases),
        "mode_comparison": results,
        "alpha_sweep": alpha_sweep,
        "k_sweep": k_sweep,
    }
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Corpus: {report['corpus']['documents']} docs, {report['corpus']['chunks']} chunks")
    print(f"Labelled cases: {len(cases)} ({results[0]['scored_cases']} with gold chunks)\n")
    print(f"{'mode':<8} {'P@3':>7} {'R@3':>7} {'MRR':>7} {'hit':>7} {'ms':>8}")
    for r in results:
        print(f"{r['mode']:<8} {r['precision@3']:>7.3f} {r['recall@3']:>7.3f} "
              f"{r['mrr']:>7.3f} {r['hit_rate']:>7.3f} {r['mean_latency_ms']:>8.3f}")
    print("\nalpha sweep (BM25 weight):")
    for a in alpha_sweep:
        print(f"  alpha={a['alpha']:<4} P@3={a['precision@3']:.3f} "
              f"R@3={a['recall@3']:.3f} MRR={a['mrr']:.3f}")
    print("\nk sweep (hybrid):")
    for r in k_sweep:
        print(f"  k={r['k']}  P@{r['k']}={r[f'precision@{r['k']}']:.3f} "
              f"R@{r['k']}={r[f'recall@{r['k']}']:.3f} MRR={r['mrr']:.3f}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()

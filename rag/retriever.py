"""
Hybrid retriever: BM25 lexical scoring fused with hashing-embedding cosine.

Why hybrid rather than pure vector: with a non-semantic embedding (see
rag/embeddings.py), BM25 is the stronger signal for keyword-heavy support
queries, while the vector component helps when phrasing differs. The fusion
weight `alpha` is exposed so the ablation harness can measure BM25-only,
vector-only, and hybrid on the same labelled set instead of asserting that
hybrid is better.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rag.chunking import chunk_markdown
from rag.embeddings import embed, tokenize


@dataclass
class Hit:
    text: str
    source: str
    chunk_id: str
    score: float
    bm25: float = 0.0
    vector: float = 0.0


class HybridRetriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75, alpha: float = 1.0) -> None:
        """alpha = weight on BM25; (1 - alpha) = weight on vector similarity.

        DEFAULT IS 1.0 (BM25-only) BECAUSE THAT IS WHAT MEASURED BEST.
        The alpha sweep in eval/run_retrieval_eval.py shows P@3 and MRR both
        decrease monotonically as vector weight increases on this corpus
        (alpha=1.0: P@3 0.407 / MRR 0.815; alpha=0.0: P@3 0.259 / MRR 0.667).
        That is the expected result given the embedding is lexical rather than
        semantic (see rag/embeddings.py) — it adds noise to a signal BM25
        already captures better. The fusion machinery is retained because
        swapping in a real semantic embedding model is expected to flip this,
        and the sweep can then be re-run to pick a new alpha empirically.
        """
        self.k1, self.b, self.alpha = k1, b, alpha
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self.chunk_ids: list[str] = []
        self._toks: list[list[str]] = []
        self._vecs: list[np.ndarray] = []
        self._df: dict[str, int] = {}
        self._avg_len: float = 0.0

    def add_document(self, text: str, source: str) -> None:
        for i, chunk in enumerate(chunk_markdown(text)):
            cid = f"{source}#{i}"
            self.chunks.append(chunk)
            self.sources.append(source)
            self.chunk_ids.append(cid)
            toks = tokenize(chunk)
            self._toks.append(toks)
            self._vecs.append(embed(chunk))
            for t in set(toks):
                self._df[t] = self._df.get(t, 0) + 1
        self._avg_len = sum(len(t) for t in self._toks) / len(self._toks) if self._toks else 0.0

    def _bm25(self, q_toks: list[str], idx: int) -> float:
        doc = self._toks[idx]
        if not doc:
            return 0.0
        n_docs, dl = len(self._toks), len(doc)
        score = 0.0
        for t in q_toks:
            df = self._df.get(t, 0)
            if df == 0:
                continue
            tf = doc.count(t)
            if tf == 0:
                continue
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + self.k1 * (1 - self.b + self.b * dl / (self._avg_len or 1))
            score += idf * (tf * (self.k1 + 1)) / denom
        return score

    def retrieve(self, query: str, top_k: int = 3, mode: str = "hybrid") -> list[Hit]:
        if not self.chunks:
            return []
        q_toks = tokenize(query)
        q_vec = embed(query)

        bm = np.array([self._bm25(q_toks, i) for i in range(len(self.chunks))], dtype=np.float32)
        vs = np.array([float(np.dot(q_vec, v)) for v in self._vecs], dtype=np.float32)

        bm_n = bm / bm.max() if bm.max() > 0 else bm
        vs_n = np.clip(vs, 0, None)
        vs_n = vs_n / vs_n.max() if vs_n.max() > 0 else vs_n

        if mode == "bm25":
            final = bm_n
        elif mode == "vector":
            final = vs_n
        else:
            final = self.alpha * bm_n + (1 - self.alpha) * vs_n

        order = np.argsort(-final)[:top_k]
        return [
            Hit(
                text=self.chunks[i],
                source=self.sources[i],
                chunk_id=self.chunk_ids[i],
                score=float(final[i]),
                bm25=float(bm_n[i]),
                vector=float(vs_n[i]),
            )
            for i in order
            if final[i] > 0
        ]

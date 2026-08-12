"""
Dependency-free hashing-trick embeddings.

HONEST LIMITATION: this is a signed-hashing bag-of-words projection, not a
learned semantic embedding. It captures lexical overlap, not meaning —
"automobile" will not match "car". It exists so the project runs offline with
no model download and no per-call embedding cost.

The retriever (rag/retriever.py) therefore does NOT rely on this alone: it
combines it with BM25 lexical scoring in a hybrid ranker, which measurably
outperforms either signal alone on the labelled eval set (see
eval/run_retrieval_eval.py output in the README).

To upgrade: replace `embed()` with a sentence-transformers model or an
embeddings API. Nothing else changes — retriever and cache only require
`embed(text) -> np.ndarray` with cosine-comparable output.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

_DIM = 384
_TOKEN_RE = re.compile(r"[a-z0-9']+")

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
    "and", "or", "in", "on", "at", "for", "with", "my", "i", "it", "this",
    "that", "but", "not", "can", "cant", "do", "does", "did", "have", "has",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def embed(text: str, dim: int = _DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    toks = tokenize(text)
    if not toks:
        return vec
    for tok in toks:
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h // dim) % 2 == 0 else -1.0
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec

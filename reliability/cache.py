"""
Two-tier LLM response cache.

Tier 1 (exact): SHA-256 of (model, system, messages). Free, zero false
positives, catches identical repeated calls — which are common in eval loops
and in agent retry paths.

Tier 2 (semantic): cosine similarity over the embedded prompt. Catches
paraphrases ("I was charged twice" vs "double charge on my card"). Semantic
caching trades correctness risk for cost: too low a threshold returns a
neighbouring answer to a different question. The default threshold is
deliberately conservative (0.95) and semantic tier is OFF by default; the
ablation harness measures what it actually buys before you turn it on.

Cost savings are recorded on every hit so the savings figure in the eval
report is measured, not assumed.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np

from rag.embeddings import embed


@dataclass
class CacheEntry:
    value: object
    created_at: float
    vector: np.ndarray | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    hits: int = 0


@dataclass
class CacheStats:
    lookups: int = 0
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    evictions: int = 0
    saved_input_tokens: int = 0
    saved_output_tokens: int = 0
    saved_usd: float = 0.0

    @property
    def hit_rate(self) -> float:
        return (self.exact_hits + self.semantic_hits) / self.lookups if self.lookups else 0.0

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["hit_rate"] = round(self.hit_rate, 4)
        d["saved_usd"] = round(self.saved_usd, 6)
        return d


class ResponseCache:
    def __init__(
        self,
        ttl_s: float = 3600.0,
        max_entries: int = 1000,
        semantic: bool = False,
        similarity_threshold: float = 0.95,
    ) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.semantic = semantic
        self.similarity_threshold = similarity_threshold
        self._store: dict[str, CacheEntry] = {}
        self.stats = CacheStats()

    @staticmethod
    def make_key(model: str, system: str, messages: list) -> str:
        payload = json.dumps(
            {"model": model, "system": system, "messages": _stringify(messages)},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def _expired(self, e: CacheEntry) -> bool:
        return (time.time() - e.created_at) > self.ttl_s

    def _evict_if_needed(self) -> None:
        if len(self._store) <= self.max_entries:
            return
        oldest = sorted(self._store.items(), key=lambda kv: kv[1].created_at)
        for k, _ in oldest[: len(self._store) - self.max_entries]:
            del self._store[k]
            self.stats.evictions += 1

    def get(self, key: str, semantic_text: str | None = None):
        self.stats.lookups += 1

        e = self._store.get(key)
        if e and not self._expired(e):
            e.hits += 1
            self.stats.exact_hits += 1
            self._record_saving(e)
            return e.value
        if e:
            del self._store[key]

        if self.semantic and semantic_text:
            q = embed(semantic_text)
            best, best_sim = None, 0.0
            for cand in self._store.values():
                if cand.vector is None or self._expired(cand):
                    continue
                sim = float(np.dot(q, cand.vector))
                if sim > best_sim:
                    best, best_sim = cand, sim
            if best is not None and best_sim >= self.similarity_threshold:
                best.hits += 1
                self.stats.semantic_hits += 1
                self._record_saving(best)
                return best.value

        self.stats.misses += 1
        return None

    def _record_saving(self, e: CacheEntry) -> None:
        from observability.cost import cost_usd
        self.stats.saved_input_tokens += e.input_tokens
        self.stats.saved_output_tokens += e.output_tokens
        self.stats.saved_usd += cost_usd("claude-sonnet-4-6", e.input_tokens, e.output_tokens)

    def set(
        self,
        key: str,
        value: object,
        semantic_text: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        self._store[key] = CacheEntry(
            value=value,
            created_at=time.time(),
            vector=embed(semantic_text) if (self.semantic and semantic_text) else None,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self._evict_if_needed()

    def clear(self) -> None:
        self._store.clear()


def _stringify(messages: list) -> list:
    out = []
    for m in messages:
        c = m.get("content")
        out.append({"role": m.get("role"), "content": c if isinstance(c, str) else repr(c)})
    return out

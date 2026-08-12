"""
Minimal metrics registry: counters + histograms, with a Prometheus text
exposition format exporter so this can be scraped without adding a
dependency. Percentiles are computed exactly over retained samples (bounded
window), which is fine at this scale and avoids the accuracy questions that
come with approximate sketches.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager


class Metrics:
    def __init__(self, max_samples: int = 5000) -> None:
        self._counters: dict[tuple[str, tuple], float] = {}
        self._hists: dict[tuple[str, tuple], list[float]] = {}
        self._max_samples = max_samples
        self._lock = threading.Lock()

    @staticmethod
    def _key(name: str, labels: dict | None) -> tuple[str, tuple]:
        return name, tuple(sorted((labels or {}).items()))

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        with self._lock:
            k = self._key(name, labels)
            self._counters[k] = self._counters.get(k, 0.0) + value

    def observe(self, name: str, value: float, **labels) -> None:
        with self._lock:
            k = self._key(name, labels)
            samples = self._hists.setdefault(k, [])
            samples.append(value)
            if len(samples) > self._max_samples:
                del samples[0 : len(samples) - self._max_samples]

    @contextmanager
    def timer(self, name: str, **labels):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, (time.perf_counter() - t0) * 1000.0, **labels)

    @staticmethod
    def _pct(sorted_vals: list[float], p: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = min(int(round(p / 100.0 * (len(sorted_vals) - 1))), len(sorted_vals) - 1)
        return sorted_vals[idx]

    def summary(self) -> dict:
        with self._lock:
            counters = {
                (n if not l else f"{n}{{{','.join(f'{k}={v}' for k, v in l)}}}"): v
                for (n, l), v in self._counters.items()
            }
            hists = {}
            for (n, l), vals in self._hists.items():
                key = n if not l else f"{n}{{{','.join(f'{k}={v}' for k, v in l)}}}"
                s = sorted(vals)
                hists[key] = {
                    "count": len(s),
                    "mean": round(sum(s) / len(s), 2) if s else 0.0,
                    "p50": round(self._pct(s, 50), 2),
                    "p95": round(self._pct(s, 95), 2),
                    "p99": round(self._pct(s, 99), 2),
                    "max": round(max(s), 2) if s else 0.0,
                }
        return {"counters": counters, "histograms_ms": hists}

    def to_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            for (n, l), v in self._counters.items():
                lbl = "" if not l else "{" + ",".join(f'{k}="{val}"' for k, val in l) + "}"
                lines.append(f"# TYPE {n} counter")
                lines.append(f"{n}{lbl} {v}")
            for (n, l), vals in self._hists.items():
                s = sorted(vals)
                base_lbls = list(l)
                lines.append(f"# TYPE {n} summary")
                for q in (0.5, 0.95, 0.99):
                    ql = base_lbls + [("quantile", str(q))]
                    lbl = "{" + ",".join(f'{k}="{val}"' for k, val in ql) + "}"
                    lines.append(f"{n}{lbl} {self._pct(s, q * 100):.3f}")
                lbl = "" if not l else "{" + ",".join(f'{k}="{val}"' for k, val in l) + "}"
                lines.append(f"{n}_sum{lbl} {sum(s):.3f}")
                lines.append(f"{n}_count{lbl} {len(s)}")
        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._hists.clear()


METRICS = Metrics()

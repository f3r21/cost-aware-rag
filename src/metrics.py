"""In-memory aggregate metrics. Sufficient for portfolio / single-instance demo.

Production swap: Prometheus client / OpenTelemetry counters + histograms.
"""

from __future__ import annotations

import threading
from collections import deque
from statistics import median
from typing import Any


class Metrics:
    def __init__(self, latency_window: int = 1000) -> None:
        self._lock = threading.Lock()
        self.total_queries = 0
        self.cache_hits = 0
        self.total_cost_usd = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.latency_ms: deque[float] = deque(maxlen=latency_window)

    def record(
        self,
        *,
        cost_usd: float,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cache_hit: bool,
    ) -> None:
        with self._lock:
            self.total_queries += 1
            if cache_hit:
                self.cache_hits += 1
            self.total_cost_usd += cost_usd
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.latency_ms.append(latency_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            samples = sorted(self.latency_ms)
            p50 = median(samples) if samples else 0.0
            p95 = samples[int(0.95 * (len(samples) - 1))] if samples else 0.0
            avg_cost = self.total_cost_usd / self.total_queries if self.total_queries else 0.0
            hit_rate = self.cache_hits / self.total_queries if self.total_queries else 0.0
            return {
                "total_queries": self.total_queries,
                "cache_hit_rate": round(hit_rate, 4),
                "total_cost_usd": round(self.total_cost_usd, 6),
                "avg_cost_usd": round(avg_cost, 6),
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "latency_ms_p50": round(p50, 1),
                "latency_ms_p95": round(p95, 1),
                "latency_window": len(samples),
            }


_metrics: Metrics | None = None


def get_metrics() -> Metrics:
    global _metrics
    if _metrics is None:
        _metrics = Metrics()
    return _metrics

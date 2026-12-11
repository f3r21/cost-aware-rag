import pytest

from src.metrics import Metrics, get_metrics


def _record(m: Metrics, latency_ms: float, *, cost: float = 0.0, cache_hit: bool = False) -> None:
    m.record(
        cost_usd=cost,
        input_tokens=100,
        output_tokens=50,
        latency_ms=latency_ms,
        cache_hit=cache_hit,
    )


def test_empty_snapshot_has_zeroes():
    snap = Metrics().snapshot()
    assert snap["total_queries"] == 0
    assert snap["cache_hit_rate"] == 0.0
    assert snap["avg_cost_usd"] == 0.0
    assert snap["latency_ms_p50"] == 0.0
    assert snap["latency_ms_p95"] == 0.0
    assert snap["latency_window"] == 0


def test_totals_hit_rate_and_average_cost():
    m = Metrics()
    _record(m, 100, cost=0.002)
    _record(m, 200, cost=0.004)
    _record(m, 5, cost=0.0, cache_hit=True)
    _record(m, 5, cost=0.0, cache_hit=True)
    snap = m.snapshot()
    assert snap["total_queries"] == 4
    assert snap["cache_hit_rate"] == 0.5
    assert snap["total_cost_usd"] == pytest.approx(0.006)
    assert snap["avg_cost_usd"] == pytest.approx(0.0015)
    assert snap["total_input_tokens"] == 400
    assert snap["total_output_tokens"] == 200


def test_latency_percentiles():
    m = Metrics()
    for latency in range(1, 101):  # 1..100 ms, inserted in order
        _record(m, float(latency))
    snap = m.snapshot()
    assert snap["latency_ms_p50"] == 50.5  # median of 1..100
    # p95 = sorted[int(0.95 * 99)] = sorted[94] = 95
    assert snap["latency_ms_p95"] == 95.0


def test_percentiles_ignore_insertion_order():
    m = Metrics()
    for latency in (300.0, 100.0, 200.0):
        _record(m, latency)
    assert m.snapshot()["latency_ms_p50"] == 200.0


def test_latency_window_keeps_only_recent_samples():
    m = Metrics(latency_window=3)
    for latency in (1000.0, 1000.0, 10.0, 20.0, 30.0):
        _record(m, latency)
    snap = m.snapshot()
    assert snap["latency_window"] == 3
    assert snap["latency_ms_p50"] == 20.0
    # Counters are not windowed.
    assert snap["total_queries"] == 5


def test_get_metrics_returns_singleton():
    assert get_metrics() is get_metrics()

"""LatencyStats (contract 4.14, [S3]): percentiles on known data and coordinated-omission
correction."""

from __future__ import annotations

import math

import pytest

from tinyh5.services.latency import BUCKET_MS, MAX_MS, LatencyStats


def test_empty() -> None:
    stats = LatencyStats()
    assert stats.count == 0
    assert stats.max_ms == 0.0
    assert stats.percentile(50) == 0.0
    assert stats.percentile(99) == 0.0


def test_percentiles_on_known_data() -> None:
    stats = LatencyStats()
    for i in range(1, 1001):  # 0.01 .. 10.00 ms
        stats.record(i / 100)
    assert stats.count == 1000
    assert stats.max_ms == pytest.approx(10.0)
    # bucket resolution is BUCKET_MS: a percentile is the upper bound of its bucket
    assert stats.percentile(50) == pytest.approx(5.0, abs=BUCKET_MS + 1e-9)
    assert stats.percentile(90) == pytest.approx(9.0, abs=BUCKET_MS + 1e-9)
    assert stats.percentile(99) == pytest.approx(9.9, abs=BUCKET_MS + 1e-9)
    assert stats.percentile(100) == pytest.approx(10.0)
    assert stats.percentile(0) <= stats.percentile(1) <= stats.percentile(50)


def test_percentile_never_exceeds_max() -> None:
    stats = LatencyStats()
    stats.record(0.234)
    assert stats.percentile(50) == pytest.approx(0.234)
    assert stats.percentile(99) == pytest.approx(0.234)


def test_negative_nan_and_overflow() -> None:
    stats = LatencyStats()
    stats.record(-5.0)
    stats.record(math.nan)
    stats.record(5000.0)
    assert stats.count == 3
    assert stats.max_ms == 5000.0
    assert stats.percentile(50) == 0.1  # the two zero samples are in bucket 0
    assert stats.percentile(100) == 5000.0  # overflow bucket reports the exact max


def test_reset() -> None:
    stats = LatencyStats()
    stats.record(3.0)
    stats.reset()
    assert stats.count == 0
    assert stats.max_ms == 0.0
    assert stats.percentile(99) == 0.0


def test_corrected_histogram_after_injected_stall() -> None:
    """A 250 ms lateness at a 5 ms interval in a 2.5 s window of clean ticks: p99* >= 200 ms
    while the raw p99 stays low [S3]."""
    interval = 5.0
    raw = LatencyStats()
    corrected = LatencyStats()
    for i in range(500):
        late = 250.0 if i == 250 else 0.2
        raw.record(late)
        corrected.record_corrected(late, interval)
    assert raw.percentile(99) < 1.0
    assert corrected.percentile(99) >= 200.0
    assert raw.max_ms == corrected.max_ms == 250.0
    # the 49 hidden ticks were added: 245, 240, ..., 5
    assert corrected.count == raw.count + 49


def test_corrected_equals_raw_when_clean() -> None:
    raw = LatencyStats()
    corrected = LatencyStats()
    for i in range(500):
        late = (i % 7) * 0.5  # always below the 5 ms interval
        raw.record(late)
        corrected.record_corrected(late, 5.0)
    assert corrected.count == raw.count
    for p in (50, 90, 99, 100):
        assert corrected.percentile(p) == raw.percentile(p)


def test_corrected_huge_stall_is_bounded_and_fast() -> None:
    stats = LatencyStats()
    stats.record_corrected(1_000_000.0, 0.1)  # a 1000 s stall at 0.1 ms: capped samples
    assert 1 < stats.count <= 1_000_001
    assert stats.max_ms == 1_000_000.0
    stats.record_corrected(2 * MAX_MS, 5.0)
    assert stats.percentile(100) == 1_000_000.0


def test_corrected_ignores_bad_interval() -> None:
    stats = LatencyStats()
    stats.record_corrected(100.0, 0.0)
    stats.record_corrected(100.0, -1.0)
    stats.record_corrected(math.inf, 5.0)
    assert stats.count == 3

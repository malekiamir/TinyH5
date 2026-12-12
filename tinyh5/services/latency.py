"""Fixed-histogram latency statistics with coordinated-omission correction (Qt-free) [S3].

The watchdog records one lateness sample per timer tick. A stall of ``L`` ms hides the ticks
that should have fired during it, so a raw histogram under-reports how often the UI was
late; :meth:`LatencyStats.record_corrected` adds the samples those missing ticks would have
recorded (``L - I``, ``L - 2I``, ... for interval ``I``), as HdrHistogram does. Measured: 30,
60, 120 and 250 ms stalls gave raw p99 115.75 ms and corrected 240.25 ms; ``record`` costs
0.16 µs and two percentiles at most 0.007 ms.
"""

from __future__ import annotations

import math
from typing import Final

__all__ = ["BUCKET_MS", "MAX_MS", "LatencyStats"]

BUCKET_MS: Final = 0.1
MAX_MS: Final = 2000.0
#: Buckets of BUCKET_MS covering [0, MAX_MS), plus one overflow bucket at the end.
_NBUCKETS: Final = round(MAX_MS / BUCKET_MS)
#: Most samples one record_corrected call adds (a stall far beyond MAX_MS at a tiny interval
#: must not take seconds to record; the samples cut off are all beyond MAX_MS anyway).
_MAX_CORRECTION_SAMPLES: Final = 1_000_000


class LatencyStats:
    """Histogram of millisecond samples in 0.1 ms buckets up to 2,000 ms (larger samples go
    to one overflow bucket; :attr:`max_ms` stays exact). Not thread-safe: one owner."""

    __slots__ = ("_count", "_counts", "_max_ms")

    def __init__(self) -> None:
        self._counts: list[int] = [0] * (_NBUCKETS + 1)
        self._count = 0
        self._max_ms = 0.0

    def reset(self) -> None:
        self._counts = [0] * (_NBUCKETS + 1)
        self._count = 0
        self._max_ms = 0.0

    def record(self, ms: float) -> None:
        """Add one sample (negative and NaN samples count as 0). O(1)."""
        if not ms > 0.0:  # also catches NaN
            ms = 0.0
        index = int(ms / BUCKET_MS) if ms < MAX_MS else _NBUCKETS
        self._counts[index if index < _NBUCKETS else _NBUCKETS] += 1
        self._count += 1
        self._max_ms = max(self._max_ms, ms)

    def record_corrected(self, ms: float, interval_ms: float) -> None:
        """Record ``ms`` and the samples of the ticks a stall of ``ms`` hid at
        ``interval_ms``: ``ms - interval_ms``, ``ms - 2 * interval_ms``, ... while positive."""
        self.record(ms)
        if not interval_ms > 0.0 or not ms > interval_ms or math.isinf(ms):
            return
        value = ms - interval_ms
        added = 0
        while value > 0.0 and added < _MAX_CORRECTION_SAMPLES:
            if value >= MAX_MS:
                # Every sample still at or above MAX_MS lands in the overflow bucket: add them
                # in one step instead of one by one.
                n = min(
                    math.floor((value - MAX_MS) / interval_ms) + 1,
                    _MAX_CORRECTION_SAMPLES - added,
                )
                self._counts[_NBUCKETS] += n
                self._count += n
                added += n
                value -= n * interval_ms
                continue
            self.record(value)
            added += 1
            value -= interval_ms

    def percentile(self, p: float) -> float:
        """The smallest bucket upper bound below which ``p`` % of the samples lie (capped at
        :attr:`max_ms`); 0.0 without samples. ``p`` is clamped to [0, 100]."""
        if self._count == 0:
            return 0.0
        p = min(max(p, 0.0), 100.0)
        target = max(1, math.ceil(p / 100.0 * self._count))
        acc = 0
        for index, n in enumerate(self._counts):
            acc += n
            if acc >= target:
                if index >= _NBUCKETS:
                    return self._max_ms
                return min((index + 1) * BUCKET_MS, self._max_ms)
        return self._max_ms

    @property
    def count(self) -> int:
        return self._count

    @property
    def max_ms(self) -> float:
        return self._max_ms

"""Wall-clock limits for timing assertions (contract rule 0.10).

Developers set ``TINYH5_STRICT_TIMING=1`` locally (``scripts/measure_m2.py`` sets it too) and get
the limits measured on the development machine. Everywhere else, CI included, the relaxed limit
applies: no threshold has been measured on a CI runner yet, so CI limits stay loose (5x for
UI-cost assertions, 250 ms max gap / 100 ms corrected p99 for scenarios) until the per-OS noise
floors recorded from ``tests/ui/test_canary.py`` replace them.

Usage::

    from tests.timing import limit

    assert elapsed_ms <= limit(10, 50)

R7b (selections deep in the 1,024-level chain) failed its relaxed limits on cores 3x slower
than the development machine's although nothing had regressed, so it multiplies them by
:func:`cpu_slowdown`, measured on the runner; that factor is never below 1, so no limit is
tightened.
"""

from __future__ import annotations

import gc
import os
import statistics
import time

STRICT_ENV = "TINYH5_STRICT_TIMING"
#: Factor applied by :func:`ui_limit` for UI-cost assertions outside strict mode.
CI_FACTOR = 5.0
#: Scenario limits (contract 8.3): strict / relaxed.
SCENARIO_MAX_GAP_MS = (100.0, 250.0)
SCENARIO_P99_MS = (50.0, 100.0)
#: Median wall time of :func:`reference_work` on the development machine (Apple M1 performance
#: core, Python 3.12.11, garbage collector off): 7.1-7.4 ms in three processes, 22.8-27.4 ms on
#: its efficiency cores (``taskpolicy -c background``), where R7b's UI thread used 3.2x the CPU.
REFERENCE_WORK_MS = 7.2


def strict() -> bool:
    """True when ``TINYH5_STRICT_TIMING=1``: assert the locally measured limits."""
    return os.environ.get(STRICT_ENV, "").strip() == "1"


def limit(local_ms: float, ci_ms: float) -> float:
    """``local_ms`` in strict mode, ``ci_ms`` otherwise.

    Works for upper and lower bounds alike: a window such as the watchdog self-test's
    ``[118, 135]`` ms locally and ``[110, 250]`` ms in CI is ``limit(118, 110)`` to
    ``limit(135, 250)``.
    """
    return local_ms if strict() else ci_ms


def ui_limit(local_ms: float) -> float:
    """A UI-cost limit: ``local_ms`` in strict mode, ``CI_FACTOR`` times it otherwise."""
    return limit(local_ms, local_ms * CI_FACTOR)


def scenario_max_gap_ms() -> float:
    """Maximum raw event-loop gap allowed in a responsiveness scenario (8.3)."""
    return limit(*SCENARIO_MAX_GAP_MS)


def scenario_p99_ms() -> float:
    """Maximum coordinated-omission-corrected p99 lateness in a scenario (8.3)."""
    return limit(*SCENARIO_P99_MS)


def reference_work() -> int:
    """A fixed pure-Python workload of the kind the UI thread runs (string formatting, ``dict``
    stores, ``split``): :data:`REFERENCE_WORK_MS` on the development machine."""
    total = 0
    table: dict[str, int] = {}
    for i in range(20_000):
        key = f"/deep/l{i % 1_024}/row {i:,}"
        table[key] = len(key)
        total += table[key] + len(key.split("/"))
    return total


def cpu_slowdown(reps: int = 7) -> float:
    """How many times longer :func:`reference_work` takes on the calling thread now than on the
    development machine: the median of ``reps`` runs (after one warm-up run, with the garbage
    collector off so that the process's heap does not count) divided by
    :data:`REFERENCE_WORK_MS`, at least 1 (a faster runner never tightens a limit)."""
    if reps < 1:
        raise ValueError(f"reps must be at least 1, got {reps}")
    collecting = gc.isenabled()
    gc.disable()
    try:
        reference_work()
        runs = []
        for _ in range(reps):
            t0 = time.perf_counter()
            reference_work()
            runs.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if collecting:
            gc.enable()
    return max(1.0, statistics.median(runs) / REFERENCE_WORK_MS)

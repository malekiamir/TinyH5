"""Event-loop responsiveness watchdog (UI thread) [S1][S2][S3][S5].

A repeating ``Qt.TimerType.PreciseTimer`` heartbeat on the UI thread. Each tick measures the
raw gap since the previous tick; its *lateness* is ``gap - interval``.

* Percentiles use lateness: ``raw.record(late)`` and, for coordinated-omission correction,
  ``corrected.record_corrected(late, interval)`` (a stall of ``L`` ms hides the ticks that
  should have fired during it; the correction adds the samples those ticks would have recorded,
  as HdrHistogram does [S3]).
* ``max_gap_ms`` keeps the largest raw gap. Lateness under-reports a stall by up to one
  interval (measured: -0.9 to -10.0 ms for 60-250 ms stalls at 10 ms [S2]), so every stall
  pass/fail check uses ``max_gap_ms``.
* A **stall** is a tick-to-tick gap of at least ``stall_ms``. Its ``duration_ms`` is that raw
  gap, and its ``tasks`` are the labels of the I/O jobs whose ``TaskTrace`` overlaps
  ``[previous tick, this tick]`` (``io.trace()`` plus the running ``io.busy()``), followed by
  the UI work that overlaps it: each source given to :meth:`EventLoopWatchdog.add_ui_trace`
  (the data grid's ``PaintTrace``: paints and tile applications, M3 4.7 [TS5]; the plot panel's
  ``PaintTrace``: frames as ``"plot"``, export renders as ``"plot export"``, M4 4.5.6; the image
  panel's ``PaintTrace``: canvas frames as ``"image"``, PNG export renders as ``"image export"``,
  M5a 4.5 #6-#7) contributes one label per part, ``"UI cells 31.2 ms"``, ``"UI plot 44.0 ms"``,
  ``"UI image 12.5 ms"`` or ``"UI cells 3× 31.2 ms"`` (the summed durations of that part's
  overlapping entries). GIL-held stalls cannot be
  attributed by stack sampling [S5][G1]; the I/O and paint traces can (the grid probe's stalls
  had UI-side causes only).

App: 10 ms interval, started only while the debug overlay is shown or ``TINYH5_WATCHDOG=1``
(0.11-0.14 % CPU but 100 wakeups per second [S1]). Tests: 5 ms (error at most 5 ms [S2]).
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from tinyh5.services.latency import LatencyStats
from tinyh5.services.requests import TaskTrace
from tinyh5.ui.theme import log_override_error

__all__ = [
    "APP_INTERVAL_MS",
    "MAX_STALLS",
    "MAX_STALL_TASKS",
    "TEST_INTERVAL_MS",
    "WATCHDOG_ENV",
    "EventLoopWatchdog",
    "Stall",
    "TraceSource",
    "UiTraceSource",
    "WatchdogReport",
    "env_enabled",
]

log = logging.getLogger(__name__)

#: Heartbeat interval of the shipped app (contract 4.20).
APP_INTERVAL_MS: Final = 10
#: Heartbeat interval of responsiveness tests (error at most 5 ms [S2]).
TEST_INTERVAL_MS: Final = 5
#: Environment variable that keeps the watchdog running in the app (``1``).
WATCHDOG_ENV: Final = "TINYH5_WATCHDOG"
#: Most recent stalls kept for the report (older ones are only counted).
MAX_STALLS: Final = 1_000
#: Distinct task labels kept per stall.
MAX_STALL_TASKS: Final = 8
#: At most one log line per this many seconds (a stall storm must not flood the log).
_LOG_INTERVAL_S: Final = 1.0


#: A UI trace: ``(part, started_ns, duration_ms)`` entries on the ``time.perf_counter_ns()``
#: clock, oldest first (``GridController.paint_trace.entries``, ``PlotPanel.paint_trace.entries``,
#: ``ImagePanel.paint_trace.entries``).
type UiTraceSource = Callable[[], Sequence[tuple[str, int, float]]]


def env_enabled() -> bool:
    """True when ``TINYH5_WATCHDOG=1``: the app runs the watchdog without the overlay."""
    return os.environ.get(WATCHDOG_ENV, "").strip() == "1"


class TraceSource(Protocol):
    """What the watchdog reads from :class:`tinyh5.services.io_service.IoService` (any thread)."""

    def trace(self) -> list[TaskTrace]: ...
    def busy(self) -> TaskTrace | None: ...


@dataclass(frozen=True, slots=True)
class Stall:
    """One tick-to-tick gap of at least ``stall_ms``.

    ``at_ns`` is the ``time.perf_counter_ns()`` of the late tick (the clock ``TaskTrace`` uses);
    ``duration_ms`` the raw gap; ``tasks`` the labels of overlapping I/O traces, in order."""

    at_ns: int
    duration_ms: float
    tasks: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WatchdogReport:
    ticks: int
    interval_ms: int
    p50_ms: float  # lateness percentiles (raw)
    p99_ms: float
    p99_corrected_ms: float  # coordinated-omission corrected
    max_ms: float  # largest lateness
    max_gap_ms: float  # largest raw tick-to-tick gap (stall pass/fail uses this)
    stalls: tuple[Stall, ...]


def _overlapping_labels(source: TraceSource, start_ns: int, end_ns: int) -> tuple[str, ...]:
    """Labels of traces overlapping ``[start_ns, end_ns]``, oldest first, deduplicated."""
    busy = source.busy()
    # Completed traces are appended when they end, so their t_end_ns never decreases: walk back
    # from the newest and stop at the first one that ended before the window.
    found: list[str] = []
    for trace in reversed(source.trace()):
        if trace.t_end_ns and trace.t_end_ns < start_ns:
            break
        if trace.t_start_ns <= end_ns:
            found.append(trace.label or "(unlabelled job)")
    found.reverse()
    if busy is not None and busy.t_start_ns <= end_ns:
        found.append(busy.label or "(unlabelled job)")
    labels: list[str] = []
    for label in found:
        if label not in labels:
            labels.append(label)
            if len(labels) >= MAX_STALL_TASKS:
                break
    return tuple(labels)


def _overlapping_ui(
    entries: Sequence[tuple[str, int, float]], start_ns: int, end_ns: int
) -> list[str]:
    """One label per part of the UI trace entries overlapping ``[start_ns, end_ns]``, in the
    order of each part's first overlapping entry: ``"UI {part} {ms} ms"``, with ``"{n}× "``
    before the summed duration when the part has several."""
    parts: dict[str, list[float]] = {}
    for part, started_ns, duration_ms in entries:
        ended_ns = started_ns + int(duration_ms * 1_000_000)
        if started_ns <= end_ns and ended_ns >= start_ns:
            parts.setdefault(part, []).append(duration_ms)
    labels: list[str] = []
    for part, durations in parts.items():
        count = f"{len(durations)}× " if len(durations) > 1 else ""
        labels.append(f"UI {part} {count}{sum(durations):.1f} ms")
    return labels


class EventLoopWatchdog(QObject):
    """Heartbeat on the UI thread. ``updated`` is emitted at most every ``publish_ms``.

    Thread: UI (construction, every method, the signal). ``io`` is read on the UI thread only
    when a stall is recorded (``trace()`` copies the ring under its lock)."""

    updated = Signal()

    def __init__(
        self,
        interval_ms: int = APP_INTERVAL_MS,
        stall_ms: float = 50.0,
        publish_ms: int = 250,
        io: TraceSource | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        if int(interval_ms) < 1:
            raise ValueError(f"interval_ms must be at least 1, got {interval_ms!r}")
        self._interval_ms = int(interval_ms)
        self._stall_ms = float(stall_ms)
        self._publish_ns = max(0, int(publish_ms)) * 1_000_000
        self._io = io
        self._ui_traces: list[UiTraceSource] = []
        self._raw = LatencyStats()
        self._corrected = LatencyStats()
        self._stalls: deque[Stall] = deque(maxlen=MAX_STALLS)
        self._stall_count = 0
        self._ticks = 0
        self._max_gap_ms = 0.0
        self._last_ns = time.perf_counter_ns()
        self._last_publish_ns = self._last_ns
        self._last_log = float("-inf")
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(self._interval_ms)
        self._timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        """Start a fresh measurement window (clears the statistics, like :meth:`reset`)."""
        self.reset()
        self._timer.start()

    def stop(self) -> None:
        """Stop ticking; the statistics stay readable."""
        self._timer.stop()

    def reset(self) -> None:
        """Clear every statistic; the next tick measures from now."""
        self._raw.reset()
        self._corrected.reset()
        self._stalls.clear()
        self._stall_count = 0
        self._ticks = 0
        self._max_gap_ms = 0.0
        self._last_ns = time.perf_counter_ns()
        self._last_publish_ns = self._last_ns

    def add_ui_trace(self, source: UiTraceSource) -> None:
        """Attribute stalls to the UI work ``source()`` lists as well (M3 4.7 [TS5]): the
        entries of a ``PaintTrace`` overlapping a stall join its ``tasks`` after the I/O
        labels. Read on the UI thread only when a stall is recorded. Adding a source twice
        keeps one; a source that raises is dropped (logged once as a warning)."""
        if source not in self._ui_traces:
            self._ui_traces.append(source)

    def remove_ui_trace(self, source: UiTraceSource) -> None:
        """Stop reading ``source`` (a released grid, plot or image panel); unknown sources are
        ignored."""
        if source in self._ui_traces:
            self._ui_traces.remove(source)

    @property
    def running(self) -> bool:
        return self._timer.isActive()

    @property
    def interval_ms(self) -> int:
        return self._interval_ms

    @property
    def stall_ms(self) -> float:
        return self._stall_ms

    @property
    def stall_count(self) -> int:
        """Stalls since the last reset, including those dropped from the kept list."""
        return self._stall_count

    def last_stall(self) -> Stall | None:
        return self._stalls[-1] if self._stalls else None

    def report(self) -> WatchdogReport:
        return WatchdogReport(
            ticks=self._ticks,
            interval_ms=self._interval_ms,
            p50_ms=self._raw.percentile(50.0),
            p99_ms=self._raw.percentile(99.0),
            p99_corrected_ms=self._corrected.percentile(99.0),
            max_ms=self._raw.max_ms,
            max_gap_ms=self._max_gap_ms,
            stalls=tuple(self._stalls),
        )

    # ------------------------------------------------------------------ measurement
    def _tick(self) -> None:
        try:
            now = time.perf_counter_ns()
            previous = self._last_ns
            self._last_ns = now
            gap_ms = (now - previous) / 1e6
            late = gap_ms - self._interval_ms
            self._ticks += 1
            self._raw.record(late)
            self._corrected.record_corrected(late, self._interval_ms)
            self._max_gap_ms = max(self._max_gap_ms, gap_ms)
            if gap_ms >= self._stall_ms:
                self._record_stall(previous, now, gap_ms)
            if now - self._last_publish_ns >= self._publish_ns:
                self._last_publish_ns = now
                self.updated.emit()
        except Exception:
            log_override_error(self, "_tick")

    def _record_stall(self, start_ns: int, end_ns: int, gap_ms: float) -> None:
        tasks: tuple[str, ...] = ()
        if self._io is not None:
            try:
                tasks = _overlapping_labels(self._io, start_ns, end_ns)
            except Exception:
                log_override_error(self, "_record_stall")
        if self._ui_traces:
            tasks = self._with_ui_labels(tasks, start_ns, end_ns)
        stall = Stall(at_ns=end_ns, duration_ms=gap_ms, tasks=tasks)
        self._stalls.append(stall)
        self._stall_count += 1
        now = time.monotonic()
        if now - self._last_log >= _LOG_INTERVAL_S:
            self._last_log = now
            log.info(
                "UI event loop stalled %.1f ms%s",
                gap_ms,
                f" during: {', '.join(tasks)}" if tasks else "",
            )

    def _with_ui_labels(
        self, tasks: tuple[str, ...], start_ns: int, end_ns: int
    ) -> tuple[str, ...]:
        """``tasks`` followed by the labels of the UI traces overlapping the stall."""
        labels = list(tasks)
        for source in list(self._ui_traces):
            try:
                entries = source()
            except Exception:
                log.warning("a UI trace failed; it is no longer read", exc_info=True)
                self.remove_ui_trace(source)
                continue
            for label in _overlapping_ui(entries, start_ns, end_ns):
                if len(labels) >= MAX_STALL_TASKS:
                    return tuple(labels)
                if label not in labels:
                    labels.append(label)
        return tuple(labels)

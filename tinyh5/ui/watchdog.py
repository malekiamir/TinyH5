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
  overlapping entries; ``IoService.delivery_trace`` as a source gives the UI thread's
  deliveries of I/O results, ``"UI I/O results 3× 21.0 ms"``). At most
  :data:`MAX_STALL_TASKS` I/O labels and as many UI labels are kept, so a burst of short jobs
  never hides the UI work. GIL-held stalls cannot be attributed by stack sampling [S5][G1]; the
  I/O and paint traces can (the grid probe's stalls had UI-side causes only).
* **Diagnostics** (``diagnostics=True``, the responsiveness tests): a stall's tasks start with
  what held the whole interpreter. Python's garbage-collector passes that overlap it, read
  from ``gc.callbacks`` while the watchdog runs (a pass holds the GIL, so every Python thread
  waits), one label per generation and thread, ``"GC gen2 120.3 ms (412 collected)"`` or
  ``"GC gen0 14× 6.1 ms (0 collected; tinyh5-io)"`` for a thread other than the UI thread;
  then the I/O thread's share of the stall, ``"I/O busy 140.2 ms (812 jobs; longest 0.9 ms;
  one running)"`` (the jobs' time inside the stall, the longest job's whole duration, and
  whether a job was still running at its end) or ``"I/O idle"``.

App: 10 ms interval, started only while the debug overlay is shown or ``TINYH5_WATCHDOG=1``
(0.11-0.14 % CPU but 100 wakeups per second [S1]). Tests: 5 ms (error at most 5 ms [S2]).
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
import weakref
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
    "GC_TRACE_CAPACITY",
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
#: Distinct I/O task labels kept per stall, and as many UI labels.
MAX_STALL_TASKS: Final = 8
#: Garbage-collector passes kept for attribution (a busy burst runs hundreds per second).
GC_TRACE_CAPACITY: Final = 2_048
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
    ``duration_ms`` the raw gap; ``tasks`` the labels of what overlapped it, in order: with
    diagnostics the garbage collector's passes and the I/O thread's share, then the I/O
    traces, then the UI traces (see the module docstring)."""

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


def _overlapping_traces(
    source: TraceSource, start_ns: int, end_ns: int
) -> tuple[list[TaskTrace], TaskTrace | None]:
    """The completed traces overlapping ``[start_ns, end_ns]``, oldest first, and the running
    job when it started before ``end_ns``."""
    busy = source.busy()
    # Completed traces are appended when they end, so their t_end_ns never decreases: walk back
    # from the newest and stop at the first one that ended before the window.
    found: list[TaskTrace] = []
    for trace in reversed(source.trace()):
        if trace.t_end_ns and trace.t_end_ns < start_ns:
            break
        if trace.t_start_ns <= end_ns:
            found.append(trace)
    found.reverse()
    return found, busy if busy is not None and busy.t_start_ns <= end_ns else None


def _overlapping_labels(traces: Sequence[TaskTrace], running: TaskTrace | None) -> list[str]:
    """Labels of ``traces`` and then of the ``running`` job, deduplicated, at most
    :data:`MAX_STALL_TASKS`."""
    labels: list[str] = []
    for trace in [*traces, *([running] if running is not None else [])]:
        label = trace.label or "(unlabelled job)"
        if label not in labels:
            labels.append(label)
            if len(labels) >= MAX_STALL_TASKS:
                break
    return labels


def _io_summary(
    traces: Sequence[TaskTrace], running: TaskTrace | None, start_ns: int, end_ns: int
) -> str:
    """The I/O thread's share of ``[start_ns, end_ns]`` (diagnostics): the time its jobs ran
    inside it, how many, the longest one's whole duration and whether one was running at its
    end; ``"I/O idle"`` when none overlapped."""
    spans = [(t.t_start_ns, t.t_end_ns) for t in traces]
    if running is not None:
        spans.append((running.t_start_ns, end_ns))
    if not spans:
        return "I/O idle"
    inside_ns = sum(max(0, min(end, end_ns) - max(begin, start_ns)) for begin, end in spans)
    longest_ms = max(end - begin for begin, end in spans) / 1e6
    jobs = f"{len(spans):,} job{'s' if len(spans) != 1 else ''}"
    tail = "; one running" if running is not None else ""
    return f"I/O busy {inside_ns / 1e6:.1f} ms ({jobs}; longest {longest_ms:.1f} ms{tail})"


#: A garbage-collector pass: ``(generation, started_ns, ended_ns, collected, thread)``, the
#: thread's name or ``""`` for the UI thread.
type _GcPass = tuple[int, int, int, int, str]


class _GcTrace:
    """Python's garbage-collector passes, appended by a ``gc.callbacks`` entry. Callbacks run on
    the thread that collects, holding the GIL; passes never overlap (the collector is not
    re-entered), so one start time is enough. A plain object: ``gc.callbacks`` never holds the
    watchdog. The thread is named when the pass ends (a short-lived thread is gone by the time
    the stall is recorded)."""

    def __init__(self, ui_thread: int) -> None:
        self.passes: deque[_GcPass] = deque(maxlen=GC_TRACE_CAPACITY)
        self._ui_thread = ui_thread
        self._started_ns = 0

    def __call__(self, phase: str, info: dict[str, int]) -> None:
        now = time.perf_counter_ns()
        if phase == "start":
            self._started_ns = now
            return
        started, self._started_ns = self._started_ns, 0
        if started:
            ui = threading.get_ident() == self._ui_thread
            thread = "" if ui else threading.current_thread().name
            self.passes.append((info["generation"], started, now, info["collected"], thread))

    def install(self) -> None:
        if self not in gc.callbacks:
            gc.callbacks.append(self)

    def uninstall(self) -> None:
        while self in gc.callbacks:
            gc.callbacks.remove(self)


def _gc_labels(passes: Sequence[_GcPass], start_ns: int, end_ns: int) -> list[str]:
    """One label per generation and thread of the passes overlapping ``[start_ns, end_ns]``,
    the longest total first: ``"GC gen2 120.3 ms (412 collected)"``, with ``"{n}× "`` before
    the summed duration of several and the thread's name when it is not the UI thread."""
    groups: dict[tuple[int, str], list[tuple[int, int]]] = {}
    for generation, started, ended, collected, thread in passes:
        if started <= end_ns and ended >= start_ns:
            groups.setdefault((generation, thread), []).append((ended - started, collected))
    labels: list[tuple[int, str]] = []
    for (generation, thread), found in groups.items():
        total_ns = sum(ns for ns, _ in found)
        count = f"{len(found)}× " if len(found) > 1 else ""
        where = f"; {thread}" if thread else ""
        detail = f"{sum(n for _, n in found):,} collected{where}"
        text = f"GC gen{generation} {count}{total_ns / 1e6:.1f} ms ({detail})"
        labels.append((-total_ns, text))
    return [text for _, text in sorted(labels)]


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
    when a stall is recorded (``trace()`` copies the ring under its lock). With
    ``diagnostics`` a ``gc.callbacks`` entry records the collector's passes while the watchdog
    runs (:meth:`start` to :meth:`stop`; removed when the watchdog is collected)."""

    updated = Signal()

    def __init__(
        self,
        interval_ms: int = APP_INTERVAL_MS,
        stall_ms: float = 50.0,
        publish_ms: int = 250,
        io: TraceSource | None = None,
        parent: QObject | None = None,
        *,
        diagnostics: bool = False,
    ) -> None:
        super().__init__(parent)
        if int(interval_ms) < 1:
            raise ValueError(f"interval_ms must be at least 1, got {interval_ms!r}")
        self._interval_ms = int(interval_ms)
        self._stall_ms = float(stall_ms)
        self._publish_ns = max(0, int(publish_ms)) * 1_000_000
        self._io = io
        self._gc: _GcTrace | None = None
        if diagnostics:
            self._gc = _GcTrace(threading.get_ident())
            weakref.finalize(self, self._gc.uninstall)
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
        if self._gc is not None:
            self._gc.install()
        self._timer.start()

    def stop(self) -> None:
        """Stop ticking; the statistics stay readable."""
        self._timer.stop()
        if self._gc is not None:
            self._gc.uninstall()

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
    def diagnostics(self) -> bool:
        """Whether stalls name the garbage collector's passes and the I/O thread's share."""
        return self._gc is not None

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
        labels: list[str] = []
        if self._gc is not None:
            passes = list(self._gc.passes)
            labels += _gc_labels(passes, start_ns, end_ns)
        if self._io is not None:
            try:
                traces, running = _overlapping_traces(self._io, start_ns, end_ns)
                if self._gc is not None:
                    labels.append(_io_summary(traces, running, start_ns, end_ns))
                labels += _overlapping_labels(traces, running)
            except Exception:
                log_override_error(self, "_record_stall")
        tasks = tuple(labels)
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
        """``tasks`` followed by the labels of the UI traces overlapping the stall, at most
        :data:`MAX_STALL_TASKS` of them."""
        labels = list(tasks)
        added = 0
        for source in list(self._ui_traces):
            try:
                entries = source()
            except Exception:
                log.warning("a UI trace failed; it is no longer read", exc_info=True)
                self.remove_ui_trace(source)
                continue
            for label in _overlapping_ui(entries, start_ns, end_ns):
                if added >= MAX_STALL_TASKS:
                    return tuple(labels)
                if label not in labels:
                    labels.append(label)
                    added += 1
        return tuple(labels)

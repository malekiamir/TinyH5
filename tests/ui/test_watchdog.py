"""Event-loop watchdog self-test and the debug overlay (contract 4.20, 8.2); Milestone 3 (4.7,
8.4 [TS5]): stalls attributed to the data grid's ``PaintTrace`` entries as well as I/O traces
(``add_ui_trace``), and the overlay's grid paint line (last and p95 paint times). Milestone 4
(4.5.6): the plot panel's ``PaintTrace`` beside the grid's, so stalls read "UI plot … ms", and
the overlay's plot paint line (``DebugOverlay.set_plot_trace``; export renders are not frames).
Milestone 5a (4.5 #6-#7, 8.2): the image panel's ``PaintTrace`` beside them, so stalls read
"UI image … ms", and the overlay's "Image paint" line before the plot's
(``DebugOverlay.set_image_trace``; the canvas's PNG export renders are not frames).

The self-test busy-waits 120 ms inside a slot (the stall it must see); ``qtbot.wait`` is used
only as the watchdog's measuring window (8 General). Limits come from ``tests/timing.py``:
``[118, 135]`` ms with ``TINYH5_STRICT_TIMING=1``, ``[110, 250]`` ms otherwise.
"""

from __future__ import annotations

import gc
import itertools
import logging
import re
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QMainWindow, QWidget
from pytestqt.qtbot import QtBot

from tests.fakes.worker import FakeWorker
from tests.timing import limit
from tests.ui.conftest import IconsTheme
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.io_service import IoService
from tinyh5.services.requests import CancelToken, Priority, TaskTrace
from tinyh5.ui import watchdog as watchdog_module
from tinyh5.ui.debug_overlay import (
    IMAGE_NOT_PAINTS,
    NOT_PAINTS,
    PLOT_NOT_PAINTS,
    REFRESH_MS,
    DebugOverlay,
    paint_summary,
)
from tinyh5.ui.grid.controller import PaintTrace
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.watchdog import (
    APP_INTERVAL_MS,
    MAX_STALL_TASKS,
    TEST_INTERVAL_MS,
    EventLoopWatchdog,
    Stall,
    WatchdogReport,
    env_enabled,
)

pytestmark = pytest.mark.gui

BUSY_MS = 120.0
CTRL_SHIFT = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier


def _busy(ms: float) -> None:
    """Hold the UI thread for ``ms`` (a deliberate stall; not used to synchronise)."""
    end = time.perf_counter() + ms / 1000.0
    while time.perf_counter() < end:
        pass


def _busy_job(_ctx: object, _token: CancelToken) -> None:
    _busy(BUSY_MS)


def _quick_job(_ctx: object, _token: CancelToken) -> int:
    return 1


class FakeTraceSource:
    """``trace()`` / ``busy()`` like IoService, with traces the test injects."""

    def __init__(self) -> None:
        self.traces: list[TaskTrace] = []
        self.running: TaskTrace | None = None
        self.pending = 0

    def trace(self) -> list[TaskTrace]:
        return list(self.traces)

    def busy(self) -> TaskTrace | None:
        return self.running

    def pending_count(self) -> int:
        return self.pending


@pytest.fixture
def manual_io() -> Iterator[IoService]:
    io = IoService(object, mode="manual")  # type: ignore[arg-type]  # jobs ignore the context
    try:
        yield io
    finally:
        io.close()


def _running(wd: EventLoopWatchdog) -> bool:
    return wd.running


def _describe(report: WatchdogReport) -> str:
    stalls = ", ".join(f"{s.duration_ms:.1f} ms {s.tasks}" for s in report.stalls)
    return (
        f"ticks {report.ticks}, p50 {report.p50_ms:.2f}, p99 {report.p99_ms:.2f}, "
        f"p99* {report.p99_corrected_ms:.2f}, max {report.max_ms:.2f}, "
        f"max gap {report.max_gap_ms:.2f} ms; stalls: [{stalls}]"
    )


def _measure_busy_slot(qtbot: QtBot, wd: EventLoopWatchdog, slot: Any) -> WatchdogReport:
    wd.start()
    qtbot.wait(100)  # warm-up inside the measuring window
    wd.reset()
    QTimer.singleShot(0, slot)
    qtbot.wait(200)
    wd.stop()
    return wd.report()


# ---------------------------------------------------------------------------------------------
# watchdog
# ---------------------------------------------------------------------------------------------
def test_constants_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert APP_INTERVAL_MS == 10
    assert TEST_INTERVAL_MS == 5
    monkeypatch.delenv(watchdog_module.WATCHDOG_ENV, raising=False)
    assert not env_enabled()
    monkeypatch.setenv(watchdog_module.WATCHDOG_ENV, "1")
    assert env_enabled()
    monkeypatch.setenv(watchdog_module.WATCHDOG_ENV, "0")
    assert not env_enabled()
    with pytest.raises(ValueError, match="interval_ms"):
        EventLoopWatchdog(interval_ms=0)


def test_timer_is_precise_and_idle_report_is_consistent(qtbot: QtBot) -> None:
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS)
    assert wd._timer.timerType() == Qt.TimerType.PreciseTimer
    assert not _running(wd)
    wd.start()
    assert _running(wd)
    qtbot.wait(300)
    wd.stop()
    assert not _running(wd)
    report = wd.report()
    ticks = report.ticks
    assert report.interval_ms == TEST_INTERVAL_MS
    assert 10 <= ticks <= 300 / TEST_INTERVAL_MS + 5, _describe(report)
    assert 0.0 <= report.p50_ms <= report.p99_ms <= report.p99_corrected_ms + 1e-9
    assert report.p99_ms <= report.max_ms + 1e-9
    # a gap is lateness + interval, so the largest gap is never below the largest lateness
    assert report.max_gap_ms >= report.max_ms + TEST_INTERVAL_MS - 1e-6
    qtbot.wait(50)
    assert wd.report().ticks == ticks  # stopped: no more ticks


def test_self_test_one_stall_from_a_120_ms_busy_slot(qtbot: QtBot, manual_io: IoService) -> None:
    """Contract 8.2: a 120 ms busy slot at 5 ms gives exactly one stall with max_gap_ms in
    [118, 135] (strict) / [110, 250] (CI), attributed to the overlapping I/O trace."""
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0, io=manual_io)

    def slot() -> None:
        manual_io.submit(
            Priority.VISIBLE, ("test", 0), _busy_job, lambda _o: None, label="busy job 120 ms"
        )
        assert manual_io.run_pending() == 1

    report = _measure_busy_slot(qtbot, wd, slot)
    detail = _describe(report)
    assert len(report.stalls) == 1, detail
    assert wd.stall_count == 1
    assert limit(118, 110) <= report.max_gap_ms <= limit(135, 250), detail
    stall = report.stalls[0]
    assert stall.duration_ms == pytest.approx(report.max_gap_ms)
    assert stall.tasks == ("busy job 120 ms",), detail
    assert wd.last_stall() == stall
    # lateness under-reports the gap by one interval; the corrected p99 sees the stall
    assert report.max_ms == pytest.approx(report.max_gap_ms - TEST_INTERVAL_MS, abs=1e-6)
    assert report.p99_corrected_ms >= report.p99_ms


def test_stall_attribution_uses_injected_traces(qtbot: QtBot) -> None:
    source = FakeTraceSource()
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0, io=source)

    def slot() -> None:
        t0 = time.perf_counter_ns()
        source.traces.append(  # ended long before the stall: not attributed
            TaskTrace("old job", ("tree", 1), Priority.PREFETCH, t0 - 10**10, t0 - 9 * 10**9)
        )
        source.running = TaskTrace("count /wide", ("tree", 1), Priority.METADATA, t0, 0)
        _busy(BUSY_MS)
        source.traces.append(
            TaskTrace("injected page", ("tree", 1), Priority.PREFETCH, t0, time.perf_counter_ns())
        )

    report = _measure_busy_slot(qtbot, wd, slot)
    assert len(report.stalls) == 1, _describe(report)
    assert report.stalls[0].tasks == ("injected page", "count /wide")


def test_stall_without_io_has_no_tasks_and_short_gaps_are_not_stalls(qtbot: QtBot) -> None:
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0)
    report = _measure_busy_slot(qtbot, wd, lambda: _busy(BUSY_MS))
    assert len(report.stalls) == 1, _describe(report)
    assert report.stalls[0].tasks == ()
    assert isinstance(report.stalls[0], Stall)
    # a 20 ms hold is a gap below stall_ms: counted in the percentiles, not as a stall
    report = _measure_busy_slot(qtbot, wd, lambda: _busy(20.0))
    assert report.stalls == (), _describe(report)
    assert report.max_gap_ms >= 20.0


def test_stalls_are_attributed_to_overlapping_paint_traces(qtbot: QtBot) -> None:
    """M3 4.7 [TS5]: the grid's PaintTrace entries that overlap a stall join its tasks after
    the I/O labels, one label per part with the summed duration and the count; entries that
    ended before the stall are not attributed."""
    source = FakeTraceSource()
    trace = PaintTrace()
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0, io=source)
    wd.add_ui_trace(trace.entries)
    wd.add_ui_trace(trace.entries)  # once is enough

    def slot() -> None:
        t0 = time.perf_counter_ns()
        trace.record("index", t0 - 10**10, 1.0)  # long before the stall
        trace.record("cells", t0, 60.0)
        trace.record("header", t0 + 30_000_000, 2.0)
        trace.record("cells", t0 + 61_000_000, 55.0)
        source.traces.append(
            TaskTrace("injected page", ("tree", 1), Priority.PREFETCH, t0, t0 + 1_000_000)
        )
        _busy(BUSY_MS)

    report = _measure_busy_slot(qtbot, wd, slot)
    assert len(report.stalls) == 1, _describe(report)
    assert report.stalls[0].tasks == (
        "injected page",
        "UI cells 2× 115.0 ms",
        "UI header 2.0 ms",
    )
    wd.remove_ui_trace(trace.entries)
    wd.remove_ui_trace(trace.entries)  # unknown now: ignored
    report = _measure_busy_slot(qtbot, wd, lambda: _busy(BUSY_MS))
    assert all(not t.startswith("UI ") for s in report.stalls for t in s.tasks), _describe(report)


def test_stalls_are_attributed_to_the_plots_paint_trace_beside_the_grids(qtbot: QtBot) -> None:
    """M4 4.5.6: the window registers the plot panel's PaintTrace next to the grid's; a stall
    during a plot frame reads "UI plot … ms" (an export render "UI plot export … ms"), after
    the grid's labels; removing the plot's source leaves the grid's."""
    grid = PaintTrace()
    plot = PaintTrace()
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0)
    wd.add_ui_trace(grid.entries)
    wd.add_ui_trace(plot.entries)

    def slot() -> None:
        t0 = time.perf_counter_ns()
        plot.record("plot", t0 - 10**10, 30.0)  # an old frame: not attributed
        grid.record("cells", t0, 4.0)
        plot.record("plot", t0, 61.0)
        plot.record("plot", t0 + 62_000_000, 52.5)
        plot.record("plot export", t0 + 1_000_000, 9.0)
        _busy(BUSY_MS)

    report = _measure_busy_slot(qtbot, wd, slot)
    # the busy slot's stall; a loaded machine can add a stall of its own, which no trace
    # entry overlaps (no tasks): seen once at load 10.8 in the wave-3b gate's flakiness runs
    attributed = [s for s in report.stalls if s.tasks]
    assert len(attributed) == 1, _describe(report)
    assert attributed[0].tasks == (
        "UI cells 4.0 ms",
        "UI plot 2× 113.5 ms",
        "UI plot export 9.0 ms",
    )
    wd.remove_ui_trace(plot.entries)

    def grid_only() -> None:
        t0 = time.perf_counter_ns()
        grid.record("header", t0, 2.0)
        plot.record("plot", t0, 70.0)  # no longer read
        _busy(BUSY_MS)

    report = _measure_busy_slot(qtbot, wd, grid_only)
    attributed = [s for s in report.stalls if s.tasks]
    assert len(attributed) == 1, _describe(report)
    assert attributed[0].tasks == ("UI header 2.0 ms",)


def test_ui_trace_labels_are_capped_and_a_failing_source_is_dropped(
    qtbot: QtBot, caplog: pytest.LogCaptureFixture
) -> None:
    trace = PaintTrace()
    calls: list[int] = []

    def broken() -> list[tuple[str, int, float]]:
        calls.append(1)
        raise RuntimeError("the grid is gone")

    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0)
    wd.add_ui_trace(broken)
    wd.add_ui_trace(trace.entries)

    def slot() -> None:
        t0 = time.perf_counter_ns()
        for i in range(MAX_STALL_TASKS + 4):
            trace.record(f"part{i}", t0, 1.0)
        _busy(BUSY_MS)

    with caplog.at_level(logging.WARNING, logger="tinyh5.ui.watchdog"):
        report = _measure_busy_slot(qtbot, wd, slot)
    assert len(report.stalls) == 1, _describe(report)
    tasks = report.stalls[0].tasks
    assert tasks == tuple(f"UI part{i} 1.0 ms" for i in range(MAX_STALL_TASKS))
    assert [r.getMessage() for r in caplog.records] == ["a UI trace failed; it is no longer read"]
    _measure_busy_slot(qtbot, wd, lambda: _busy(BUSY_MS))
    assert calls == [1]  # dropped after its failure


# ---------------------------------------------------------------------------------------------
# diagnostics: the garbage collector, the I/O thread's share, deliveries of I/O results
# ---------------------------------------------------------------------------------------------
GC_LABEL = re.compile(r"GC gen(\d) (?:(\d+)× )?(\d+\.\d) ms \(([\d,]+) collected(?:; (.+))?\)")
IO_SHARE = re.compile(
    r"I/O idle|I/O busy (\d+\.\d) ms \(([\d,]+) jobs?; longest (\d+\.\d) ms(; one running)?\)"
)


def _cycles(n: int) -> None:
    """Leave ``n`` reference cycles for the garbage collector."""
    for _ in range(n):
        cycle: list[object] = []
        cycle.append(cycle)


def _gc_passes(tasks: tuple[str, ...]) -> dict[tuple[int, str], tuple[float, int]]:
    """The GC labels at the head of ``tasks`` by (generation, thread; "" for the UI thread):
    (summed ms, collected). Every GC label precedes every other label."""
    found: dict[tuple[int, str], tuple[float, int]] = {}
    for task in tasks:
        match = GC_LABEL.fullmatch(task)
        if match is None:
            break
        found[int(match[1]), match[5] or ""] = (float(match[3]), int(match[4].replace(",", "")))
    assert not any(GC_LABEL.fullmatch(t) for t in tasks[len(found) :]), tasks
    return found


def test_diagnostics_lead_a_stall_with_the_garbage_collectors_passes(qtbot: QtBot) -> None:
    """With ``diagnostics`` the collector's passes inside a stall lead its tasks, one label per
    generation and thread: "GC gen2 … ms (… collected)" on the UI thread, the thread's name
    otherwise. The ``gc.callbacks`` entry exists only while the watchdog runs; a watchdog
    without diagnostics adds none (its tasks never name the collector)."""
    before = list(gc.callbacks)
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0, diagnostics=True)
    plain = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0)
    assert (wd.diagnostics, plain.diagnostics) == (True, False)
    added: list[int] = []

    def other_thread() -> None:
        _cycles(7)
        gc.collect(1)

    def slot() -> None:
        added.append(len([cb for cb in gc.callbacks if cb not in before]))
        _cycles(50)
        gc.collect()
        worker = threading.Thread(target=other_thread, name="gc-probe")
        worker.start()
        worker.join()
        _busy(BUSY_MS)

    plain.start()
    report = _measure_busy_slot(qtbot, wd, slot)
    plain.stop()
    assert added == [1]  # the diagnostic watchdog's, not the plain one's
    assert gc.callbacks == before
    attributed = [s for s in report.stalls if s.tasks]
    assert len(attributed) == 1, _describe(report)
    passes = _gc_passes(attributed[0].tasks)
    assert len(passes) == len(attributed[0].tasks)  # no I/O source, no UI trace
    full_ms, full_collected = passes[2, ""]
    assert full_collected >= 50
    # inside the stall it is attributed to (a full pass over a whole test session's heap took
    # 191 ms on CI's macOS runner, longer than BUSY_MS)
    assert 0.0 < full_ms <= attributed[0].duration_ms, _describe(report)
    assert passes[1, "gc-probe"][1] >= 7
    assert all(not GC_LABEL.fullmatch(t) for s in plain.report().stalls for t in s.tasks)


def test_diagnostics_give_the_io_threads_share_and_ui_labels_survive_a_burst(
    qtbot: QtBot,
) -> None:
    """After the GC labels comes the I/O thread's share of the stall: the time its jobs ran
    inside it, how many, the longest job's whole duration and whether one was still running.
    A burst of short jobs keeps MAX_STALL_TASKS I/O labels and still the UI labels after them
    (R5 on CI listed 8 job labels and nothing else)."""
    source = FakeTraceSource()
    trace = PaintTrace()
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0, io=source, diagnostics=True)
    wd.add_ui_trace(trace.entries)
    burst = MAX_STALL_TASKS + 4
    view = ("burst", 0)

    def slot() -> None:
        t0 = time.perf_counter_ns()
        source.traces.append(  # ended long before the stall: not attributed
            TaskTrace("old job", view, Priority.PREFETCH, t0 - 10**10, t0 - 9 * 10**9)
        )
        for i in range(burst):
            start = t0 + i * 1_000_000
            source.traces.append(
                TaskTrace(f"burst {i}", view, Priority.PREFETCH, start, start + 1_000_000)
            )
        source.running = TaskTrace("long job", view, Priority.METADATA, t0 - 30_000_000, 0)
        trace.record("cells", t0, 60.0)
        _busy(BUSY_MS)

    report = _measure_busy_slot(qtbot, wd, slot)
    attributed = [s for s in report.stalls if "UI cells 60.0 ms" in s.tasks]
    assert len(attributed) == 1, _describe(report)
    tasks = attributed[0].tasks[len(_gc_passes(attributed[0].tasks)) :]
    share = IO_SHARE.fullmatch(tasks[0])
    assert share is not None, tasks
    assert int(share[2]) == burst + 1
    assert float(share[1]) >= burst + BUSY_MS - 1  # the burst plus the running job's part
    assert float(share[3]) >= 30 + BUSY_MS - 1  # the running job, from its start
    assert share[4] == "; one running"
    assert tasks[1:] == (*(f"burst {i}" for i in range(MAX_STALL_TASKS)), "UI cells 60.0 ms")

    idle = EventLoopWatchdog(
        interval_ms=TEST_INTERVAL_MS, stall_ms=50.0, io=FakeTraceSource(), diagnostics=True
    )
    report = _measure_busy_slot(qtbot, idle, lambda: _busy(BUSY_MS))
    assert len(report.stalls) == 1, _describe(report)
    tasks = report.stalls[0].tasks
    assert tasks[len(_gc_passes(tasks)) :] == ("I/O idle",)


def test_a_stall_while_delivering_io_results_reads_ui_io_results(qtbot: QtBot) -> None:
    """``IoService.delivery_trace`` as a UI trace source (as the responsiveness rig adds it): a
    result callback that holds the UI thread for 120 ms is a stall of "UI I/O results … ms",
    after the I/O thread's share."""
    svc = IoService(object)  # type: ignore[arg-type]  # the job ignores the context
    try:
        wd = EventLoopWatchdog(
            interval_ms=TEST_INTERVAL_MS, stall_ms=50.0, io=svc, diagnostics=True
        )
        wd.add_ui_trace(svc.delivery_trace)
        done: list[int] = []

        def slow(_out: object) -> None:
            _busy(BUSY_MS)
            done.append(1)

        wd.start()
        qtbot.wait(100)  # warm-up inside the measuring window
        wd.reset()
        svc.submit(Priority.VISIBLE, ("test", 0), _quick_job, slow, label="quick job")
        qtbot.waitUntil(lambda: bool(done), timeout=5_000)
        qtbot.wait(50)
        wd.stop()
        report = wd.report()
    finally:
        assert svc.close()
    delivering = re.compile(r"UI I/O results (?:\d+× )?(\d+\.\d) ms")
    attributed = [s for s in report.stalls if any(delivering.fullmatch(t) for t in s.tasks)]
    assert len(attributed) == 1, _describe(report)
    tasks = attributed[0].tasks[len(_gc_passes(attributed[0].tasks)) :]
    assert IO_SHARE.fullmatch(tasks[0]), tasks
    label = next(m for t in tasks if (m := delivering.fullmatch(t)))
    assert float(label[1]) >= BUSY_MS - 1
    assert tasks.index(label[0]) > 0


def test_reset_clears_everything(qtbot: QtBot) -> None:
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0)
    _measure_busy_slot(qtbot, wd, lambda: _busy(80.0))
    assert wd.report().ticks > 0
    wd.reset()
    report = wd.report()
    assert report.ticks == 0
    assert report.max_gap_ms == 0.0
    assert report.stalls == ()
    assert wd.stall_count == 0
    assert wd.last_stall() is None


def test_updated_is_emitted_at_most_every_publish_ms(qtbot: QtBot) -> None:
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, publish_ms=50)
    emitted: list[float] = []
    wd.updated.connect(lambda: emitted.append(time.perf_counter()))
    wd.start()
    qtbot.wait(400)
    wd.stop()
    assert 1 <= len(emitted) <= 400 // 50 + 1
    gaps = [b - a for a, b in itertools.pairwise(emitted)]
    assert all(g >= 0.049 for g in gaps), gaps


# ---------------------------------------------------------------------------------------------
# debug overlay
# ---------------------------------------------------------------------------------------------
def _max_gap_in(text: str) -> float:
    match = re.search(r"max gap ([\d,]+\.\d) ms", text)
    assert match is not None, text
    return float(match.group(1).replace(",", ""))


def test_overlay_toggles_with_ctrl_shift_d_and_shows_the_max_gap(
    qtbot: QtBot, icons_theme: IconsTheme, manual_io: IoService
) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    central = QWidget()
    window.setCentralWidget(central)
    window.resize(900, 600)
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0, io=manual_io)
    worker = FakeWorker(state="ready")
    budget = MemoryBudget(256 * MiB)
    lease = budget.reserve(DECODED_STRINGS, 3 * MiB)
    overlay = DebugOverlay(
        central, wd, theme=icons_theme.theme, io=manual_io, worker=worker, budget=budget
    )
    action = QAction("Debug Overlay", window)
    action.setShortcut(QKeySequence("Ctrl+Shift+D"))
    action.triggered.connect(overlay.toggle)
    window.addAction(action)
    window.show()
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)
    assert not overlay.is_active()
    assert not _running(wd)

    qtbot.keyClick(window, Qt.Key.Key_D, CTRL_SHIFT)
    assert overlay.is_active()
    assert _running(wd), "showing the overlay starts the watchdog"
    assert overlay.parentWidget() is central
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert overlay.focusPolicy() == Qt.FocusPolicy.NoFocus

    QTimer.singleShot(0, lambda: _busy(BUSY_MS))
    qtbot.waitUntil(lambda: _max_gap_in(overlay.text()) >= 100.0, timeout=10_000)
    text = overlay.text()
    for part in ("ticks", "p50", "p99", "p99*", "max gap", "Stalls", "last", "I/O", "queued"):
        assert part in text, text
    assert "Worker     ready" in text
    assert "3.0 MB / 256 MB" in text
    assert overlay.accessibleDescription() == text
    # top-right of the central widget, inside it
    geo = overlay.geometry()
    assert geo.top() == Space.S1
    assert geo.right() == central.width() - Space.S1 - 1
    assert geo.left() >= 0

    worker.state = "unavailable"
    qtbot.waitUntil(lambda: "Worker     unavailable" in overlay.text(), timeout=5 * REFRESH_MS)

    qtbot.keyClick(window, Qt.Key.Key_D, CTRL_SHIFT)
    assert not overlay.is_active()
    assert not _running(wd), "hiding the overlay stops the watchdog it started"
    lease.release()


def test_overlay_follows_parent_resizes_and_keeps_an_external_watchdog(
    qtbot: QtBot, icons_theme: IconsTheme
) -> None:
    parent = QWidget()
    qtbot.addWidget(parent)
    parent.resize(700, 400)
    parent.show()
    source = FakeTraceSource()
    source.pending = 4
    source.running = TaskTrace(
        "page /wide", ("tree", 1), Priority.PREFETCH, time.perf_counter_ns(), 0
    )
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS)
    wd.start()  # e.g. TINYH5_WATCHDOG=1
    overlay = DebugOverlay(parent, wd, theme=icons_theme.theme, io=source)
    assert overlay.toggle() is True
    assert "4 queued · busy: page /wide" in overlay.text()
    assert "Worker     not connected" in overlay.text()
    assert "Budget     not connected" in overlay.text()
    parent.resize(1000, 400)
    qtbot.waitUntil(
        lambda: overlay.geometry().right() == parent.width() - Space.S1 - 1, timeout=5_000
    )
    assert overlay.toggle() is False
    assert _running(wd), "a watchdog the overlay did not start keeps running"
    wd.stop()


def test_overlay_paints_tooltip_colours(qtbot: QtBot, icons_theme: IconsTheme) -> None:
    parent = QWidget()
    qtbot.addWidget(parent)
    parent.resize(700, 400)
    parent.show()
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS)
    overlay = DebugOverlay(parent, wd, theme=icons_theme.theme)
    overlay.set_active(True)
    image = overlay.grab().toImage()
    tokens = icons_theme.theme.tokens
    center = image.pixelColor(image.width() // 2, Space.S1 // 2)
    assert center.name() == tokens.tooltip_bg
    colors = {
        image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())
    }
    assert tokens.tooltip_text in colors
    overlay.set_active(False)


def test_paint_summary_text() -> None:
    assert paint_summary([]) == "no paints yet"
    assert paint_summary([("tiles", 1, 3.0), ("open", 2, 40.0)]) == "no paints yet"
    assert paint_summary([("cells", 1, 2.25)]) == "last 2.2 ms (cells) · p95 2.2 ms · 1 paint"
    entries = [("cells", i, float(i)) for i in range(1, 101)]
    entries += [("tiles", 200, 500.0), ("header", 201, 0.5)]
    # nearest rank: the 96th smallest of 101 paints is 95.0 ms; tile applications are left out
    assert paint_summary(entries) == "last 0.5 ms (header) · p95 95.0 ms · 101 paints"


def test_overlay_shows_the_grids_paint_times(
    qtbot: QtBot, icons_theme: IconsTheme, caplog: pytest.LogCaptureFixture
) -> None:
    parent = QWidget()
    qtbot.addWidget(parent)
    parent.resize(700, 400)
    parent.show()
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS)
    overlay = DebugOverlay(parent, wd, theme=icons_theme.theme)
    overlay.set_active(True)
    assert overlay.text().splitlines()[-1] == "Grid paint not connected"
    trace = PaintTrace()
    overlay.set_paint_trace(trace.entries)  # an active overlay shows it at once
    assert overlay.text().splitlines()[-1] == "Grid paint no paints yet"
    trace.record("cells", time.perf_counter_ns(), 3.5)
    trace.record("tiles", time.perf_counter_ns(), 9.0)
    qtbot.waitUntil(lambda: "last 3.5 ms (cells)" in overlay.text(), timeout=5 * REFRESH_MS)
    line = overlay.text().splitlines()[-1]
    assert line == "Grid paint last 3.5 ms (cells) · p95 3.5 ms · 1 paint"
    assert overlay.accessibleDescription() == overlay.text()

    def broken() -> list[tuple[str, int, float]]:
        raise RuntimeError("the grid is gone")

    with caplog.at_level(logging.WARNING, logger="tinyh5.ui.debug_overlay"):
        overlay.set_paint_trace(broken)
    assert overlay.text().splitlines()[-1] == "Grid paint not connected"
    assert [r.getMessage() for r in caplog.records] == ["reading the grid's paint trace failed"]
    overlay.set_active(False)


def test_paint_summary_of_the_plots_frames() -> None:
    """The plot's trace holds frames ("plot") and export renders ("plot export"): only frames
    count; the grid's parts are left out by their own set only."""
    assert frozenset({"plot export"}) == PLOT_NOT_PAINTS
    assert NOT_PAINTS.isdisjoint(PLOT_NOT_PAINTS)
    entries = [("plot", i, float(i)) for i in range(1, 21)]
    entries.append(("plot export", 100, 900.0))
    assert (
        paint_summary(entries, not_paints=PLOT_NOT_PAINTS)
        == "last 20.0 ms (plot) · p95 19.0 ms · 20 paints"
    )
    assert paint_summary([("plot export", 1, 5.0)], not_paints=PLOT_NOT_PAINTS) == "no paints yet"
    # the default leaves the grid's opens and tile applications out, not the plot's exports
    assert paint_summary([("plot export", 1, 5.0)]).endswith("1 paint")


def test_overlay_shows_the_plots_paint_times_beside_the_grids(
    qtbot: QtBot, icons_theme: IconsTheme, caplog: pytest.LogCaptureFixture
) -> None:
    parent = QWidget()
    qtbot.addWidget(parent)
    parent.resize(800, 400)
    parent.show()
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS)
    grid = PaintTrace()
    plot = PaintTrace()
    overlay = DebugOverlay(parent, wd, theme=icons_theme.theme, paint_trace=grid.entries)
    overlay.set_active(True)
    assert overlay.text().splitlines()[-2:] == [
        "Plot paint not connected",
        "Grid paint no paints yet",
    ]
    overlay.set_plot_trace(plot.entries)  # the panel's trace exists before its view
    assert overlay.text().splitlines()[-2] == "Plot paint no paints yet"
    plot.record("plot", time.perf_counter_ns(), 12.25)
    plot.record("plot export", time.perf_counter_ns(), 140.0)
    grid.record("cells", time.perf_counter_ns(), 3.5)
    qtbot.waitUntil(lambda: "last 12.2 ms (plot)" in overlay.text(), timeout=5 * REFRESH_MS)
    assert overlay.text().splitlines()[-2:] == [
        "Plot paint last 12.2 ms (plot) · p95 12.2 ms · 1 paint",
        "Grid paint last 3.5 ms (cells) · p95 3.5 ms · 1 paint",
    ]
    assert overlay.accessibleDescription() == overlay.text()

    def broken() -> list[tuple[str, int, float]]:
        raise RuntimeError("the plot panel is gone")

    with caplog.at_level(logging.WARNING, logger="tinyh5.ui.debug_overlay"):
        overlay.set_plot_trace(broken)
    assert overlay.text().splitlines()[-2] == "Plot paint not connected"
    assert overlay.text().splitlines()[-1].startswith("Grid paint last 3.5 ms")
    assert [r.getMessage() for r in caplog.records] == ["reading the plot's paint trace failed"]
    overlay.set_plot_trace(plot.entries)
    overlay.set_plot_trace(None)  # the window released the panel
    assert overlay.text().splitlines()[-2] == "Plot paint not connected"
    overlay.set_active(False)
    overlay.set_plot_trace(plot.entries)  # a hidden overlay reads it on its next refresh
    overlay.set_active(True)
    assert overlay.text().splitlines()[-2].startswith("Plot paint last 12.2 ms (plot)")
    overlay.set_active(False)


# ---------------------------------------------------------------------------------------------
# Milestone 5a: the image's paint trace (4.5 #6-#7)
# ---------------------------------------------------------------------------------------------
def test_stalls_are_attributed_to_the_images_paint_trace(qtbot: QtBot) -> None:
    """M5a 4.5 #6: the window registers the image panel's PaintTrace next to the grid's and the
    plot's; a stall during an image frame reads "UI image … ms" (a PNG export's render "UI image
    export … ms"), after the labels of the sources added before it; removing it leaves the
    others."""
    grid = PaintTrace()
    plot = PaintTrace()
    image = PaintTrace()
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS, stall_ms=50.0)
    wd.add_ui_trace(grid.entries)
    wd.add_ui_trace(plot.entries)
    wd.add_ui_trace(image.entries)

    def slot() -> None:
        t0 = time.perf_counter_ns()
        image.record("image", t0 - 10**10, 30.0)  # an old frame: not attributed
        plot.record("plot", t0, 3.0)
        image.record("image", t0, 61.0)
        image.record("image", t0 + 62_000_000, 41.5)
        image.record("image export", t0 + 1_000_000, 70.0)
        _busy(BUSY_MS)

    report = _measure_busy_slot(qtbot, wd, slot)
    attributed = [s for s in report.stalls if s.tasks]  # a loaded machine may add an empty one
    assert len(attributed) == 1, _describe(report)
    assert attributed[0].tasks == (
        "UI plot 3.0 ms",
        "UI image 2× 102.5 ms",
        "UI image export 70.0 ms",
    )
    wd.remove_ui_trace(image.entries)

    def without_image() -> None:
        t0 = time.perf_counter_ns()
        grid.record("cells", t0, 2.0)
        image.record("image", t0, 70.0)  # no longer read
        _busy(BUSY_MS)

    report = _measure_busy_slot(qtbot, wd, without_image)
    attributed = [s for s in report.stalls if s.tasks]
    assert len(attributed) == 1, _describe(report)
    assert attributed[0].tasks == ("UI cells 2.0 ms",)


def test_paint_summary_of_the_images_frames() -> None:
    """The image canvas records frames as "image" and PNG export renders as "image export"
    (M5a 4.4.2): only frames count."""
    from tinyh5.ui.image.canvas import TRACE_EXPORT, TRACE_PART

    assert (TRACE_PART, TRACE_EXPORT) == ("image", "image export")
    assert frozenset({TRACE_EXPORT}) == IMAGE_NOT_PAINTS
    assert IMAGE_NOT_PAINTS.isdisjoint(NOT_PAINTS | PLOT_NOT_PAINTS)
    entries = [("image", i, float(i)) for i in range(1, 41)]
    entries.append(("image export", 100, 900.0))
    assert (
        paint_summary(entries, not_paints=IMAGE_NOT_PAINTS)
        == "last 40.0 ms (image) · p95 38.0 ms · 40 paints"
    )
    assert paint_summary([("image export", 1, 5.0)], not_paints=IMAGE_NOT_PAINTS) == (
        "no paints yet"
    )


def test_overlay_shows_the_images_paint_times_before_the_plots(
    qtbot: QtBot, icons_theme: IconsTheme, caplog: pytest.LogCaptureFixture
) -> None:
    """M5a 4.5 #7: an "Image paint …" line before "Plot paint …" (the grid's stays last), from
    ``set_image_trace`` or the constructor's ``image_trace``; a failing source is dropped with
    a warning, ``None`` disconnects it."""
    parent = QWidget()
    qtbot.addWidget(parent)
    parent.resize(800, 400)
    parent.show()
    wd = EventLoopWatchdog(interval_ms=TEST_INTERVAL_MS)
    grid = PaintTrace()
    plot = PaintTrace()
    image = PaintTrace()
    overlay = DebugOverlay(
        parent, wd, theme=icons_theme.theme, paint_trace=grid.entries, plot_trace=plot.entries
    )
    overlay.set_active(True)
    assert overlay.text().splitlines()[-3:] == [
        "Image paint not connected",
        "Plot paint no paints yet",
        "Grid paint no paints yet",
    ]
    overlay.set_image_trace(image.entries)  # an active overlay shows it at once
    assert overlay.text().splitlines()[-3] == "Image paint no paints yet"
    image.record("image", time.perf_counter_ns(), 9.75)
    image.record("image export", time.perf_counter_ns(), 260.0)
    plot.record("plot", time.perf_counter_ns(), 12.25)
    qtbot.waitUntil(lambda: "last 9.8 ms (image)" in overlay.text(), timeout=5 * REFRESH_MS)
    assert overlay.text().splitlines()[-3:] == [
        "Image paint last 9.8 ms (image) · p95 9.8 ms · 1 paint",
        "Plot paint last 12.2 ms (plot) · p95 12.2 ms · 1 paint",
        "Grid paint no paints yet",
    ]
    assert overlay.accessibleDescription() == overlay.text()

    def broken() -> list[tuple[str, int, float]]:
        raise RuntimeError("the image panel is gone")

    with caplog.at_level(logging.WARNING, logger="tinyh5.ui.debug_overlay"):
        overlay.set_image_trace(broken)
    assert overlay.text().splitlines()[-3] == "Image paint not connected"
    assert overlay.text().splitlines()[-2].startswith("Plot paint last 12.2 ms")
    assert [r.getMessage() for r in caplog.records] == ["reading the image's paint trace failed"]
    overlay.set_image_trace(image.entries)
    overlay.set_image_trace(None)  # the window released the panel
    assert overlay.text().splitlines()[-3] == "Image paint not connected"
    overlay.set_active(False)
    overlay.set_image_trace(image.entries)  # a hidden overlay reads it on its next refresh
    overlay.set_active(True)
    assert overlay.text().splitlines()[-3].startswith("Image paint last 9.8 ms (image)")
    overlay.set_active(False)
    wired = DebugOverlay(parent, wd, theme=icons_theme.theme, image_trace=image.entries)
    wired.set_active(True)
    assert "Image paint last 9.8 ms (image)" in wired.text()
    wired.set_active(False)

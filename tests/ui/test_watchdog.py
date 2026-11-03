"""Event-loop watchdog self-test and the debug overlay (contract 4.20, 8.2).

The self-test busy-waits 120 ms inside a slot (the stall it must see); ``qtbot.wait`` is used
only as the watchdog's measuring window (8 General). Limits come from ``tests/timing.py``:
``[118, 135]`` ms with ``TINYH5_STRICT_TIMING=1``, ``[110, 250]`` ms otherwise.
"""

from __future__ import annotations

import itertools
import re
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
from tinyh5.ui.debug_overlay import REFRESH_MS, DebugOverlay
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.watchdog import (
    APP_INTERVAL_MS,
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

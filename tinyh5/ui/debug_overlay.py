"""Debug overlay: live watchdog, I/O, worker and budget numbers (Ctrl+Shift+D / Cmd+Shift+D).

A child of the main window's central widget, kept at its top-right corner, transparent for
mouse events, painted in ``tooltip_bg`` / ``tooltip_text`` (12.62:1 light / 10.18:1 dark) in the
data font and refreshed at 4 Hz while shown: watchdog ticks, lateness p50 / p99 / p99*
(coordinated-omission corrected), max lateness and max raw gap, stall count with the last
stall's duration and attributed task, I/O queue depth and busy task, worker state, budget
used / total and (Milestone 3, 4.7 [TS5]) the data grid's paint times: the last paint of a grid
part and the 95th percentile over the paints its ``PaintTrace`` keeps (tile applications and
opens, which the trace also records, are not paints); Milestone 4 (4.5.6) adds the plot's frame
times beside them, from the plot panel's own ``PaintTrace`` (:meth:`DebugOverlay.set_plot_trace`;
an export's render, ``"plot export"``, is not a frame); Milestone 5a (4.5 #7) adds the image
canvas's frame times in an "Image paint" line before the plot's, from the image panel's
``PaintTrace`` (:meth:`DebugOverlay.set_image_trace`; the canvas records frames as ``"image"`` and
a PNG export's render as ``"image export"``, which is not a frame). Showing it starts the watchdog
if it is not running (the app runs the watchdog only while the overlay is shown or
``TINYH5_WATCHDOG=1``, 4.20); hiding it stops a watchdog it started. The ``view.debug_overlay``
action calls :meth:`DebugOverlay.toggle`. UI thread only.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Protocol

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

from tinyh5.core.budget import MemoryBudget
from tinyh5.core.util import fmt_bytes
from tinyh5.services.requests import TaskTrace
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.watchdog import EventLoopWatchdog, UiTraceSource

if TYPE_CHECKING:
    from tinyh5.services.ports import WorkerState

__all__ = [
    "IMAGE_NOT_PAINTS",
    "NOT_PAINTS",
    "PLOT_NOT_PAINTS",
    "REFRESH_MS",
    "DebugOverlay",
    "IoStatusSource",
    "WorkerStateSource",
    "paint_summary",
]

log = logging.getLogger(__name__)

#: Refresh period while shown (4 Hz).
REFRESH_MS: Final = 250
#: ``PaintTrace`` parts that are not paints (the controller's opens and tile applications).
NOT_PAINTS: Final = frozenset({"open", "tiles"})
#: Plot ``PaintTrace`` parts that are not frames on screen: an export's render into an image
#: (``PlotView`` records frames as ``"plot"``, exports as ``"plot export"``).
PLOT_NOT_PAINTS: Final = frozenset({"plot export"})
#: Image ``PaintTrace`` parts that are not frames on screen: a PNG export's render (``ImageCanvas``
#: records frames as ``"image"``, exports as ``"image export"``, M5a 4.4.2).
IMAGE_NOT_PAINTS: Final = frozenset({"image export"})


class IoStatusSource(Protocol):
    """What the overlay reads from :class:`tinyh5.services.io_service.IoService`."""

    def pending_count(self) -> int: ...
    def busy(self) -> TaskTrace | None: ...


class WorkerStateSource(Protocol):
    """What the overlay reads from a ``WorkerPort`` (``WorkerClient``)."""

    @property
    def state(self) -> WorkerState: ...


def _ms(value: float) -> str:
    return f"{value:,.1f}"


def paint_summary(
    entries: Sequence[tuple[str, int, float]], *, not_paints: frozenset[str] = NOT_PAINTS
) -> str:
    """The overlay's grid (or plot) line for ``PaintTrace`` entries ``(part, started_ns,
    duration_ms)``: ``"last 1.2 ms (cells) · p95 3.4 ms · 512 paints"`` (nearest-rank 95th
    percentile over the paints kept; parts in ``not_paints`` left out), or ``"no paints yet"``."""
    paints = [(part, ms) for part, _ns, ms in entries if part not in not_paints]
    if not paints:
        return "no paints yet"
    last_part, last_ms = paints[-1]
    durations = sorted(ms for _part, ms in paints)
    p95 = durations[max(0, math.ceil(0.95 * len(durations)) - 1)]
    noun = "paint" if len(paints) == 1 else "paints"
    return f"last {_ms(last_ms)} ms ({last_part}) · p95 {_ms(p95)} ms · {len(paints):,} {noun}"


class DebugOverlay(QWidget):
    """Top-right numbers panel over the central widget. Thread: UI."""

    def __init__(
        self,
        parent: QWidget,
        watchdog: EventLoopWatchdog,
        *,
        theme: ThemeManager,
        data_font: QFont | None = None,
        io: IoStatusSource | None = None,
        worker: WorkerStateSource | None = None,
        budget: MemoryBudget | None = None,
        paint_trace: UiTraceSource | None = None,
        plot_trace: UiTraceSource | None = None,
        image_trace: UiTraceSource | None = None,
    ) -> None:
        super().__init__(parent)
        self._watchdog = watchdog
        self._theme = theme
        self._io = io
        self._worker = worker
        self._budget = budget
        self._paint_trace = paint_trace
        self._plot_trace = plot_trace
        self._image_trace = image_trace
        self._started_watchdog = False
        self._lines: list[str] = []
        self.setObjectName("debugOverlay")
        self.setAccessibleName("Debug overlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFont(data_font if data_font is not None else fallback_data_font())
        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.refresh)
        parent.installEventFilter(self)
        self.hide()

    # ------------------------------------------------------------------ API
    def toggle(self) -> bool:
        """Show or hide; returns whether the overlay is shown now."""
        self.set_active(not self.is_active())
        return self.is_active()

    def set_active(self, active: bool) -> None:
        if active == self.is_active():
            return
        if active:
            if not self._watchdog.running:
                self._watchdog.start()
                self._started_watchdog = True
            self.refresh()
            self.show()
            self.raise_()
            self._timer.start()
        else:
            self._timer.stop()
            self.hide()
            if self._started_watchdog:
                self._watchdog.stop()
                self._started_watchdog = False

    def is_active(self) -> bool:
        return not self.isHidden()

    def set_paint_trace(self, source: UiTraceSource | None) -> None:
        """The data grid's ``PaintTrace`` entries (``GridController.paint_trace.entries``), or
        ``None`` when no grid exists (the line then reads "not connected")."""
        self._paint_trace = source
        if self.is_active():
            self.refresh()

    def set_plot_trace(self, source: UiTraceSource | None) -> None:
        """The plot panel's ``PaintTrace`` entries (``PlotPanel.paint_trace.entries``, M4
        4.5.6), or ``None`` when no plot panel exists (the line then reads "not connected")."""
        self._plot_trace = source
        if self.is_active():
            self.refresh()

    def set_image_trace(self, source: UiTraceSource | None) -> None:
        """The image panel's ``PaintTrace`` entries (``ImagePanel.paint_trace.entries``, M5a
        4.5 #7), or ``None`` when no image panel exists (the line then reads "not connected")."""
        self._image_trace = source
        if self.is_active():
            self.refresh()

    def text(self) -> str:
        """The lines shown now, joined by newlines."""
        return "\n".join(self._lines)

    def refresh(self) -> None:
        """Re-read every source and repaint (the 4 Hz timer calls this)."""
        try:
            self._lines = self._compose()
            self.setAccessibleDescription(self.text())
            fm = QFontMetrics(self.font())
            width = max((fm.horizontalAdvance(line) for line in self._lines), default=0)
            size = QSize(width + 2 * Space.S1, len(self._lines) * fm.lineSpacing() + 2 * Space.S1)
            if size != self.size():
                self.resize(size)
            self._reposition()
            self.update()
        except Exception:
            log.exception("refreshing the debug overlay failed")

    # ------------------------------------------------------------------ content
    def _compose(self) -> list[str]:
        report = self._watchdog.report()
        state = "running" if self._watchdog.running else "stopped"
        lines = [
            f"Watchdog   {report.interval_ms} ms timer, {state} · {report.ticks:,} ticks",
            (
                f"Lateness   p50 {_ms(report.p50_ms)} · p99 {_ms(report.p99_ms)} · "
                f"p99* {_ms(report.p99_corrected_ms)} ms"
            ),
            f"Worst      max {_ms(report.max_ms)} ms · max gap {_ms(report.max_gap_ms)} ms",
        ]
        last = self._watchdog.last_stall()
        stalls = f"Stalls     {self._watchdog.stall_count:,}"
        if last is not None:
            stalls += f" · last {_ms(last.duration_ms)} ms"
            stalls += f" · {', '.join(last.tasks)}" if last.tasks else " · no I/O job"
        lines.append(stalls)
        if self._io is not None:
            busy = self._io.busy()
            text = f"I/O        {self._io.pending_count():,} queued"
            if busy is not None:
                running_ms = max(0.0, (time.perf_counter_ns() - busy.t_start_ns) / 1e6)
                text += f" · busy: {busy.label or '(unlabelled job)'} ({_ms(running_ms)} ms)"
            else:
                text += " · idle"
            lines.append(text)
        else:
            lines.append("I/O        not connected")
        worker = self._worker.state if self._worker is not None else "not connected"
        lines.append(f"Worker     {worker}")
        if self._budget is not None:
            snap = self._budget.snapshot()
            over = f" · over limit: {', '.join(snap.over_limit)}" if snap.over_limit else ""
            lines.append(f"Budget     {fmt_bytes(snap.used)} / {fmt_bytes(snap.total)}{over}")
        else:
            lines.append("Budget     not connected")
        lines.append(f"Image paint {self._image_text()}")
        lines.append(f"Plot paint {self._plot_text()}")
        lines.append(f"Grid paint {self._paint_text()}")
        return lines

    def _paint_text(self) -> str:
        source = self._paint_trace
        if source is None:
            return "not connected"
        try:
            return paint_summary(source())
        except Exception:
            log.warning("reading the grid's paint trace failed", exc_info=True)
            self._paint_trace = None
            return "not connected"

    def _plot_text(self) -> str:
        source = self._plot_trace
        if source is None:
            return "not connected"
        try:
            return paint_summary(source(), not_paints=PLOT_NOT_PAINTS)
        except Exception:
            log.warning("reading the plot's paint trace failed", exc_info=True)
            self._plot_trace = None
            return "not connected"

    def _image_text(self) -> str:
        source = self._image_trace
        if source is None:
            return "not connected"
        try:
            return paint_summary(source(), not_paints=IMAGE_NOT_PAINTS)
        except Exception:
            log.warning("reading the image's paint trace failed", exc_info=True)
            self._image_trace = None
            return "not connected"

    # ------------------------------------------------------------------ Qt overrides
    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
                self._reposition()
        except Exception:
            log_override_error(self, "eventFilter")
        return False

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            tokens = self._theme.tokens
            painter = QPainter(self)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(tokens.tooltip_bg))
                painter.drawRoundedRect(QRectF(self.rect()), Space.RADIUS, Space.RADIUS)
                painter.setPen(QColor(tokens.tooltip_text))
                painter.setFont(self.font())
                fm = QFontMetrics(self.font())
                y = Space.S1
                for line in self._lines:
                    rect = QRect(Space.S1, y, self.width() - 2 * Space.S1, fm.lineSpacing())
                    painter.drawText(
                        rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), line
                    )
                    y += fm.lineSpacing()
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")

    # ------------------------------------------------------------------ internals
    def _reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        x = max(0, parent.width() - self.width() - Space.S1)
        self.move(QPoint(x, Space.S1))
        if not self.isHidden():
            self.raise_()

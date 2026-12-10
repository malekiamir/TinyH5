"""``PlotView``: input, hit tests, charts, lifetime and the rendered M4 check (contract 4.4.6,
6.2, 6.3, 8.2, 8.5) [PL13][PL14][PL19][PL27][PL31][TS8][TS9][TS11][CS1][RV2].

* Mouse: one wheel notch scales the span by exactly 0.743; a wheel over an axis zooms that
  axis only; Shift+drag zooms to the box; a drag pans; every user step leaves as one
  ``rangeChanged``.
* Reset: R, Home and double-click ask for it (idempotent); ranges are set explicitly, so data
  of ±2^62, ±1e300 and ±1e308 give finite view ranges [TS11].
* Click and double-click [PL19]: a click gives ``pointSelected`` at once and ``pointPicked``
  after the double-click interval; press, release, double-click, release gives
  ``resetRequested``, no ``pointPicked``, and the selection held before.
* The keys of 6.2, and their ``ShortcutOverride`` taken while window actions with the same
  sequences, ``go.up``, ``go.target`` and the plot actions are bound (those still fire).
* Hover readout and click within 8 px; ``pointPicked`` carries a Python int row
  26,843,545,599 (``/contig_200g``'s last row); histogram bars and density bins as
  ``PlotBin``; the right axis and its wheel; a legend click toggles a series [PL13].
* ``pixel_grid()`` equals ``mapViewToScene`` × DPR; ``close()`` and deleting the host after
  every chart type leave no QObject to the cyclic garbage collector [PL27][TS8]; the
  accessible name and description [PL31]; the paint trace and the focus ring.
* **Rendered M4 check** on the real view with axes, at DPR 1 here and DPR 2 in a child
  process (rule 18): 2^20 points of a random walk, noise with spikes and sine with noise, views
  full, 1/10 and 1/50, edges from ``pixel_grid()``: lit device pixels that differ from drawing
  every point ≤ 0.1 % (noise, sine) and ≤ 1.5 % (walk); one bucket per logical pixel at DPR 2
  differs ≥ 15 % [CS1].
* **Frames** (8.5, strict limits with ``TINYH5_STRICT_TIMING=1``, else ``ui_limit``'s 5×;
  medians asserted, maxima reported, rule 44): line frames of 8 random-walk and 8 dense-noise
  series and setData + frame on a zoom update with device buckets, the crosshair move to
  paint, the scatter frame and the scatter hover at DPR 2, density and histogram updates, the
  theme switch.

The DPR-2 parts run as ``python -m tests.ui.test_plot_view --child CASE``.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import functools
import gc
import json
import math
import statistics
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyqtgraph as pg
import pytest
import shiboken6
from numpy.typing import NDArray
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QObject, QPointF, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QFontInfo, QGuiApplication, QKeyEvent, QKeySequence
from PySide6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget
from pytestqt.exceptions import TimeoutError as QtTimeoutError

from tests.timing import ui_limit
from tests.ui import plotdriver
from tests.ui.plotdriver import (
    axis_pos,
    plot_events,
    send_click,
    send_double_click,
    send_drag,
    send_hover,
    send_wheel,
    viewport_pos,
)
from tinyh5.core.decimate import (
    LinePoints,
    PixelGrid,
    aggregate,
    line_points,
    pixel_edges,
)
from tinyh5.services.plot_axes import ROW_AXIS, AxisSpec
from tinyh5.services.plot_types import DensitySnapshot
from tinyh5.ui.actions import shortcut_table
from tinyh5.ui.grid.controller import PaintTrace
from tinyh5.ui.plot.items import FastScatter, HistogramBars
from tinyh5.ui.plot.model import HIT_RADIUS_PX, PlotBin, PlotPoint, SeriesStyle
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.plot.view import (
    KEY_PAN_FRACTION,
    KEY_ZOOM_FACTOR,
    RIGHT_AXIS_SUFFIX,
    TRACE_PART,
    VIEW_LIMIT,
    PlotView,
    clean_range,
    panned,
    zoomed,
)
from tinyh5.ui.theme.tokens import DARK, LIGHT

pytestmark = pytest.mark.gui

LIGHT_THEME = PlotTheme.from_tokens(LIGHT, dark=False)
DARK_THEME = PlotTheme.from_tokens(DARK, dark=True)
NUMBER = AxisSpec("number", "y")
VIEW_SIZE = (1200, 800)
REPEATS = 7  # rule 44: at least 5
NOTCH = 1.02**-15  # one 120-unit wheel notch [TS9]
CONTIG_LAST_ROW = 26_843_545_599  # /contig_200g has 2**31 * 12.5 = 26,843,545,600 rows
_CTRL = Qt.KeyboardModifier.ControlModifier
_SHIFT = Qt.KeyboardModifier.ShiftModifier
_NONE = Qt.KeyboardModifier.NoModifier

type Wait = Callable[[Callable[[], bool]], None]


# =============================================================================================
# rigs
# =============================================================================================
@dataclass
class Rig:
    host: QWidget
    view: PlotView
    trace: PaintTrace
    wait: Wait

    def pos(self, x: float, y: float) -> QPointF:
        return viewport_pos(self.view, x, y)

    @property
    def vb(self) -> Any:
        return self.view.getPlotItem().getViewBox()

    @property
    def dpr(self) -> float:
        return float(self.view.devicePixelRatioF())


def build_rig(
    wait: Wait, *, theme: PlotTheme = LIGHT_THEME, size: tuple[int, int] = VIEW_SIZE
) -> Rig:
    host = QWidget()
    plotdriver.ensure_ready(host)
    trace = PaintTrace()
    view = PlotView(theme, trace, host)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(view)
    host.resize(*size)
    view.set_axes(ROW_AXIS, NUMBER, None)
    return Rig(host, view, trace, wait)


#: A settle timeout names the layouts of this many last checks (the message must fit the 4,000
#: characters of a child's stderr that ``run_child`` reports).
SETTLE_STATES = 4
#: Settled: this many checks in a row read the same view box.
SETTLE_SAME_READS = 3


def settle(rig: Rig) -> None:
    """Shown and laid out: the view box no longer moves (axes size to their tick texts). Each
    check paints the view, then delivers the posted events (the layout request a paint posts
    when an axis sizes to its tick texts) before it reads the box, and :data:`SETTLE_SAME_READS`
    checks in a row must agree: on Windows a check one event-loop pass after the first read the
    box of before that paint's layout request, and the box moved after two equal reads (CI run
    4). A timeout says why: the frames painted, the fonts, the last checks' layouts (a view box
    that keeps moving, and the axes that move it) and the tick texts now
    (:func:`layout_state`)."""
    last: list[Any] = [None]
    same_reads = [0]
    states: collections.deque[str] = collections.deque(maxlen=SETTLE_STATES)
    checks = [0]
    started = time.perf_counter_ns()

    def settled() -> bool:
        rig.view.grab()
        QCoreApplication.sendPostedEvents()
        rect = rig.vb.sceneBoundingRect()
        same_reads[0] = same_reads[0] + 1 if rect == last[0] else 1
        last[0] = rect
        checks[0] += 1
        states.append(layout_state(rig))
        return same_reads[0] >= SETTLE_SAME_READS and rect.width() > 100

    try:
        rig.wait(settled)
    except (TimeoutError, QtTimeoutError) as exc:
        frames = sum(1 for e in rig.trace.entries() if e[0] == TRACE_PART and e[1] >= started)
        raise type(exc)(
            f"{exc}; the view box did not settle: {checks[0]} checks, {frames} frames, DPR "
            f"{rig.dpr}, {font_text(rig)}; the last checks: {' | '.join(states)}; now: "
            f"{layout_state(rig, texts=True)}"
        ) from None


def font_text(rig: Rig) -> str:
    """The plot's font as resolved, and the application's."""
    out = []
    for name, font in (("view font", rig.view.font()), ("app font", QApplication.font())):
        info = QFontInfo(font)
        out.append(f"{name} {info.family()} {info.pointSizeF():g} pt {info.pixelSize()} px")
    return ", ".join(out)


def layout_state(rig: Rig, *, texts: bool = False) -> str:
    """The view box's scene rect, and each shown axis' size, text space (pyqtgraph's
    ``textWidth``/``textHeight``, which its tick texts set when it paints) and, with ``texts``,
    the tick texts of its first two levels."""
    plot_item = rig.view.getPlotItem()
    r = rig.vb.sceneBoundingRect()
    parts = [f"box {r.x():.4f} {r.y():.4f} {r.width():.4f} {r.height():.4f}"]
    for name in ("left", "bottom", "right"):
        axis = plot_item.getAxis(name)
        if not axis.isVisible():
            continue
        g = axis.geometry()
        text = f"{name} {g.width():.4f}x{g.height():.4f} text {float(axis.textWidth):.4f}/"
        text += f"{float(axis.textHeight):.4f}"
        if texts:
            lo, hi = (float(v) for v in axis.range)
            length = g.width() if name == "bottom" else g.height()
            levels = axis.tickValues(lo, hi, length)[:2]
            text += f" ticks {[axis.tickStrings(list(v), 1.0, sp)[:8] for sp, v in levels]}"
        parts.append(text)
    return ", ".join(parts)


@pytest.fixture
def make_rig(qtbot: Any) -> Iterator[Callable[..., Rig]]:
    with contextlib.ExitStack() as stack:

        def make(**kwargs: Any) -> Rig:
            rig = build_rig(lambda c: qtbot.waitUntil(c, timeout=10_000), **kwargs)
            # after the runtime is made ready (it applies mouseRateLimit 60): every synthetic
            # move is delivered (rule 34)
            stack.enter_context(plot_events())
            qtbot.addWidget(rig.host)  # the host, never the PlotWidget [PL27]
            rig.host.show()
            qtbot.waitExposed(rig.host)
            rig.view.set_ranges((0.0, 10.0), (0.0, 10.0))
            settle(rig)
            return rig

        yield make


@pytest.fixture
def rig(make_rig: Callable[..., Rig]) -> Rig:
    return make_rig()


def line(n: int = 100, *, slope: float = 1.0, row0: int = 0) -> LinePoints:
    """Raw points ``(row, slope * i)`` for rows ``row0 ..``; every x exact."""
    rows = np.arange(row0, row0 + n, dtype=np.int64)
    y = np.arange(n, dtype=np.float64) * slope
    return LinePoints(
        x=rows.astype(np.float64),
        y=y,
        rows=rows,
        values=y.copy(),
        x_exact=np.ones(n, dtype=np.bool_),
    )


def now(values: list[Any], k: int) -> Any:
    """``values[k]`` read now (a call: the type checker does not narrow it between asserts)."""
    return values[k]


def one_line(rig: Rig, pts: LinePoints | None = None, *, label: str = "y") -> LinePoints:
    pts = line() if pts is None else pts
    rig.view.set_series([SeriesStyle(label, 0, True, False, "line")])
    rig.view.set_line_points(0, pts, columns=1_000)
    return pts


def recorder(signal: Any) -> list[Any]:
    """Every emission of ``signal``: its argument, or None for a signal without one."""
    out: list[Any] = []
    signal.connect(lambda *args: out.append(args[0] if args else None))
    return out


def walk(n: int, seed: int) -> NDArray[np.float64]:
    return np.cumsum(np.random.default_rng(seed).standard_normal(n))


def m4_points(y: NDArray[np.float64], edges: NDArray[np.int64]) -> LinePoints:
    return line_points(aggregate(y, 0, edges))


def timed(fn: Callable[[], object], repeats: int = REPEATS) -> list[float]:
    """Wall ms of ``fn`` per repeat, the collector frozen (rule 44)."""
    gc.collect()
    gc.freeze()
    try:
        out = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            out.append((time.perf_counter() - t0) * 1e3)
    finally:
        gc.unfreeze()
    return out


def last_started(trace: PaintTrace) -> int:
    entries = trace.entries()
    return entries[-1][1] if entries else 0


def next_frame(rig: Rig, after_ns: int) -> tuple[int, float]:
    """Wait for the first plot frame that starts after ``after_ns``: ``(started, ms)``."""
    found: list[tuple[int, float]] = []

    def painted() -> bool:
        for part, started, ms in rig.trace.entries():
            if part == TRACE_PART and started > after_ns:
                found.append((started, ms))
                return True
        return False

    rig.wait(painted)
    return found[0]


def frame_after(rig: Rig, change: Callable[[], object] | None = None) -> tuple[float, float]:
    """``(change ms, frame ms)``: ``change()`` (default: a plain repaint request), then the
    frame that follows it, from the paint trace."""
    before = time.perf_counter_ns()
    t0 = time.perf_counter()
    if change is not None:
        change()
    changed = (time.perf_counter() - t0) * 1e3
    rig.view.viewport().update()
    _, ms = next_frame(rig, before)
    return changed, ms


def report(record: Callable[[str, object], None] | None, name: str, values: list[float]) -> str:
    text = f"{name}: median {statistics.median(values):.2f} ms, max {max(values):.2f} ms"
    if record is not None:
        record(name, text)
    sys.stderr.write(text + "\n")
    return text


# =============================================================================================
# pure range arithmetic
# =============================================================================================
def test_clean_range_orders_clamps_and_widens() -> None:
    assert clean_range(2.0, 1.0) == (1.0, 2.0)
    assert clean_range(math.nan, 1.0) is None
    assert clean_range(0.0, math.inf) is None
    assert clean_range(-1e308, 1e308) == (-VIEW_LIMIT, VIEW_LIMIT)
    lo, hi = clean_range(5.0, 5.0) or (0.0, 0.0)
    assert lo < 5.0 < hi
    assert math.isfinite(hi - lo)
    big = clean_range(1e307, 1e307)
    assert big is not None
    assert big[1] <= VIEW_LIMIT
    assert big[0] < big[1]


def test_zoomed_and_panned_are_overflow_safe() -> None:
    assert zoomed(0.0, 100.0, 1.25) == pytest.approx((10.0, 90.0))
    assert zoomed(0.0, 100.0, 0.8) == pytest.approx((-12.5, 112.5))
    lo, hi = zoomed(-VIEW_LIMIT, VIEW_LIMIT, 0.5)  # a zoom out stops at the limits
    assert (lo, hi) == (-VIEW_LIMIT, VIEW_LIMIT)
    assert panned(0.0, 100.0, 0.1) == pytest.approx((10.0, 110.0))
    assert panned(0.0, 100.0, -0.1) == pytest.approx((-10.0, 90.0))
    lo, hi = panned(-VIEW_LIMIT, VIEW_LIMIT, 0.1)
    assert (lo, hi) == (-VIEW_LIMIT, VIEW_LIMIT)
    with pytest.raises(ValueError, match="zoom factor"):
        zoomed(0.0, 1.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert all(math.isfinite(v) for v in zoomed(-1e307, 1e307, 1.25))


def test_set_ranges_lays_out_the_axes_for_their_new_texts_at_once(rig: Rig) -> None:
    """A left axis whose tick texts grow is sized and laid out inside ``set_ranges``, not in
    the next paint, so the next frame draws the view box (and a cached scatter renders) once,
    at its final size (P4: twice before, 70-110 ms each at 200,000 points on CI's Windows
    runner)."""
    one_line(rig)
    rig.view.set_ranges((0.0, 99.0), (0.0, 1.0))
    settle(rig)
    narrow = rig.vb.sceneBoundingRect()
    rig.view.set_ranges((0.0, 99.0), (-571_416.37, 546_565.68))  # longer tick texts
    wide = rig.vb.sceneBoundingRect()  # nothing painted and no event delivered yet
    assert wide.left() > narrow.left(), layout_state(rig)
    assert wide.right() == narrow.right(), layout_state(rig)
    settle(rig)  # paints and delivers the posted events: the box stays
    assert rig.vb.sceneBoundingRect() == wide, layout_state(rig)


# =============================================================================================
# mouse: wheel, axis wheel, box zoom, pan
# =============================================================================================
def test_one_wheel_notch_scales_the_span_by_0743(rig: Rig, qtbot: Any) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 1_000.0), (0.0, 100.0))
    ranges = recorder(rig.view.rangeChanged)
    centre = rig.pos(500.0, 50.0)
    with qtbot.waitSignal(rig.view.rangeChanged, timeout=2_000):
        assert send_wheel(rig.view, centre)
    assert len(ranges) == 1
    (x0, x1), (y0, y1) = rig.view.view_range()
    assert ranges[0] == ((x0, x1), (y0, y1))
    assert (x1 - x0) / 1_000.0 == pytest.approx(NOTCH, rel=1e-12)
    assert (y1 - y0) / 100.0 == pytest.approx(NOTCH, rel=1e-12)
    assert pytest.approx(0.743, abs=5e-4) == NOTCH
    send_wheel(rig.view, centre, delta=-120)  # and back out
    assert len(ranges) == 2
    assert rig.view.view_range()[0][1] - rig.view.view_range()[0][0] == pytest.approx(1_000.0)


def test_a_wheel_over_an_axis_zooms_that_axis_only(rig: Rig) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 1_000.0), (0.0, 100.0))
    send_wheel(rig.view, axis_pos(rig.view, "bottom"))
    (x0, x1), (y0, y1) = rig.view.view_range()
    assert (x1 - x0) == pytest.approx(1_000.0 * NOTCH, rel=1e-12)
    assert (y0, y1) == (0.0, 100.0)
    rig.view.set_ranges((0.0, 1_000.0), (0.0, 100.0))
    send_wheel(rig.view, axis_pos(rig.view, "left"))
    (x0, x1), (y0, y1) = rig.view.view_range()
    assert (x0, x1) == (0.0, 1_000.0)
    assert (y1 - y0) == pytest.approx(100.0 * NOTCH, rel=1e-12)


def test_shift_drag_zooms_to_the_box(rig: Rig) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 1_000.0), (0.0, 100.0))
    ranges = recorder(rig.view.rangeChanged)
    send_drag(
        rig.view,
        rig.pos(200.0, 80.0),
        rig.pos(400.0, 20.0),
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )
    (x0, x1), (y0, y1) = rig.view.view_range()
    tol_x = 1_000.0 / rig.vb.width() * 1.5  # a pixel's rounding of the event positions
    tol_y = 100.0 / rig.vb.height() * 1.5
    assert x0 == pytest.approx(200.0, abs=tol_x)
    assert x1 == pytest.approx(400.0, abs=tol_x)
    assert y0 == pytest.approx(20.0, abs=tol_y)
    assert y1 == pytest.approx(80.0, abs=tol_y)
    assert len(ranges) == 1  # the box zooms once, on release
    assert ranges[-1] == rig.view.view_range()


def test_a_drag_pans_and_reports_each_move(rig: Rig) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 1_000.0), (0.0, 100.0))
    ranges = recorder(rig.view.rangeChanged)
    start = rig.pos(500.0, 50.0)
    end = rig.pos(400.0, 50.0)
    send_drag(rig.view, start, end, steps=5)
    (x0, x1), (y0, y1) = rig.view.view_range()
    assert x1 - x0 == pytest.approx(1_000.0)
    assert x0 == pytest.approx(100.0, abs=1_000.0 / rig.vb.width() * 1.5)
    assert y1 - y0 == pytest.approx(100.0)
    assert 1 <= len(ranges) <= 5
    assert ranges[-1] == rig.view.view_range()


# =============================================================================================
# reset, ranges and extreme data
# =============================================================================================
def padded(lo: float, hi: float) -> tuple[float, float]:
    """The controller's reset rule for Y: min..max padded 2 %, spans at half scale [TS11]."""
    half = hi / 2 - lo / 2
    pad = half * 2 * 0.02 if math.isfinite(hi - lo) else half * 0.04
    return lo - pad, hi + pad


@pytest.mark.parametrize(
    ("name", "lo", "hi"),
    [
        ("int64 ±2^62", -(2.0**62), 2.0**62),
        ("±1e300", -1e300, 1e300),
        ("±1e308", -1e308, 1e308),
        ("1e308 constant", 1e308, 1e308),
        ("tiny", 1.0, 1.0 + 4 * 2.0**-52),
    ],
)
def test_reset_ranges_are_explicit_finite_and_idempotent(
    rig: Rig, name: str, lo: float, hi: float
) -> None:
    n = 1_000
    y = np.linspace(lo / 2, hi / 2, n) * 2 if lo != hi else np.full(n, lo)  # no overflow
    assert bool(np.isfinite(y).all())
    pts = LinePoints(
        x=np.arange(n, dtype=np.float64),
        y=y,
        rows=np.arange(n, dtype=np.int64),
        values=y.copy(),
        x_exact=np.ones(n, dtype=np.bool_),
    )
    resets = recorder(rig.view.resetRequested)
    one_line(rig, pts)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):  # a double-click asks twice [PL19]
            rig.view.set_ranges((0.0, float(n - 1)), padded(lo, hi))
            first = rig.view.view_range()
            rig.view.set_ranges((0.0, float(n - 1)), padded(lo, hi))
            assert rig.view.view_range() == first
        rig.view.grab()
    (x0, x1), (y0, y1) = rig.view.view_range()
    assert (x0, x1) == (0.0, float(n - 1)), name
    assert all(math.isfinite(v) for v in (y0, y1, y1 / 2 - y0 / 2)), name
    assert y0 < y1
    assert -VIEW_LIMIT <= y0 <= max(lo, -VIEW_LIMIT)
    assert min(hi, VIEW_LIMIT) <= y1 <= VIEW_LIMIT
    assert resets == []  # set_ranges is not a user request
    grid = rig.view.pixel_grid()
    assert grid.columns > 0


def test_r_home_and_double_click_request_a_reset(rig: Rig, qtbot: Any) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    resets = recorder(rig.view.resetRequested)
    rig.view.setFocus()
    qtbot.keyClick(rig.view, Qt.Key.Key_R)
    qtbot.keyClick(rig.view, Qt.Key.Key_Home)
    assert len(resets) == 2
    send_double_click(rig.view, rig.pos(30.0, 80.0))
    assert len(resets) >= 3


# =============================================================================================
# click and double-click (4.4.6) [PL19]
# =============================================================================================
def test_a_click_selects_at_once_and_picks_after_the_double_click_interval(
    rig: Rig, qtbot: Any
) -> None:
    pts = one_line(rig)
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    selected = recorder(rig.view.pointSelected)
    picked = recorder(rig.view.pointPicked)
    send_click(rig.view, rig.pos(40.0, 40.0))
    assert len(selected) == 1  # at once: readout and Copy
    point = selected[0]
    assert isinstance(point, PlotPoint)
    assert (point.series, point.row) == (0, 40)
    assert point.yv == pts.values[40]
    assert point.xv == 40  # the row index X: the row
    assert rig.view.selected() == point
    assert picked == []  # the grid link waits for the double-click interval
    interval = QGuiApplication.styleHints().mouseDoubleClickInterval()
    t0 = time.perf_counter()
    qtbot.waitUntil(lambda: picked != [], timeout=interval + 3_000)
    assert (time.perf_counter() - t0) * 1e3 >= interval * 0.5
    assert picked == [point]
    assert type(picked[0].row) is int


def test_a_double_click_resets_without_picking_and_restores_the_selection(
    rig: Rig, qtbot: Any
) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    selected = recorder(rig.view.pointSelected)
    picked = recorder(rig.view.pointPicked)
    resets = recorder(rig.view.resetRequested)
    send_click(rig.view, rig.pos(20.0, 20.0))
    before = selected[-1]
    qtbot.waitUntil(lambda: picked == [before], timeout=5_000)
    send_double_click(rig.view, rig.pos(60.0, 60.0))
    assert isinstance(selected[1], PlotPoint)
    assert selected[1].row == 60  # the first click of the double-click selected at once
    assert selected[-1] == before  # the double-click restored the earlier selection
    assert rig.view.selected() == before
    assert len(resets) >= 1
    interval = QGuiApplication.styleHints().mouseDoubleClickInterval()
    qtbot.wait(interval + 200)
    assert picked == [before]  # no pick from the double-click's first click


def test_stored_values_keep_a_pending_pick_and_a_cleared_selection_drops_it(
    rig: Rig, qtbot: Any
) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    picked = recorder(rig.view.pointPicked)
    selected = recorder(rig.view.pointSelected)
    send_click(rig.view, rig.pos(30.0, 30.0))
    point = selected[-1]
    stored = PlotPoint(point.series, point.row, point.x, point.y, np.int64(30), np.float64(30.0))
    rig.view.set_selected(stored)  # the controller's stored values of that row
    qtbot.waitUntil(lambda: picked != [], timeout=5_000)
    assert picked == [point]
    send_click(rig.view, rig.pos(70.0, 70.0))
    rig.view.set_selected(None)  # cleared before the interval passed: no grid link
    interval = QGuiApplication.styleHints().mouseDoubleClickInterval()
    qtbot.wait(interval + 200)
    assert picked == [point]


def test_a_click_on_empty_space_clears_the_selection(rig: Rig) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    selected = recorder(rig.view.pointSelected)
    send_click(rig.view, rig.pos(40.0, 40.0))
    send_click(rig.view, rig.pos(40.0, 90.0))  # far from the line y = x
    assert selected[-1] is None
    assert rig.view.selected() is None


# =============================================================================================
# hover and hit tests
# =============================================================================================
def test_hover_and_click_hit_within_8_px(rig: Rig) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    hovered = recorder(rig.view.pointHovered)
    target = rig.pos(50.0, 50.0)
    near = QPointF(target.x(), target.y() - (HIT_RADIUS_PX - 2))
    far = QPointF(target.x(), target.y() - (HIT_RADIUS_PX + 4))
    send_hover(rig.view, [near])
    assert isinstance(hovered[-1], PlotPoint)
    assert hovered[-1].row == 50
    assert rig.view.hovered() == hovered[-1]
    cross = rig.view._crosshair
    assert cross.visible
    send_hover(rig.view, [far])
    assert now(hovered, -1) is None
    assert cross.visible  # the crosshair follows the pointer anywhere in the plot area
    count = len(hovered)
    send_hover(rig.view, [far])
    assert len(hovered) == count  # emitted only when the target changes
    send_hover(rig.view, [axis_pos(rig.view, "bottom")])
    assert not now([cross.visible], 0)
    selected = recorder(rig.view.pointSelected)
    send_click(rig.view, QPointF(target.x() + (HIT_RADIUS_PX - 3), target.y()))
    assert isinstance(selected[-1], PlotPoint)
    assert selected[-1].row in (49, 50, 51)


def test_nan_points_and_gaps_are_never_hit(rig: Rig) -> None:
    pts = line()
    y = pts.y.copy()
    y[45:56] = np.nan
    x = pts.x.copy()
    x[50] = np.nan  # a row whose X is NaN has no position
    pts = LinePoints(x, y, pts.rows, y.copy(), pts.x_exact)
    one_line(rig, pts)
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    assert rig.view.hit(rig.vb.mapViewToScene(QPointF(50.0, 50.0))) is None
    hit = rig.view.hit(rig.vb.mapViewToScene(QPointF(44.0, 44.0)))
    assert isinstance(hit, PlotPoint)
    assert hit.row == 44


def gap_line(n: int = 100, *, row0: int = 0) -> LinePoints:
    """Rows ``row0 ..`` of a never-written gap: every Y NaN."""
    pts = line(n, row0=row0)
    nan = np.full(n, np.nan)
    return LinePoints(pts.x, nan, pts.rows, nan.copy(), pts.x_exact)


def test_a_line_without_a_finite_y_has_an_empty_bounding_rect(rig: Rig, qtbot: Any) -> None:
    """A line of a never-written gap draws nothing and its bounding rect is empty: pyqtgraph's
    is NaN, which Qt maps to device pixels with a float-to-int conversion that is undefined
    for NaN (0 on arm64: a strip of the plot repainted on every update; INT_MIN on x86-64:
    nothing), so the same update painted a frame on macOS only (P2, CI run 3). The line it
    replaces is still erased, and a gap following a gap paints nothing on every platform."""
    one_line(rig, line(100, row0=1_000))
    rig.view.set_ranges((1_000.0, 1_099.0), (0.0, 99.0))  # the data origin off-screen
    curve = rig.view.curve(0)
    drawn = curve.boundingRect()
    assert drawn.width() > 0
    assert drawn.height() > 0
    next_frame(rig, time.perf_counter_ns() - 1)
    qtbot.wait(100)
    started = time.perf_counter_ns()
    rig.view.set_line_points(0, gap_line(row0=1_000), columns=1_000)
    rect = curve.boundingRect()
    assert all(math.isfinite(v) for v in (rect.x(), rect.y(), rect.width(), rect.height())), rect
    assert rect.isEmpty(), rect
    next_frame(rig, started)  # the line drawn before is erased
    qtbot.wait(100)
    started = time.perf_counter_ns()
    rig.view.set_line_points(0, gap_line(row0=1_000), columns=1_000)
    assert curve.boundingRect().isEmpty()
    qtbot.wait(200)
    painted = [s for part, s, _ms in rig.trace.entries() if part == TRACE_PART and s > started]
    assert painted == []  # nothing on screen changed
    rig.view.set_line_points(0, line(100, row0=1_000), columns=1_000)
    again = curve.boundingRect()
    assert again.width() > 0
    assert again.height() > 0
    next_frame(rig, started)  # the line is drawn again


def test_interpolated_x_is_marked_on_the_hovered_point(rig: Rig) -> None:
    pts = line()
    exact = np.ones(100, dtype=np.bool_)
    exact[30] = False
    one_line(rig, LinePoints(pts.x, pts.y, pts.rows, pts.values, exact))
    rig.view.set_axes(AxisSpec("number", "x"), NUMBER, None)
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    hit = rig.view.hit(rig.vb.mapViewToScene(QPointF(30.0, 30.0)))
    assert isinstance(hit, PlotPoint)
    assert not hit.x_exact
    assert hit.xv == 30.0  # an X column: the drawn x until the stored value arrives


def test_pick_carries_a_python_int_row_beyond_2_to_the_34(rig: Rig, qtbot: Any) -> None:
    """``/contig_200g``: rows up to 26,843,545,599 are exact float64 x and reach the grid
    link as Python ints [CR9]."""
    n = 64
    pts = line(n, slope=1.0, row0=CONTIG_LAST_ROW - n + 1)
    pts = LinePoints(pts.x, np.full(n, -2.0), pts.rows, np.full(n, -2.0), pts.x_exact)
    one_line(rig, pts)
    x0, x1 = float(CONTIG_LAST_ROW - n + 1), float(CONTIG_LAST_ROW)
    rig.view.set_ranges((x0, x1), (-3.0, -1.0))
    picked = recorder(rig.view.pointPicked)
    send_click(rig.view, rig.pos(x1 - 0.2, -2.0))
    qtbot.waitUntil(lambda: picked != [], timeout=5_000)
    assert picked[0].row == CONTIG_LAST_ROW
    assert type(picked[0].row) is int
    assert picked[0].xv == CONTIG_LAST_ROW


def test_scatter_hover_and_pick_use_the_points_rows_and_values(rig: Rig) -> None:
    rig.view.set_series([SeriesStyle("pts", 2, True, False, "scatter")])
    x = np.array([10.0, 20.0, 30.0])
    y = np.array([10.0, 50.0, 90.0])
    rows = np.array([7, 70, 700], dtype=np.int64)
    xv = np.array([1, 2, 3], dtype=np.int16)
    yv = np.array([0.5, 1.5, 2.5])
    rig.view.set_scatter(0, x, y, rows=rows, values=(xv, yv))
    rig.view.set_ranges((0.0, 40.0), (0.0, 100.0))
    hit = rig.view.hit(rig.vb.mapViewToScene(QPointF(20.0, 50.0)))
    assert isinstance(hit, PlotPoint)
    assert (hit.row, hit.xv, hit.yv) == (70, xv[1], yv[1])
    assert rig.view.hit(rig.vb.mapViewToScene(QPointF(25.0, 70.0))) is None
    with pytest.raises(ValueError, match="one per point"):
        rig.view.set_scatter(0, x, y, rows=rows[:2])


def test_histogram_hover_and_click_give_a_bar(rig: Rig, qtbot: Any) -> None:
    resets_before = recorder(rig.view.pointPicked)
    edges = np.linspace(0.0, 10.0, 11)
    counts = np.array([0, 1, 5, 9, 3, 0, 2, 8, 4, 1], dtype=np.int64)
    rig.view.set_series([SeriesStyle("v", 3, True, False, "line")])
    rig.view.set_histogram(edges, counts, log_y=False)
    assert rig.view.shown() == "histogram"
    rig.view.set_ranges((0.0, 10.0), (0.0, 10.0))
    hovered = recorder(rig.view.pointHovered)
    send_hover(rig.view, [rig.pos(3.5, 1.0)])
    bar = hovered[-1]
    assert bar == PlotBin("bar", 3.0, 4.0, 0.0, 9.0, 9)
    selected = recorder(rig.view.pointSelected)
    send_click(rig.view, rig.pos(7.2, 9.5))  # above the bar: still that bar's column
    assert selected[-1] == PlotBin("bar", 7.0, 8.0, 0.0, 8.0, 8)
    send_click(rig.view, rig.pos(0.5, 5.0))
    assert selected[-1] == PlotBin("bar", 0.0, 1.0, 0.0, 0.0, 0)  # an empty bin reads 0
    interval = QGuiApplication.styleHints().mouseDoubleClickInterval()
    qtbot.wait(interval + 100)
    assert resets_before == []  # bars never start the grid link
    assert rig.view.hit(rig.vb.mapViewToScene(QPointF(-0.5, 1.0))) is None
    bars = [i for i in rig.vb.addedItems if isinstance(i, HistogramBars)]
    assert len(bars) == 1
    assert bars[0].slot == 3  # the first visible series' slot


def test_density_hover_and_click_give_a_bin_in_data_units(rig: Rig) -> None:
    counts = np.arange(12, dtype=np.uint32).reshape(3, 4)  # (ny, nx)
    snap = DensitySnapshot(counts, (0.0, 4.0), (1.0, 4.0), False, True, 66, 0, 0, True)
    rig.view.set_density(snap)
    assert rig.view.shown() == "density"
    assert rig.view.density_snapshot() is snap
    rig.view.set_ranges((0.0, 4.0), (1.0, 4.0))
    hit = rig.view.hit(rig.vb.mapViewToScene(QPointF(2.5, 2.5)))
    assert isinstance(hit, PlotBin)
    assert hit.kind == "bin"
    assert (hit.x0, hit.x1) == (2.0, 3.0)
    assert hit.y0 == pytest.approx(100.0)  # log10 units 2..3 on a log Y axis: 100..1000
    assert hit.y1 == pytest.approx(1_000.0)
    assert hit.count == int(counts[1, 2])
    selected = recorder(rig.view.pointSelected)
    send_click(rig.view, rig.pos(0.5, 1.5))
    assert selected[-1] == PlotBin("bin", 0.0, 1.0, 10.0, 100.0, 0)
    assert rig.view._rect_marker.isVisible()  # an empty bin is outlined too
    send_click(rig.view, rig.pos(3.5, 3.5))
    assert selected[-1].count == 11
    assert rig.view._rect_marker.isVisible()


# =============================================================================================
# keys (6.2) and ShortcutOverride
# =============================================================================================
def test_the_plot_keys(rig: Rig, qtbot: Any) -> None:
    one_line(rig)
    view = rig.view
    view.setFocus()
    qtbot.waitUntil(view.hasFocus, timeout=5_000)
    ranges = recorder(view.rangeChanged)
    steps = recorder(view.stepRequested)
    ends = recorder(view.endRequested)
    shows = recorder(view.showInDataRequested)
    menus = recorder(view.contextMenuRequested)
    selected = recorder(view.pointSelected)

    view.set_ranges((0.0, 100.0), (0.0, 50.0))
    qtbot.keyClick(view, Qt.Key.Key_Plus)
    assert view.view_range()[0] == pytest.approx((10.0, 90.0))
    assert view.view_range()[1] == pytest.approx((5.0, 45.0))
    view.set_ranges((0.0, 100.0), (0.0, 50.0))
    qtbot.keyClick(view, Qt.Key.Key_Equal)
    assert view.view_range()[0] == pytest.approx((10.0, 90.0))
    view.set_ranges((0.0, 100.0), (0.0, 50.0))
    qtbot.keyClick(view, Qt.Key.Key_Minus)
    span = 100.0 * KEY_ZOOM_FACTOR
    assert view.view_range()[0] == pytest.approx((50.0 - span / 2, 50.0 + span / 2))
    view.set_ranges((0.0, 100.0), (0.0, 50.0))
    qtbot.keyClick(view, Qt.Key.Key_Right)
    assert view.view_range()[0] == pytest.approx((10.0, 110.0))
    assert view.view_range()[1] == pytest.approx((0.0, 50.0))
    qtbot.keyClick(view, Qt.Key.Key_Left)
    qtbot.keyClick(view, Qt.Key.Key_Left)
    assert view.view_range()[0] == pytest.approx((-10.0, 90.0))
    qtbot.keyClick(view, Qt.Key.Key_Up)
    assert view.view_range()[1] == pytest.approx((50 * KEY_PAN_FRACTION, 50 + 5.0))
    qtbot.keyClick(view, Qt.Key.Key_Down)
    assert view.view_range()[1] == pytest.approx((0.0, 50.0))
    assert len(ranges) == 8
    assert ranges[-1] == view.view_range()

    qtbot.keyClick(view, Qt.Key.Key_End)
    qtbot.keyClick(view, Qt.Key.Key_Left, _CTRL)
    qtbot.keyClick(view, Qt.Key.Key_Right, _CTRL)
    assert ends == [None]
    assert steps == [-1, 1]

    qtbot.keyClick(view, Qt.Key.Key_Return)
    assert shows == []  # nothing selected
    view.set_ranges((0.0, 99.0), (0.0, 99.0))
    send_click(view, rig.pos(40.0, 40.0))
    qtbot.keyClick(view, Qt.Key.Key_Return)
    qtbot.keyClick(view, Qt.Key.Key_Enter)
    assert len(shows) == 2
    qtbot.keyClick(view, Qt.Key.Key_Menu)
    qtbot.keyClick(view, Qt.Key.Key_F10, _SHIFT)
    assert len(menus) == 2
    centre = view.viewport().mapToGlobal(view.mapFromScene(rig.vb.mapViewToScene(QPointF(40, 40))))
    assert menus[0] == centre  # at the selected point
    qtbot.keyClick(view, Qt.Key.Key_Escape)
    assert selected[-1] is None
    assert view.selected() is None


def test_escape_ends_a_zoom_box_without_zooming(rig: Rig, qtbot: Any) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 100.0), (0.0, 100.0))
    rig.view.setFocus()
    qtbot.waitUntil(rig.view.hasFocus, timeout=5_000)
    send_drag(
        rig.view,
        rig.pos(10.0, 90.0),
        rig.pos(60.0, 20.0),
        modifiers=Qt.KeyboardModifier.ShiftModifier,
        before_release=lambda: qtbot.keyClick(rig.view, Qt.Key.Key_Escape),
    )
    assert rig.view.view_range() == ((0.0, 100.0), (0.0, 100.0))


def test_tab_leaves_the_plot(rig: Rig, qtbot: Any) -> None:
    button = QPushButton("next", rig.host)
    layout = rig.host.layout()
    assert layout is not None
    layout.addWidget(button)
    qtbot.waitUntil(button.isVisible, timeout=5_000)
    one_line(rig)
    rig.view.setFocus()
    qtbot.waitUntil(rig.view.hasFocus, timeout=5_000)
    qtbot.keyClick(rig.view, Qt.Key.Key_Tab)
    qtbot.waitUntil(button.hasFocus, timeout=5_000)


def override_taken(view: PlotView, seq: str) -> bool:
    combo = cast(Any, QKeySequence(seq))[0]
    event = QKeyEvent(QEvent.Type.ShortcutOverride, combo.key(), combo.keyboardModifiers())
    event.ignore()
    QApplication.sendEvent(view, event)
    return event.isAccepted()


PLOT_KEYS = ("R", "Home", "End", "+", "=", "-", "Left", "Right", "Up", "Down")
PLOT_KEYS_MOD = ("Ctrl+Left", "Ctrl+Right", "Shift+F10", "Menu")
NOT_PLOT_KEYS = ("Ctrl+Up", "Ctrl+Down", "Ctrl+0", "Ctrl+=", "Ctrl+-", "Ctrl+C", "Alt+Left", "A")


def test_shortcut_override_is_taken_for_the_plot_keys_only(rig: Rig) -> None:
    one_line(rig)
    for seq in (*PLOT_KEYS, *PLOT_KEYS_MOD):
        assert override_taken(rig.view, seq), seq
    for seq in NOT_PLOT_KEYS:
        assert not override_taken(rig.view, seq), seq
    # Return and Escape belong to the plot only while they have something to do
    assert not override_taken(rig.view, "Return")
    assert not override_taken(rig.view, "Escape")
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    send_click(rig.view, rig.pos(40.0, 40.0))
    assert override_taken(rig.view, "Return")
    assert override_taken(rig.view, "Enter")
    assert override_taken(rig.view, "Escape")


def test_plot_keys_win_over_window_shortcuts_while_other_actions_still_fire(
    rig: Rig, qtbot: Any
) -> None:
    """Window actions bound to plot keys never fire while the plot has the focus; go.up,
    go.target and the plot actions of 6.1 (Reset Zoom, Zoom In, Zoom Out) still do [M3:L4]."""
    one_line(rig)
    table = shortcut_table("darwin")
    bound = {
        "go.up": table["go.up"],
        "go.target": table["go.target"],
        "plot.reset_zoom": ("Ctrl+0",),
        "plot.zoom_in": ("Ctrl+=",),
        "plot.zoom_out": ("Ctrl+-",),
        "taken.r": ("R",),
        "taken.left": ("Left",),
        "taken.ctrl_left": ("Ctrl+Left",),
        "taken.home": ("Home",),
    }
    fired: dict[str, int] = {}
    for action_id, seqs in bound.items():
        action = QAction(action_id, rig.host)
        action.setShortcuts([QKeySequence(s) for s in seqs])
        action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        rig.host.addAction(action)
        fired[action_id] = 0
        action.triggered.connect(lambda *_a, i=action_id: fired.__setitem__(i, fired[i] + 1))
    rig.host.activateWindow()
    rig.view.setFocus()
    qtbot.waitUntil(rig.view.hasFocus, timeout=5_000)
    resets = recorder(rig.view.resetRequested)
    steps = recorder(rig.view.stepRequested)
    rig.view.set_ranges((0.0, 100.0), (0.0, 50.0))
    qtbot.keyClick(rig.view, Qt.Key.Key_R)
    qtbot.keyClick(rig.view, Qt.Key.Key_Home)
    qtbot.keyClick(rig.view, Qt.Key.Key_Left)
    qtbot.keyClick(rig.view, Qt.Key.Key_Left, _CTRL)
    assert len(resets) == 2
    assert steps == [-1]
    assert rig.view.view_range()[0] == pytest.approx((-10.0, 90.0))
    qtbot.keyClick(rig.view, Qt.Key.Key_Up, _CTRL)
    qtbot.keyClick(rig.view, Qt.Key.Key_Down, _CTRL)
    qtbot.keyClick(rig.view, Qt.Key.Key_0, _CTRL)
    qtbot.keyClick(rig.view, Qt.Key.Key_Equal, _CTRL)
    qtbot.keyClick(rig.view, Qt.Key.Key_Minus, _CTRL)
    assert fired == {
        "go.up": 1,
        "go.target": 1,
        "plot.reset_zoom": 1,
        "plot.zoom_in": 1,
        "plot.zoom_out": 1,
        "taken.r": 0,
        "taken.left": 0,
        "taken.ctrl_left": 0,
        "taken.home": 0,
    }


# =============================================================================================
# series, axes, legend and charts
# =============================================================================================
def test_set_series_keeps_reuses_and_removes_items(rig: Rig) -> None:
    view = rig.view
    view.set_series(
        [SeriesStyle("a", 0, True, False, "line"), SeriesStyle("b", 1, True, False, "line")]
    )
    pts = line()
    view.set_line_points(0, pts, columns=1_000)
    first = view.curve(0)
    view.set_series(
        [SeriesStyle("a", 4, True, False, "line"), SeriesStyle("b", 1, False, False, "line")]
    )
    assert view.curve(0) is first  # same kind and side: kept with its points
    assert first.slot == 4
    x, _ = plotdriver.curve_data(view, 0)
    assert np.array_equal(x, pts.x)
    assert not view.curve(1).isVisible()
    second = view.curve(1)
    view.set_series([SeriesStyle("a", 4, True, False, "line")])
    assert second.scene() is None  # removed from the view box
    with pytest.raises(ValueError, match="not a line series"):
        view.curve(1)
    with pytest.raises(ValueError, match="at most 8"):
        view.set_series([SeriesStyle(str(i), i % 8, True, False, "line") for i in range(9)])
    with pytest.raises(IndexError):
        view.set_scatter(3, np.zeros(1), np.zeros(1))


def test_scatter_series_share_one_item_and_return_their_cache_bytes(rig: Rig) -> None:
    view = rig.view
    calls: list[int] = []

    def reserve(nbytes: int) -> bool:
        calls.append(nbytes)
        return True

    view.set_scatter_cache_reserve(reserve)
    view.set_series(
        [SeriesStyle("a", 0, True, False, "scatter"), SeriesStyle("b", 1, True, False, "scatter")]
    )
    view.set_scatter(0, np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    view.set_scatter(1, np.array([3.0]), np.array([3.0]))
    view.set_ranges((0.0, 4.0), (0.0, 4.0))
    rig.view.grab()
    items = [i for i in rig.vb.childGroup.childItems() if isinstance(i, FastScatter)]
    assert len(items) == 1
    assert items[0] is view._scatter_item
    assert items[0].cache_image is not None
    assert calls
    assert calls[-1] > 0
    assert view.scatter_points() == 3
    view.set_series([SeriesStyle("a", 0, True, False, "line")])
    assert calls[-1] == 0  # the image's bytes went back
    assert not [i for i in rig.vb.childGroup.childItems() if isinstance(i, FastScatter)]
    assert view._scatter_item is None


def test_the_right_axis_follows_the_series_and_takes_the_wheel(rig: Rig) -> None:
    view = rig.view
    styles = [
        SeriesStyle("left", 0, True, False, "line"),
        SeriesStyle("big", 1, True, True, "line"),
    ]
    view.set_series(styles)
    view.set_axes(ROW_AXIS, NUMBER, AxisSpec("number", "big"))
    view.set_line_points(0, line(), columns=1_000)
    # half as steep on the screen as the left series: at slope 500 the two curves fill the
    # same pixels, and a hit there is the left series' (the first of equals)
    view.set_line_points(1, line(slope=250.0), columns=1_000)
    view.set_ranges((0.0, 99.0), (0.0, 99.0), (0.0, 49_500.0))
    right = view._right_vb
    assert right is not None
    # the same box as the main view (not its bounding rect, half a pixel larger): pyqtgraph
    # lines linked views up by device pixels
    assert right.sceneBoundingRect() == rig.vb.sceneBoundingRect()
    assert view.curve(1).getViewBox() is right
    assert view.curve(1).dashed
    assert view.right_range() == (0.0, 49_500.0)
    axis = view.getPlotItem().getAxis("right")
    assert axis.isVisible()
    assert axis._title_color == LIGHT_THEME.series[1]  # the right series' colour (5.2)
    labels = [label.text for _, label in view._legend.items]
    assert labels[1] == "big" + RIGHT_AXIS_SUFFIX
    rig.view.grab()
    send_wheel(view, rig.pos(50.0, 50.0))
    (x0, x1), (y0, y1) = view.view_range()
    r0, r1 = view.right_range() or (0.0, 0.0)
    assert (r1 - r0) / 49_500.0 == pytest.approx(NOTCH, rel=1e-9)
    assert (y1 - y0) / 99.0 == pytest.approx(NOTCH, rel=1e-9)
    assert right.viewRange()[0] == pytest.approx([x0, x1])  # X linked
    hit = view.hit(right.mapViewToScene(QPointF(40.0, 10_000.0)))
    assert isinstance(hit, PlotPoint)
    assert (hit.series, hit.row) == (1, 40)
    # back to one axis: the right view box goes, the curve moves to the main one
    view.set_series([styles[0], SeriesStyle("big", 1, True, False, "line")])
    view.set_axes(ROW_AXIS, NUMBER, None)
    assert view._right_vb is None
    assert view.curve(1).getViewBox() is rig.vb
    assert not axis.isVisible()
    assert view.right_range() is None


def test_a_legend_click_toggles_a_series(rig: Rig) -> None:
    view = rig.view
    view.set_series(
        [SeriesStyle("a", 0, True, False, "line"), SeriesStyle("s", 1, True, False, "scatter")]
    )
    view.set_line_points(0, line(), columns=1_000)
    view.set_scatter(1, np.array([5.0]), np.array([5.0]))
    view.set_ranges((0.0, 99.0), (0.0, 99.0))
    rig.view.grab()
    toggled = recorder(view.visibilityToggled)
    selected = recorder(view.pointSelected)

    def sample_pos(k: int) -> QPointF:
        sample = view._legend.items[k][0]
        return QPointF(view.mapFromScene(sample.sceneBoundingRect().center()))

    send_click(view, sample_pos(0))
    assert toggled == [(0, False)]
    assert not view.curve(0).isVisible()
    assert not view.series_styles()[0].visible
    assert selected == []  # the legend took the click
    send_click(view, sample_pos(1))
    assert toggled[-1] == (1, False)
    scatter = view._scatter_item
    assert scatter is not None
    series = scatter.series(1)
    assert series is not None
    assert series[3] is False
    send_click(view, sample_pos(0))
    assert toggled[-1] == (0, True)
    assert view.curve(0).isVisible()
    view.set_legend(False)
    assert not view._legend.isVisible()


def test_the_view_shows_the_chart_of_its_last_data(rig: Rig) -> None:
    view = rig.view
    one_line(rig)
    view.set_histogram(np.linspace(0, 1, 3), np.array([1, 2], dtype=np.int64), log_y=True)
    assert view.shown() == "histogram"
    assert not view.curve(0).isVisible()
    assert not view._legend.isVisible()
    bars = next(i for i in rig.vb.addedItems if isinstance(i, HistogramBars))
    assert bars.bars()[2][0] == pytest.approx(-0.3)  # LOG_FLOOR on Log Y
    counts = np.ones((4, 4), dtype=np.uint32)
    view.set_density(DensitySnapshot(counts, (0.0, 1.0), (0.0, 1.0), False, False, 16, 0, 0, True))
    assert view.shown() == "density"
    assert bars.scene() is None  # the bars were removed
    density = view._density
    assert density is not None
    assert density.color_bar.scene() is not None
    view.set_line_points(0, line(), columns=1_000)
    assert view.shown() == "series"
    assert view.curve(0).isVisible()
    assert view._density is None
    assert density.color_bar.scene() is None
    assert view.density_snapshot() is None


def test_log_grid_marker_and_toggles(rig: Rig) -> None:
    view = rig.view
    one_line(rig)
    view.set_log(x=True, y=True)
    plot_item = view.getPlotItem()
    assert plot_item.getAxis("bottom").log
    assert plot_item.getAxis("left").log
    view.set_log(x=False, y=False)
    assert not plot_item.getAxis("bottom").log
    view.set_grid_lines(False)
    assert not view._grid.isVisible()
    view.set_grid_lines(True)
    assert view._grid.isVisible()
    view.set_row_marker(42.0)
    assert view._row_marker.isVisible()
    assert view._row_marker.value() == 42.0
    view.set_row_marker(None)
    assert not view._row_marker.isVisible()
    view.set_axes(AxisSpec("time", "t (UTC)", origin=0, unit_s=(1, 1), dt_unit="s"), NUMBER, None)
    assert type(plot_item.getAxis("bottom")).__name__ == "TimeAxis"
    view.set_axes(ROW_AXIS, AxisSpec("integer", "n"), None)
    assert type(plot_item.getAxis("bottom")).__name__ == "RowAxis"
    assert plot_item.getAxis("left").spec.kind == "integer"


def test_set_selected_draws_the_marker_without_a_signal(rig: Rig) -> None:
    one_line(rig)
    rig.view.set_ranges((0.0, 99.0), (0.0, 99.0))
    selected = recorder(rig.view.pointSelected)
    point = PlotPoint(0, 10, 10.0, 10.0, 10, 10.0)
    rig.view.set_selected(point)
    assert rig.view._point_marker.isVisible()
    assert rig.view.selected() == point
    rig.view.set_ranges((50.0, 99.0), (50.0, 99.0))
    assert not rig.view._point_marker.isVisible()  # out of view
    rig.view.set_selected(None)
    assert selected == []


# =============================================================================================
# geometry, accessibility, trace, theme
# =============================================================================================
def test_pixel_grid_is_map_view_to_scene_times_the_dpr(rig: Rig) -> None:
    rig.view.set_ranges((1_000.0, 2_000.0), (0.0, 1.0))
    grid = rig.view.pixel_grid()
    a = rig.vb.mapViewToScene(QPointF(1_000.0, 0.0))
    b = rig.vb.mapViewToScene(QPointF(2_000.0, 0.0))
    assert grid == PixelGrid(a.x() * rig.dpr, (b.x() - a.x()) * rig.dpr, 1, False)
    assert rig.view.pixel_grid(stride=2, log_x=True) == PixelGrid(
        grid.left_dev, grid.width_dev, 2, True
    )
    rect = rig.vb.sceneBoundingRect()
    assert grid.left_dev == pytest.approx(rect.left() * rig.dpr, abs=1.0)
    assert grid.width_dev == pytest.approx(rect.width() * rig.dpr, abs=1.0)
    assert rig.view.plot_size_px() == (round(rect.width()), round(rect.height()))


def test_a_mapping_that_is_not_finite_gives_an_empty_pixel_grid(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A view box without a usable mapping (not laid out, no size) has no bucket columns:
    nothing is drawn rather than a grid of NaN boundaries."""
    monkeypatch.setattr(rig.vb, "mapViewToScene", lambda _p: QPointF(math.nan, math.nan))
    grid = rig.view.pixel_grid(stride=2)
    assert (grid.width_dev, grid.columns, grid.stride) == (0.0, 0, 2)


def test_accessible_name_and_description(rig: Rig) -> None:
    assert rig.view.objectName() == "plotView"
    assert rig.view.accessibleName() == "Plot"
    rig.view.set_dataset("/table")
    assert rig.view.accessibleName() == "Plot of /table"
    text = "Line of value against Row; 262,144 rows; 262,144 rows"
    rig.view.set_description(text)
    assert rig.view.accessibleDescription() == text
    assert rig.view.focusPolicy() == Qt.FocusPolicy.StrongFocus


def test_frames_are_traced_and_the_focus_ring_is_drawn(rig: Rig, qtbot: Any) -> None:
    one_line(rig)
    started = time.perf_counter_ns()
    rig.view.viewport().update()
    _, ms = next_frame(rig, started)
    assert ms >= 0.0
    assert rig.view.paint_trace is rig.trace
    rig.view.clearFocus()
    qtbot.waitUntil(lambda: not rig.view.hasFocus(), timeout=5_000)
    image = rig.view.grab().toImage()
    edge = image.pixelColor(int(image.width() / 2), 0)
    assert edge != QColor(LIGHT_THEME.focus_ring)  # not focused
    rig.view.setFocus()
    qtbot.waitUntil(rig.view.hasFocus, timeout=5_000)
    image = rig.view.grab().toImage()
    edge = image.pixelColor(int(image.width() / 2), 0)
    assert edge == QColor(LIGHT_THEME.focus_ring)


def test_a_theme_switch_reapplies_every_colour(rig: Rig, record_property: Any) -> None:
    view = rig.view
    view.set_series(
        [SeriesStyle("a", 2, True, False, "line"), SeriesStyle("b", 5, True, True, "line")]
    )
    for i in range(2):
        view.set_line_points(i, line(), columns=1_000)
    view.set_ranges((0.0, 99.0), (0.0, 99.0), (0.0, 99.0))
    rig.view.grab()

    def switch(theme: PlotTheme) -> Callable[[], object]:
        return lambda: view.apply_theme(theme)

    times = []
    for k in range(REPEATS):
        changed, frame = frame_after(rig, switch(DARK_THEME if k % 2 == 0 else LIGHT_THEME))
        times.append(changed + frame)
    view.apply_theme(DARK_THEME)
    assert view.backgroundBrush().color() == DARK_THEME.background
    assert view.curve(0).opts["pen"].color() == DARK_THEME.series[2]
    assert view.curve(1).opts["pen"].color() == DARK_THEME.series[5]
    assert view.getPlotItem().getAxis("right")._title_color == DARK_THEME.series[5]
    report(record_property, "theme switch + frame (DPR 1)", times)
    assert statistics.median(times) <= ui_limit(30)


# =============================================================================================
# lifetime [PL27][TS8][CR7]
# =============================================================================================
def live_garbage_qobjects() -> list[str]:
    gc.set_debug(gc.DEBUG_SAVEALL)
    try:
        gc.collect()
        return sorted(
            type(o).__qualname__
            for o in gc.garbage
            if isinstance(o, QObject) and shiboken6.isValid(o)
        )
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.collect()


def every_chart(rig: Rig) -> None:
    """Show every chart type with its extras: lines with a right axis, joins, a selection, a
    hover; scatter with a cache reservation; a histogram; a density grid; back to lines."""
    view = rig.view
    view.set_series(
        [
            SeriesStyle("a", 0, True, False, "line"),
            SeriesStyle("b", 1, True, True, "line"),
            SeriesStyle("c", 2, True, False, "scatter"),
        ]
    )
    view.set_axes(ROW_AXIS, NUMBER, NUMBER)
    view.set_line_points(0, line(), columns=1_000)
    view.set_line_points(1, line(slope=3.0), columns=1_000)
    view.set_joins(0, np.array([1.0, 5.0]), np.array([1.0, 5.0]))
    view.set_scatter_cache_reserve(lambda _n: True)
    view.set_scatter(2, np.arange(50.0), np.arange(50.0))
    view.set_ranges((0.0, 99.0), (0.0, 99.0), (0.0, 300.0))
    view.grab()
    send_hover(view, [rig.pos(40.0, 40.0)])
    send_click(view, rig.pos(40.0, 40.0))
    view.set_row_marker(10.0)
    view.grab()
    view.set_histogram(np.linspace(0, 10, 11), np.arange(10, dtype=np.int64), log_y=False)
    view.grab()
    counts = np.arange(64, dtype=np.uint32).reshape(8, 8)
    view.set_density(DensitySnapshot(counts, (0.0, 1.0), (0.0, 1.0), False, False, 1, 0, 0, True))
    view.grab()
    view.set_line_points(0, line(), columns=1_000)
    view.set_series([SeriesStyle("a", 0, True, False, "line")])
    view.set_axes(ROW_AXIS, NUMBER, None)
    view.grab()


def test_close_and_deleting_the_host_leave_no_qobject_in_cycles(qtbot: Any) -> None:
    rig = build_rig(lambda c: qtbot.waitUntil(c, timeout=10_000))
    with plot_events():
        rig.host.show()
        qtbot.waitExposed(rig.host)
        settle(rig)
        every_chart(rig)
        gc.collect()
        assert rig.view.close() is True
        assert live_garbage_qobjects() == []
        rig.host.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        del rig
        assert live_garbage_qobjects() == []


def test_every_chart_type_then_deleting_the_host_leaves_no_qobject_in_cycles(
    qtbot: Any,
) -> None:
    rig = build_rig(lambda c: qtbot.waitUntil(c, timeout=10_000))
    with plot_events():
        rig.host.show()
        qtbot.waitExposed(rig.host)
        settle(rig)
        every_chart(rig)
        legend_sample = rig.view._legend.items[0][0]
        send_click(
            rig.view, QPointF(rig.view.mapFromScene(legend_sample.sceneBoundingRect().center()))
        )
        rig.host.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        del rig, legend_sample
        assert live_garbage_qobjects() == []


# =============================================================================================
# the rendered M4 check [CS1]
# =============================================================================================
M4_N = 1 << 20
M4_FRACTIONS = (1.0, 0.1, 0.02)
M4_LIMITS = {"random_walk": 0.015, "noise_spikes": 0.001, "sine_noise": 0.001}
NEGATIVE_MIN = 0.15


def m4_datasets() -> dict[str, NDArray[np.float64]]:
    rng = np.random.default_rng(7)
    n = M4_N
    t = np.arange(n, dtype=np.float64)
    return {
        "random_walk": np.cumsum(rng.standard_normal(n)),
        "noise_spikes": rng.standard_normal(n) + np.where(rng.random(n) < 1e-4, 25.0, 0.0),
        "sine_noise": np.sin(t / 20_000.0) * 10 + rng.standard_normal(n) * 0.5,
    }


def with_neighbours(
    pts: LinePoints, y: NDArray[np.float64], edges: NDArray[np.int64]
) -> LinePoints:
    """The view's M4 points plus the rows just outside the painted columns, so the line enters
    and leaves the plot area as the full drawing does (the probe's layout [CS1])."""
    n = y.shape[0]
    pre = [int(edges[0]) - 1] if int(edges[0]) >= 1 else []
    post = [int(edges[-1])] if int(edges[-1]) < n else []
    rows = np.concatenate([np.asarray(pre, np.int64), pts.rows, np.asarray(post, np.int64)])
    ys = np.concatenate([y[pre], pts.y, y[post]])
    return LinePoints(
        x=rows.astype(np.float64),
        y=ys,
        rows=rows,
        values=ys.copy(),
        x_exact=np.ones(rows.shape[0], dtype=np.bool_),
    )


def rendered_m4(rig: Rig) -> dict[str, Any]:
    """Share of differing lit device pixels per (dataset, view) with device buckets, and with
    one bucket per logical pixel (stride = DPR) when the DPR is above 1."""
    view = rig.view
    view.set_series([SeriesStyle("y", 0, True, False, "line")])
    view.set_grid_lines(False)
    view.set_legend(False)
    strides = [1] if rig.dpr <= 1 else [1, round(rig.dpr)]
    n = M4_N
    t = np.arange(n, dtype=np.float64)
    out: dict[str, Any] = {"dpr": rig.dpr, "cases": []}
    for name, y in m4_datasets().items():
        for frac in M4_FRACTIONS:
            span = (n - 1) * frac
            x0 = (n - 1 - span) / 2
            x1 = x0 + span
            r0, r1 = max(0, math.floor(x0) - 1), min(n, math.ceil(x1) + 2)
            lo, hi = float(np.min(y[r0:r1])), float(np.max(y[r0:r1]))
            pad = (hi - lo) * 0.02
            view.set_ranges((x0, x1), (lo - pad, hi + pad))
            full = plotdriver.render_full(view, t[r0:r1], y[r0:r1])
            for stride in strides:
                grid = view.pixel_grid(stride=stride)
                edges = pixel_edges(x0, x1, grid, n)
                pts = with_neighbours(m4_points(y, edges), y, edges)
                view.set_line_points(0, pts, columns=grid.columns)
                drawn = plotdriver.lit_pixels(view)
                share = plotdriver.differing_share(drawn, full)
                out["cases"].append(
                    {
                        "data": name,
                        "frac": frac,
                        "stride": stride,
                        "share": share,
                        "lit": int(np.count_nonzero(full)),
                        "points": int(pts.x.shape[0]),
                        "columns": grid.columns,
                    }
                )
    return out


def check_rendered_m4(result: dict[str, Any]) -> list[str]:
    lines = []
    for case in result["cases"]:
        text = (
            f"DPR {result['dpr']:.0f} {case['data']} 1/{1 / case['frac']:.0f} stride "
            f"{case['stride']}: {100 * case['share']:.3f} % of {case['lit']:,} lit pixels differ "
            f"({case['points']:,} points, {case['columns']:,} columns)"
        )
        lines.append(text)
        if case["stride"] == 1:
            assert case["share"] <= M4_LIMITS[case["data"]], text
        assert case["lit"] > 1_000, text
    negative = [c["share"] for c in result["cases"] if c["stride"] > 1]
    if result["dpr"] > 1:
        assert negative
        assert min(negative) >= NEGATIVE_MIN, lines
    sys.stderr.write("\n".join(lines) + "\n")
    return lines


def test_rendered_m4_matches_drawing_every_point_at_dpr1(
    make_rig: Callable[..., Rig], record_property: Any
) -> None:
    rig = make_rig()
    result = rendered_m4(rig)
    assert result["dpr"] == 1.0
    lines = check_rendered_m4(result)
    record_property("rendered_m4_dpr1", "; ".join(lines))


def run_child(case: str, tmp: Path) -> dict[str, Any]:
    done = subprocess.run(
        [sys.executable, "-m", "tests.ui.test_plot_view", "--child", case],
        cwd=plotdriver.REPO,
        env=plotdriver.offscreen_env(tmp, scale=2),
        capture_output=True,
        text=True,
        timeout=280,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return result


def test_rendered_m4_matches_drawing_every_point_at_dpr2(
    tmp_path: Path, record_property: Any
) -> None:
    result = run_child("m4", tmp_path)
    assert result["dpr"] == 2.0
    lines = check_rendered_m4(result)
    record_property("rendered_m4_dpr2", "; ".join(lines))


# =============================================================================================
# frames (8.5): strict limits with TINYH5_STRICT_TIMING=1; medians asserted, maxima reported
# =============================================================================================
FRAME_SERIES = 8
CROSSHAIR_POINTS = 4_604


def eight_series(rig: Rig, data: list[NDArray[np.float64]]) -> list[LinePoints]:
    view = rig.view
    view.set_series([SeriesStyle(f"s{i}", i, True, False, "line") for i in range(FRAME_SERIES)])
    n = data[0].shape[0]
    view.set_ranges(
        (0.0, float(n - 1)), (min(float(d.min()) for d in data), max(float(d.max()) for d in data))
    )
    settle(rig)  # the axes size to their new tick texts first
    grid = view.pixel_grid()
    edges = pixel_edges(0.0, float(n - 1), grid, n)
    out = []
    for i, y in enumerate(data):
        pts = m4_points(y, edges)
        view.set_line_points(i, pts, columns=grid.columns)
        out.append(pts)
    return out


def line_frames(rig: Rig, data: list[NDArray[np.float64]]) -> list[float]:
    eight_series(rig, data)
    frame_after(rig)  # warm-up
    return [frame_after(rig)[1] for _ in range(REPEATS)]


def zoom_updates(rig: Rig, data: list[NDArray[np.float64]]) -> list[float]:
    """setData + frame of a zoom update: new ranges and new M4 points for 8 series (computed
    before the clock starts: that is the controller's work), then the frame."""
    view = rig.view
    eight_series(rig, data)
    n = data[0].shape[0]
    updates = []
    for k in range(REPEATS + 1):
        span = (n - 1) * (0.9**k)
        x0 = (n - 1 - span) / 2
        x1 = x0 + span
        lo = min(float(d.min()) for d in data)
        hi = max(float(d.max()) for d in data)
        view.set_ranges((x0, x1), (lo, hi))
        grid = view.pixel_grid()
        edges = pixel_edges(x0, x1, grid, n)
        pts = [m4_points(y, edges) for y in data]
        view.set_ranges((0.0, float(n - 1)), (lo, hi))

        change = zoom_change(view, ((x0, x1), (lo, hi)), pts, grid.columns)
        changed, frame = frame_after(rig, change)
        if k:
            updates.append(changed + frame)
    return updates


def zoom_change(
    view: PlotView,
    ranges: tuple[tuple[float, float], tuple[float, float]],
    pts: list[LinePoints],
    columns: int,
) -> Callable[[], None]:
    """What a zoom update does to the view: the new ranges and every series' new points."""

    def change() -> None:
        view.set_ranges(*ranges)
        for i, p in enumerate(pts):
            view.set_line_points(i, p, columns=columns)

    return change


def crosshair_moves(rig: Rig, data: list[NDArray[np.float64]]) -> list[float]:
    """Pointer move (sent) → the crosshair painted: from before the event to the end of the
    frame that follows it."""
    view = rig.view
    eight_series(rig, data)
    frame_after(rig)
    vb = rig.vb
    rect = vb.sceneBoundingRect()
    out = []
    for k in range(REPEATS * 3):
        scene = QPointF(rect.left() + rect.width() * (0.2 + 0.03 * k), rect.center().y())
        pos = QPointF(view.mapFromScene(scene))
        before = time.perf_counter_ns()
        send_hover(view, [pos])
        started, ms = next_frame(rig, before)
        out.append((started - before) / 1e6 + ms)
    return out


def walk_data(n: int) -> list[NDArray[np.float64]]:
    return [walk(n, seed) for seed in range(FRAME_SERIES)]


def noise_data(n: int, *, offset: float = 2.0) -> list[NDArray[np.float64]]:
    """White noise, the worst case: series ``s`` shifted by ``s * offset`` (RV2's layout: 8
    series side by side; ``offset=0`` stacks them all on one band, every column filled)."""
    rng = np.random.default_rng(11)
    return [rng.standard_normal(n) + s * offset for s in range(FRAME_SERIES)]


def scatter_rig(rig: Rig, n: int) -> None:
    view = rig.view
    view.set_series([SeriesStyle("pts", 0, True, False, "scatter")])
    rng = np.random.default_rng(5)
    view.set_scatter(0, rng.random(n) * 100.0, rng.random(n) * 100.0)
    view.set_ranges((0.0, 100.0), (0.0, 100.0))
    settle(rig)  # the axes size to their new tick texts first


def scatter_frames(rig: Rig, n: int) -> tuple[list[float], list[float]]:
    """Frames that render the cache image again (a pan) and plain repaints (cached)."""
    scatter_rig(rig, n)
    frame_after(rig)
    pans = []
    for k in range(REPEATS):
        shift = 0.5 * (k + 1)
        pan = functools.partial(rig.view.set_ranges, (shift, 100.0 + shift), (0.0, 100.0))
        _, ms = frame_after(rig, pan)
        pans.append(ms)
    cached = [frame_after(rig)[1] for _ in range(REPEATS)]
    return pans, cached


def scatter_hover(rig: Rig, n: int) -> list[float]:
    scatter_rig(rig, n)
    frame_after(rig)
    view = rig.view
    rect = rig.vb.sceneBoundingRect()
    out = []
    for k in range(REPEATS * 3):
        scene = QPointF(
            rect.left() + rect.width() * (0.2 + 0.03 * k), rect.top() + rect.height() * 0.4
        )
        pos = QPointF(view.mapFromScene(scene))
        before = time.perf_counter_ns()
        send_hover(view, [pos])
        started, ms = next_frame(rig, before)
        out.append((started - before) / 1e6 + ms)
    return out


def frames_child() -> dict[str, Any]:
    """DPR 2: line frames (walk, dense noise), zoom updates, scatter frames and hover."""
    out: dict[str, Any] = {}
    gc.collect()
    gc.freeze()
    try:
        for name, fn in (
            ("walk", lambda r: line_frames(r, walk_data(1 << 20))),
            ("noise", lambda r: line_frames(r, noise_data(1 << 20))),
            ("noise_stacked", lambda r: line_frames(r, noise_data(1 << 20, offset=0.0))),
            ("zoom", lambda r: zoom_updates(r, walk_data(1 << 20))),
            ("scatter", lambda r: scatter_frames(r, 200_000)),
            ("scatter_hover", lambda r: scatter_hover(r, 199_999)),
        ):
            rig = child_rig()
            out[name] = fn(rig)
            out["dpr"] = rig.dpr
            free(rig)
    finally:
        gc.unfreeze()
    return out


@pytest.fixture(scope="module")
def dpr2_frames(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return run_child("frames", tmp_path_factory.mktemp("frames"))


def test_line_frames_at_dpr2(dpr2_frames: dict[str, Any], record_property: Any) -> None:
    assert dpr2_frames["dpr"] == 2.0
    walk_ms, noise_ms = dpr2_frames["walk"], dpr2_frames["noise"]
    report(record_property, "line frame, 8 random walks, device buckets, DPR 2", walk_ms)
    report(record_property, "line frame, 8 dense noise, device buckets, DPR 2", noise_ms)
    stacked = dpr2_frames["noise_stacked"]  # reported, not asserted: beyond RV2's layout
    report(record_property, "line frame, 8 dense noise on one band, DPR 2 (reported)", stacked)
    assert statistics.median(walk_ms) <= ui_limit(25)
    assert statistics.median(noise_ms) <= ui_limit(50)


def test_zoom_update_frames(
    make_rig: Callable[..., Rig], dpr2_frames: dict[str, Any], record_property: Any
) -> None:
    rig = make_rig()
    with gc_frozen():
        dpr1 = zoom_updates(rig, walk_data(1 << 20))
    report(record_property, "setData + frame on a zoom update, 8 walks, DPR 1", dpr1)
    report(record_property, "setData + frame on a zoom update, 8 walks, DPR 2", dpr2_frames["zoom"])
    assert statistics.median(dpr1) <= ui_limit(30)
    assert statistics.median(dpr2_frames["zoom"]) <= ui_limit(30)


def test_crosshair_move_to_paint(make_rig: Callable[..., Rig], record_property: Any) -> None:
    rig = make_rig()
    n = CROSSHAIR_POINTS // 4 * 64  # M4 of about 1,150 columns: 4,604 points per series
    with gc_frozen():
        moves = crosshair_moves(rig, walk_data(n))
    points = rig.view._lines[0].pts.x.shape[0]
    assert 4_000 <= points <= 5_200
    report(record_property, f"crosshair move → painted, 8 × {points:,} points, DPR 1", moves)
    assert statistics.median(moves) <= ui_limit(8)


def test_scatter_frame_and_hover_at_dpr2(dpr2_frames: dict[str, Any], record_property: Any) -> None:
    pans, cached = dpr2_frames["scatter"]
    report(record_property, "scatter frame (cache rendered), 200,000 points, DPR 2", pans)
    report(record_property, "scatter frame (cached image), 200,000 points, DPR 2", cached)
    report(
        record_property,
        "scatter hover → painted, 199,999 points, DPR 2",
        dpr2_frames["scatter_hover"],
    )
    assert statistics.median(pans) <= ui_limit(60)
    assert statistics.median(dpr2_frames["scatter_hover"]) <= ui_limit(16.7)


def test_density_and_histogram_updates(make_rig: Callable[..., Rig], record_property: Any) -> None:
    rig = make_rig()
    rng = np.random.default_rng(3)
    grids = [rng.integers(0, 1_000, (1024, 1024)).astype(np.uint32) for _ in range(2)]
    snaps = [
        DensitySnapshot(g, (0.0, 1.0), (0.0, 1.0), False, False, int(g.sum()), 0, 0, True)
        for g in grids
    ]
    rig.view.set_ranges((0.0, 1.0), (0.0, 1.0))
    densities = []
    with gc_frozen():
        for k in range(REPEATS):
            update = functools.partial(rig.view.set_density, snaps[k % 2])
            changed, frame = frame_after(rig, update)
            densities.append(changed + frame)
    edges = np.linspace(0.0, 1.0, 2_401)
    counts = [rng.integers(0, 10_000, 2_400).astype(np.int64) for _ in range(2)]
    rig.view.set_ranges((0.0, 1.0), (0.0, 10_000.0))
    hists = []
    with gc_frozen():
        for k in range(REPEATS):
            bars = functools.partial(rig.view.set_histogram, edges, counts[k % 2], log_y=False)
            changed, frame = frame_after(rig, bars)
            hists.append(changed + frame)
    report(record_property, "density update 1024², DPR 1", densities)
    report(record_property, "histogram 2,400 bins update + frame, DPR 1", hists)
    assert statistics.median(densities) <= ui_limit(30)
    assert statistics.median(hists) <= ui_limit(16)


class gc_frozen:  # noqa: N801  (a context manager used like a function)
    """The collector collected then frozen for the block (rule 44)."""

    def __enter__(self) -> None:
        gc.collect()
        gc.freeze()

    def __exit__(self, *_exc: object) -> None:
        gc.unfreeze()


# =============================================================================================
# child processes (DPR 2, rule 18)
# =============================================================================================
def loop_wait(owner: QObject, condition: Callable[[], bool], timeout_ms: int = 20_000) -> None:
    """Run the event loop until ``condition()`` (a child process has no qtbot). The condition
    is not called again once it held: conditions keep state (:func:`settle` compares each read
    with the one before), and asking once more after the loop raised a timeout at once when
    the view box moved after two equal reads (Windows, CI run 4)."""
    loop = QEventLoop()
    timer = QTimer(owner)
    timer.setInterval(1)
    stop = QTimer(owner)
    stop.setSingleShot(True)
    stop.setInterval(timeout_ms)
    met = [condition()]

    def check() -> None:
        if not met[0] and condition():
            met[0] = True
            loop.quit()

    timer.timeout.connect(check)
    stop.timeout.connect(loop.quit)
    timer.start()
    stop.start()
    if not met[0]:
        loop.exec()
    timer.stop()
    stop.stop()
    timer.deleteLater()
    stop.deleteLater()
    if not met[0]:
        raise TimeoutError(f"the plot did not paint in time ({timeout_ms:,} ms)")


def child_rig() -> Rig:
    holder: list[Rig] = []
    rig = build_rig(lambda c: loop_wait(holder[0].host, c))
    holder.append(rig)
    pg.setConfigOptions(mouseRateLimit=0)  # after the runtime applied 60 (rule 34)
    rig.host.show()
    rig.view.set_ranges((0.0, 10.0), (0.0, 10.0))
    settle(rig)
    return rig


def free(rig: Rig) -> None:
    rig.host.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def m4_child() -> dict[str, Any]:
    rig = child_rig()
    result = rendered_m4(rig)
    free(rig)
    return result


CHILD_CASES: dict[str, Callable[[], dict[str, Any]]] = {"m4": m4_child, "frames": frames_child}


def _child(case: str) -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    result = CHILD_CASES[case]()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    sys.stdout.write(json.dumps(result) + "\n")
    del app
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", required=True, choices=sorted(CHILD_CASES))
    args = parser.parse_args(argv)
    return _child(args.child)


if __name__ == "__main__":
    raise SystemExit(main())

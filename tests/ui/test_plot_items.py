"""The plot's drawn items (contract 4.4.4, 3.4, 6.4, 8.2) [PL9][PL12][PL21][PL22][PL23][RV2]
[TS9][TS12][CS5][CR7].

* ``SeriesCurve``: ``connect="all"`` with the finite check skipped when every point is finite,
  ``connect="finite"`` otherwise; antialiased only below the plot's bucket columns; cosmetic
  1 px pens (dashed on the right axis); ``curve_data`` equals the ``LinePoints`` given (no
  copy, no downsampling [TS9]); ``set_joins`` draws dotted pairs and removes them again.
* ``FastScatter``: ``set_series`` of 200,000 points within ``ui_limit(5)`` ms (rule 44); a
  hover (crosshair) repaint blits the cached device-pixel image and never draws the points
  (spied ``drawPixmapFragments``); points, visibility, range, slot and theme changes render it
  again; a refused reservation draws the points on every repaint; the cached image matches
  drawing the points (identical for separate points, within 8-bit compositing rounding for
  overlapping ones) at DPR 1 here and at DPR 2 in a child process (rule 18); vector mode draws
  circles for SVG.
* ``HistogramBars``: the Log Y floor and empty bins; ``DensityImage``: empty bins transparent,
  the colour map sliced to the theme's ``density_range`` with both ends >= 3:1 against the
  plot background (WCAG 1.4.11) [CS5], its colour bar; ``GridLines`` at the axes' major ticks
  and its frame cost [PL12]; ``Crosshair`` and ``RowMarker``.
* The 18 edge datasets of [TS12] (NaN, NaN ends, all-NaN, ±Inf, empty, one point, constant,
  ±1e308, int64 ±2^62; linear and log Y) through every item without a warning or an error.
* Removing every item leaves no QObject to the cyclic garbage collector [CR7]; a theme switch
  re-applies every colour.

The DPR-2 case runs as ``python -m tests.ui.test_plot_items --child scatter`` in a child process.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
import pytest
import shiboken6
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QEventLoop, QObject, QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from tests.timing import ui_limit
from tests.ui import plotdriver
from tests.ui.plotdriver import curve_data, lit_pixels, plot_curves, plot_events
from tinyh5.core.decimate import LinePoints, aggregate, even_edges, line_points
from tinyh5.services import plot_axes as pa
from tinyh5.services.plot_axes import ROW_AXIS, AxisSpec
from tinyh5.services.plot_types import DensitySnapshot
from tinyh5.ui.plot.axes import PlotAxis, axis_item
from tinyh5.ui.plot.items import (
    DENSITY_TITLE,
    LOG_FLOOR,
    PEN_WIDTH_PX,
    SYMBOL_PX,
    Crosshair,
    DensityImage,
    FastScatter,
    GridLines,
    HistogramBars,
    RowMarker,
    SeriesCurve,
    axis_length_px,
    density_colormap,
    item_pen,
    major_ticks,
)
from tinyh5.ui.plot.theme import DENSITY_COLORMAP, PlotTheme
from tinyh5.ui.plot.viewbox import TinyViewBox
from tinyh5.ui.theme.tokens import DARK, LIGHT

pytestmark = pytest.mark.gui

LIGHT_THEME = PlotTheme.from_tokens(LIGHT, dark=False)
DARK_THEME = PlotTheme.from_tokens(DARK, dark=True)
THEMES = {"light": LIGHT_THEME, "dark": DARK_THEME}
NUMBER = AxisSpec("number", "y")
REPEATS = 7  # rule 44: at least 5
VIEWBOX_LIMIT = 1e307  # pyqtgraph's default ViewBox limits (M4_WAVE_1, section 3)


# ---------------------------------------------------------------------------------------------
# a shown plot
# ---------------------------------------------------------------------------------------------
@dataclass
class Plot:
    host: QWidget
    pw: Any
    vb: TinyViewBox
    pi: Any
    bottom: PlotAxis
    left: PlotAxis
    theme: PlotTheme
    keep: list[Any] = field(default_factory=list)

    def set_ranges(self, x: tuple[float, float], y: tuple[float, float]) -> None:
        self.vb.setRange(xRange=x, yRange=y, padding=0)

    def grab(self) -> QImage:
        return QImage(self.pw.grab().toImage())

    @property
    def dpr(self) -> float:
        return float(self.pw.devicePixelRatioF())

    def device_pixel(
        self, image: QImage, x: float, y: float, *, dx: int = 0, dy: int = 0
    ) -> tuple[int, int, int]:
        """The colour of ``image`` (a grab) at the device pixel of data point ``(x, y)``,
        shifted by ``(dx, dy)`` device pixels."""
        pos = plotdriver.viewport_pos(self.pw, x, y) + QPointF(self.pw.viewport().pos())
        c = image.pixelColor(int(pos.x() * self.dpr) + dx, int(pos.y() * self.dpr) + dy)
        return c.red(), c.green(), c.blue()


def build_plot(*, theme: PlotTheme = LIGHT_THEME, size: tuple[int, int] = (800, 600)) -> Plot:
    host = QWidget()
    plotdriver.ensure_ready(host)
    vb = TinyViewBox()
    bottom = axis_item(ROW_AXIS, "bottom", theme=theme)
    left = axis_item(NUMBER, "left", theme=theme)
    pw = pg.PlotWidget(
        viewBox=vb,
        enableMenu=False,
        background=theme.background,
        axisItems={"bottom": bottom, "left": left},
    )
    pi = pw.getPlotItem()
    pi.hideButtons()
    pw.scene().contextMenu = []
    QVBoxLayout(host).addWidget(pw)
    host.resize(*size)
    return Plot(host, pw, vb, pi, bottom, left, theme)


def settle(plot: Plot, wait: Callable[[Callable[[], bool]], None]) -> None:
    """Painted, and the view box no longer moves (axes size themselves to their tick labels
    after the first paints)."""
    last: list[Any] = [None]

    def settled() -> bool:
        plot.pw.grab()
        rect = plot.vb.sceneBoundingRect()
        same = rect == last[0]
        last[0] = rect
        return same and rect.width() > 100

    wait(settled)
    plot.set_ranges((0.0, 10.0), (0.0, 10.0))


@pytest.fixture
def make_plot(qtbot: Any) -> Iterator[Callable[..., Plot]]:
    with plot_events():

        def make(**kwargs: Any) -> Plot:
            plot = build_plot(**kwargs)
            qtbot.addWidget(plot.host)  # the host, never the PlotWidget [PL27]
            plot.host.show()
            qtbot.waitExposed(plot.host)
            settle(plot, lambda cond: qtbot.waitUntil(cond, timeout=5_000))
            return plot

        yield make


@pytest.fixture
def plot(make_plot: Callable[..., Plot]) -> Plot:
    return make_plot()


def rgb(image: QImage) -> NDArray[np.int16]:
    img = image.convertToFormat(QImage.Format.Format_RGB32)
    w, h = img.width(), img.height()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8, count=img.bytesPerLine() * h)
    return (
        raw.reshape(h, img.bytesPerLine())[:, : w * 4]
        .reshape(h, w, 4)[:, :, 2::-1]
        .astype(np.int16)
    )


def wcag(color: QColor | tuple[int, int, int], background: QColor) -> float:
    """WCAG 2.2 contrast ratio of two sRGB colours."""

    def lum(c: tuple[int, int, int]) -> float:
        def lin(v: int) -> float:
            s = v / 255
            return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

        r, g, b = (lin(v) for v in c)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    a = (color.red(), color.green(), color.blue()) if isinstance(color, QColor) else color
    b = (background.red(), background.green(), background.blue())
    hi, lo = max(lum(a), lum(b)), min(lum(a), lum(b))
    return (hi + 0.05) / (lo + 0.05)


def points(x: NDArray[Any], y: NDArray[Any]) -> LinePoints:
    """Raw points as ``LinePoints`` (every x exact)."""
    xf = np.asarray(x, dtype=np.float64)
    return LinePoints(
        x=xf,
        y=np.asarray(y, dtype=np.float64),
        rows=np.arange(xf.shape[0], dtype=np.int64),
        values=np.asarray(y, dtype=np.float64),
        x_exact=np.ones(xf.shape[0], dtype=np.bool_),
    )


def walk_points(n: int = 100_000, buckets: int = 800, *, bad: bool = False) -> LinePoints:
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.standard_normal(n))
    if bad:
        y[1_000:1_010] = np.nan
        y[5_000] = np.inf
    return line_points(aggregate(y, 0, even_edges(0, n, buckets)))


class PainterSpy:
    """Counts calls of a ``QPainter`` method made from Python, by the painter's device type
    (``QImage``: into the scatter's cache image; anything else: onto the widget)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        self.image = 0
        self.widget = 0
        self.items = 0
        original = getattr(QPainter, name)

        def spy(painter: QPainter, *args: Any) -> Any:
            if isinstance(painter.device(), QImage):
                self.image += 1
            else:
                self.widget += 1
            if len(args) >= 2 and isinstance(args[1], int):
                self.items += args[1]
            return original(painter, *args)

        monkeypatch.setattr(QPainter, name, spy)


def timed_median(fn: Callable[[], object], repeats: int = REPEATS) -> tuple[float, float]:
    """Median and max wall ms of ``fn`` with the collector frozen (rule 44)."""
    gc.collect()
    gc.freeze()
    try:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
    finally:
        gc.unfreeze()
    return statistics.median(times), max(times)


def opt(item: Any, key: str) -> Any:
    """``item.opts[key]`` (a call, so the type checker does not narrow it between asserts)."""
    return item.opts[key]


def now(obj: Any, name: str) -> Any:
    """``obj.name`` read now (a call: no narrowing between asserts)."""
    return getattr(obj, name)


def snapshot(
    counts: NDArray[np.uint32],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    *,
    log_y: bool = False,
) -> DensitySnapshot:
    return DensitySnapshot(counts, x_range, y_range, False, log_y, int(counts.sum()), 0, 0, True)


# ============================================================================== SeriesCurve
def test_item_pen_is_cosmetic_and_one_pixel() -> None:
    pen = item_pen(QColor("#123456"), Qt.PenStyle.DashLine)
    assert pen.isCosmetic()
    assert pen.width() == PEN_WIDTH_PX == 1
    assert pen.style() == Qt.PenStyle.DashLine
    assert pen.color() == QColor("#123456")


def test_series_curve_connect_mode_and_antialias_rule(plot: Plot) -> None:
    curve = SeriesCurve(0, plot.theme)
    plot.vb.addItem(curve)
    pts = walk_points()
    n = pts.x.shape[0]
    curve.set_points(pts, columns=800)
    assert opt(curve, "connect") == "all"
    assert opt(curve, "skipFiniteCheck") is True
    assert opt(curve, "antialias") is False  # 3,200 points >= 800 bucket columns (rule 27)
    curve.set_points(pts, columns=n + 1)
    assert opt(curve, "antialias") is True  # fewer points than columns (a sparse raw view)
    curve.set_points(walk_points(bad=True), columns=800)
    assert opt(curve, "connect") == "finite"  # NaN breaks the line [PL10]
    assert opt(curve, "skipFiniteCheck") is False
    y = np.arange(10.0)
    y[4] = np.inf  # ±Inf alone also breaks it [DC10]
    curve.set_points(points(np.arange(10.0), y), columns=800)
    assert opt(curve, "connect") == "finite"
    x = np.arange(10.0)
    x[3] = np.nan  # a row without an X position
    curve.set_points(points(x, np.arange(10.0)), columns=800)
    assert opt(curve, "connect") == "finite"
    curve.set_points(points(np.empty(0), np.empty(0)), columns=800)
    assert opt(curve, "connect") == "all"
    plot.grab()


def test_series_curve_pens_slots_and_themes(plot: Plot) -> None:
    curve = SeriesCurve(2, LIGHT_THEME)
    pen = opt(curve, "pen")
    assert pen.isCosmetic()
    assert pen.width() == 1
    assert pen.style() == Qt.PenStyle.SolidLine
    assert pen.color() == LIGHT_THEME.series[2]
    assert curve.slot == 2
    assert not curve.dashed
    right = SeriesCurve(5, LIGHT_THEME, dashed=True)  # a right-axis series (5.2)
    assert opt(right, "pen").style() == Qt.PenStyle.DashLine
    right.set_dashed(False)
    assert opt(right, "pen").style() == Qt.PenStyle.SolidLine
    curve.set_slot(6, DARK_THEME)
    assert opt(curve, "pen").color() == DARK_THEME.series[6]
    curve.apply_theme(LIGHT_THEME)  # the slot follows the series (7 #8)
    assert opt(curve, "pen").color() == LIGHT_THEME.series[6]
    with pytest.raises(ValueError, match="slot 8"):
        SeriesCurve(8, LIGHT_THEME)
    mismatched = LinePoints(
        x=np.arange(3.0),
        y=np.arange(4.0),
        rows=np.arange(3, dtype=np.int64),
        values=np.arange(3.0),
        x_exact=np.ones(3, dtype=np.bool_),
    )
    with pytest.raises(ValueError, match="differ in length"):
        curve.set_points(mismatched, columns=1)


def test_curve_data_equals_the_line_points_given(plot: Plot) -> None:
    """What pyqtgraph draws is exactly the arrays given, also after a zoom [TS9]."""
    curve = SeriesCurve(1, plot.theme)
    plot.vb.addItem(curve)
    pts = walk_points(bad=True)
    curve.set_points(pts, columns=800)
    plot.set_ranges((0.0, 100_000.0), (-500.0, 500.0))
    plot.grab()
    x, y = curve_data(plot.pw, 0)
    assert np.array_equal(x, pts.x)
    assert np.array_equal(y, pts.y, equal_nan=True)
    gx, gy = curve.getData()
    assert np.shares_memory(gx, pts.x)  # not copied
    assert np.shares_memory(gy, pts.y)
    plot.set_ranges((40_000.0, 40_500.0), (-50.0, 50.0))  # no clipping, no downsampling
    plot.grab()
    x2, y2 = curve_data(plot.pw, 0)
    assert np.array_equal(x2, pts.x)
    assert np.array_equal(y2, pts.y, equal_nan=True)
    assert plot_curves(plot.pw) == [curve]  # the joins child is not a separate curve


def lit_band(plot: Plot, x0: float, x1: float, y: float) -> NDArray[np.bool_]:
    """Lit device pixels of the plot along data y ``y`` from ``x0`` to ``x1`` (two device
    pixels in from each end; three rows around ``y``, any of them lit): the pixels of a
    horizontal line there and nothing else (axis tick marks reach into the view box)."""
    lit = lit_pixels(plot.pw)
    left, top, _, _ = plotdriver.device_rect(plot.pw)
    offset = QPointF(plot.pw.viewport().pos())
    a = (plotdriver.viewport_pos(plot.pw, x0, y) + offset) * plot.dpr
    b = (plotdriver.viewport_pos(plot.pw, x1, y) + offset) * plot.dpr
    row = int(a.y()) - top
    band = lit[max(row - 1, 0) : row + 2, int(a.x()) - left + 2 : int(b.x()) - left - 2]
    return np.asarray(band.any(axis=0))


def test_set_joins_draws_a_dotted_pen(plot: Plot) -> None:
    curve = SeriesCurve(1, plot.theme)
    plot.vb.addItem(curve)
    assert curve.joins() is None
    curve.set_joins(np.array([1.0, 9.0]), np.array([5.0, 5.0]))
    joins = curve.joins()
    assert joins is not None
    assert joins.parentItem() is curve
    pen = opt(joins, "pen")
    assert pen.style() == Qt.PenStyle.DotLine
    assert pen.isCosmetic()
    assert pen.width() == 1
    assert pen.color() == plot.theme.series[1]
    assert opt(joins, "connect") == "pairs"
    dotted = lit_band(plot, 1.0, 9.0, 5.0)
    share = float(dotted.mean())
    runs = int(np.count_nonzero(np.diff(dotted.astype(np.int8)) == 1))
    assert 0.2 < share < 0.8, share  # dots, not a solid line
    assert runs >= 20, runs
    # the same segment as data is solid
    curve.set_points(points(np.array([1.0, 9.0]), np.array([5.0, 5.0])), columns=800)
    curve.set_joins(np.empty(0), np.empty(0))  # empty arrays remove the joins
    assert not joins.isVisible()
    assert lit_band(plot, 1.0, 9.0, 5.0).all()
    curve.set_points(points(np.empty(0), np.empty(0)), columns=800)
    assert not lit_band(plot, 1.0, 9.0, 5.0).any()  # the joins are gone too
    curve.set_slot(4, plot.theme)
    curve.set_joins(np.array([1.0, 2.0]), np.array([3.0, 3.0]))
    assert joins.isVisible()
    assert opt(joins, "pen").color() == plot.theme.series[4]
    assert opt(joins, "pen").style() == Qt.PenStyle.DotLine
    with pytest.raises(ValueError, match="pairs"):
        curve.set_joins(np.arange(3.0), np.arange(3.0))
    with pytest.raises(ValueError, match="differ in length"):
        curve.set_joins(np.arange(2.0), np.arange(4.0))


# ============================================================================== FastScatter
def scatter_data(n: int, seed: int = 3) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, n)
    y = rng.uniform(0.0, 10.0, n)
    return x, y


def test_fast_scatter_set_series_of_200000_points(
    plot: Plot, record_property: Callable[[str, object], None]
) -> None:
    """``set_series`` keeps the arrays and does no pass over them: ``ui_limit(5)`` ms at
    200,000 points (PL21 measured 0.8 ms with a bounds pass) [rule 44]."""
    scatter = FastScatter(plot.theme)
    plot.vb.addItem(scatter, ignoreBounds=True)
    x, y = scatter_data(200_000)
    median, worst = timed_median(lambda: scatter.set_series(0, x, y, 0))
    record_property("set_series_200k_ms", {"median": median, "max": worst})
    assert median <= ui_limit(5.0), (median, worst)
    sx, sy, slot, visible = scatter.series(0) or (None, None, None, None)
    assert sx is x
    assert sy is y
    assert (slot, visible) == (0, True)


def test_hover_repaints_draw_the_cached_image_not_the_points(
    plot: Plot, monkeypatch: pytest.MonkeyPatch
) -> None:
    scatter = FastScatter(plot.theme)
    plot.vb.addItem(scatter, ignoreBounds=True)
    x, y = scatter_data(50_000)
    scatter.set_series(0, x, y, 0)
    scatter.set_series(1, y, x, 3)
    cross = Crosshair(plot.vb, plot.theme)
    spy = PainterSpy(monkeypatch, "drawPixmapFragments")
    plot.grab()
    assert now(scatter, "cache_renders") == 1
    assert (now(spy, "image"), now(spy, "widget")) == (
        2,
        0,
    )  # one call per series, into the cache image
    image = now(scatter, "cache_image")
    assert image is not None
    assert image.format() == QImage.Format.Format_ARGB32_Premultiplied
    rect = plot.vb.sceneBoundingRect()
    pad = math.ceil(SYMBOL_PX * plot.dpr / 2) + 1
    assert rect.width() * plot.dpr <= image.width() <= rect.width() * plot.dpr + 2 * pad + 2
    assert rect.height() * plot.dpr <= image.height() <= rect.height() * plot.dpr + 2 * pad + 2
    for k in range(12):  # hover: the crosshair moves, the scatter repaints from its image
        cross.move(0.5 + 0.7 * k, 9.0 - 0.6 * k)
        plot.grab()
    assert now(scatter, "cache_renders") == 1
    assert (now(spy, "image"), now(spy, "widget")) == (2, 0)
    assert now(scatter, "direct_paints") == 0
    plot.set_ranges((1.0, 9.0), (1.0, 9.0))  # the view range: render again
    plot.grab()
    assert now(scatter, "cache_renders") == 2
    scatter.set_visible(1, False)  # visibility
    plot.grab()
    assert now(scatter, "cache_renders") == 3
    assert now(spy, "image") == 2 + 2 + 1
    scatter.set_series(0, x[:100], y[:100], 5)  # points and slot
    plot.grab()
    assert now(scatter, "cache_renders") == 4
    scatter.apply_theme(DARK_THEME)  # theme
    plot.grab()
    assert now(scatter, "cache_renders") == 5
    plot.grab()
    plot.grab()
    assert now(scatter, "cache_renders") == 5
    assert now(spy, "widget") == 0


def test_the_same_points_again_keep_the_cached_image(plot: Plot) -> None:
    """The panel pushes every series again on a full sync: the same arrays in the same slot
    keep the cached image (P4 rendered 200,000 points a second time for nothing, 70-110 ms on
    CI's Windows runner); another slot or other arrays render again."""
    scatter = FastScatter(plot.theme)
    plot.vb.addItem(scatter, ignoreBounds=True)
    x, y = scatter_data(50_000)
    scatter.set_series(0, x, y, 0)
    plot.grab()
    assert now(scatter, "cache_renders") == 1
    scatter.set_series(0, x, y, 0)
    plot.grab()
    assert now(scatter, "cache_renders") == 1
    scatter.set_series(0, x, y, 2)
    plot.grab()
    assert now(scatter, "cache_renders") == 2
    scatter.set_series(0, x.copy(), y, 2)  # equal values in a new array: drawn again
    plot.grab()
    assert now(scatter, "cache_renders") == 3


def test_a_refused_reservation_draws_the_points(
    plot: Plot, monkeypatch: pytest.MonkeyPatch
) -> None:
    scatter = FastScatter(plot.theme)
    plot.vb.addItem(scatter, ignoreBounds=True)
    x, y = scatter_data(20_000)
    scatter.set_series(0, x, y, 0)
    scatter.set_series(2, y, x, 1)
    asked: list[int] = []

    def refuse(nbytes: int) -> bool:
        asked.append(nbytes)
        return False

    scatter.set_cache_reserve(refuse)
    spy = PainterSpy(monkeypatch, "drawPixmapFragments")
    for _ in range(3):
        plot.grab()
    assert now(scatter, "cache_image") is None
    assert now(scatter, "direct_paints") == 3
    assert (now(spy, "image"), now(spy, "widget")) == (0, 6)  # the points, on every repaint
    assert len(asked) == 1  # asked once per image size, not per repaint
    assert asked[0] > 0
    assert asked[0] % 4 == 0  # 4 bytes per device pixel
    granted: list[int] = []

    def grant(nbytes: int) -> bool:
        granted.append(nbytes)
        return True

    scatter.set_cache_reserve(grant)
    plot.grab()
    plot.grab()
    image = now(scatter, "cache_image")
    assert image is not None
    assert granted == [4 * image.width() * image.height()] == [asked[0]]
    assert now(spy, "image") == 2  # rendered once
    assert now(spy, "widget") == 6
    scatter.remove_series(0)
    assert granted[-1] != 0
    scatter.remove_series(2)  # no series left: the image goes back
    assert granted[-1] == 0
    assert now(scatter, "cache_image") is None
    scatter.remove_series(7)  # unknown series: nothing happens
    scatter.set_visible(7, False)


def scatter_equivalence(plot: Plot) -> dict[str, Any]:
    """Grabs of the plot with the cache image and with the points drawn directly, for points
    that never overlap and for 20,000 random ones."""
    scatter = FastScatter(plot.theme)
    plot.vb.addItem(scatter, ignoreBounds=True)
    grid = np.arange(0.25, 10.0, 0.5)  # 20 x 20 symbols, 0.5 units (> 20 px) apart
    gx, gy = np.meshgrid(grid, grid)
    cases = {
        "sparse": (gx.ravel(), gy.ravel()),
        "dense": scatter_data(20_000, seed=9),
        "edge": (np.array([0.0, 10.0, 0.0, 10.0, 5.0]), np.array([0.0, 0.0, 10.0, 10.0, 10.0])),
    }
    out: dict[str, Any] = {"dpr": plot.dpr}
    for name, (x, y) in cases.items():
        scatter.set_cache_reserve(None)
        scatter.set_series(0, x, y, 0)
        cached = rgb(plot.grab())
        image = now(scatter, "cache_image")
        assert image is not None
        scatter.set_cache_reserve(lambda _n: False)
        direct = rgb(plot.grab())
        diff = np.abs(cached - direct).max(axis=2)
        out[name] = {
            "differing": int(np.count_nonzero(diff)),
            "max": int(diff.max()),
            "image": [image.width(), image.height()],
            "renders": now(scatter, "cache_renders"),
            "direct": now(scatter, "direct_paints"),
        }
    rect = plot.vb.sceneBoundingRect()
    out["view_device"] = [rect.width() * plot.dpr, rect.height() * plot.dpr]
    return out


def check_equivalence(result: dict[str, Any]) -> None:
    for name in ("sparse", "edge"):  # separate symbols, also straddling the view's edges
        assert result[name]["differing"] == 0, result
    assert result["dense"]["max"] <= 3, result  # overlaps: 8-bit compositing rounding only
    w, h = result["sparse"]["image"]
    vw, vh = result["view_device"]
    pad = 2 * (math.ceil(SYMBOL_PX * result["dpr"] / 2) + 1) + 2
    assert vw <= w <= vw + pad
    assert vh <= h <= vh + pad


def test_cached_image_matches_drawing_the_points_at_dpr1(plot: Plot) -> None:
    result = scatter_equivalence(plot)
    assert result["dpr"] == 1.0
    check_equivalence(result)


def test_vector_mode_draws_circles(plot: Plot, monkeypatch: pytest.MonkeyPatch) -> None:
    scatter = FastScatter(plot.theme)
    plot.vb.addItem(scatter, ignoreBounds=True)
    x = np.array([1.0, 2.0, 3.0, 50.0, np.nan, 4.0])  # one outside the view, one NaN
    y = np.array([1.0, 2.0, 3.0, 5.0, 5.0, np.inf])
    scatter.set_series(0, x, y, 2)
    plot.grab()
    renders = now(scatter, "cache_renders")
    ellipses = PainterSpy(monkeypatch, "drawEllipse")
    fragments = PainterSpy(monkeypatch, "drawPixmapFragments")
    scatter.set_vector_mode(True)
    plot.grab()
    assert now(ellipses, "widget") == 3  # the three finite points inside the view
    assert fragments.widget + fragments.image == 0
    assert now(scatter, "cache_renders") == renders
    scatter.set_vector_mode(False)
    plot.grab()
    assert now(scatter, "cache_renders") == renders  # the image is still valid
    assert now(ellipses, "widget") == 3


def test_fast_scatter_validates(plot: Plot) -> None:
    scatter = FastScatter(plot.theme)
    plot.keep.append(scatter)
    with pytest.raises(ValueError, match="differ in length"):
        scatter.set_series(0, np.arange(3.0), np.arange(4.0), 0)
    with pytest.raises(ValueError, match="slot 8"):
        scatter.set_series(0, np.arange(3.0), np.arange(3.0), 8)
    with pytest.raises(ValueError, match="negative"):
        scatter.set_series(-1, np.arange(3.0), np.arange(3.0), 0)
    with pytest.raises(ValueError, match="one-dimensional"):
        scatter.set_series(0, np.zeros((2, 2)), np.zeros((2, 2)), 0)
    with pytest.raises(ValueError, match="symbol_px"):
        FastScatter(plot.theme, symbol_px=0.0)
    assert scatter.series(0) is None
    assert scatter.boundingRect().isEmpty()  # nothing to draw: no area


# ============================================================================== histogram
def test_histogram_bars_log_floor_and_zero_bins(plot: Plot) -> None:
    bars = HistogramBars(2, plot.theme)
    plot.vb.addItem(bars)
    edges = np.linspace(0.0, 10.0, 11)
    counts = np.array([0, 1, 10, 100, 0, 5, 0, 0, 2, 1_000], dtype=np.int64)
    keep = counts > 0
    bars.set_bins(edges, counts, log_y=False)
    x0, x1, y0, y1 = bars.bars()
    assert np.array_equal(x0, edges[:-1][keep])
    assert np.array_equal(x1, edges[1:][keep])
    assert np.array_equal(y0, np.zeros(int(keep.sum())))
    assert np.array_equal(y1, counts[keep].astype(np.float64))
    bars.set_bins(edges, counts, log_y=True)
    x0, x1, y0, y1 = bars.bars()
    assert np.array_equal(y0, np.full(int(keep.sum()), LOG_FLOOR))
    assert np.array_equal(y1, np.log10(counts[keep].astype(np.float64)))
    assert LOG_FLOOR == -0.3
    assert y1.min() == 0.0  # a bin of one value keeps the height 0.3 above the floor
    plot.set_ranges((0.0, 10.0), (-0.5, 3.5))
    image = plot.grab()
    brush = opt(bars, "brush").color()
    assert brush == plot.theme.series[2]
    for k, count in enumerate(counts):  # bin centres just above the floor
        colour = plot.device_pixel(image, k + 0.5, -0.2)
        if count:
            assert colour == (brush.red(), brush.green(), brush.blue()), k
        else:  # empty bins draw nothing
            bg = plot.theme.background
            assert colour == (bg.red(), bg.green(), bg.blue()), k
    bars.set_slot(5, DARK_THEME)
    assert opt(bars, "brush").color() == DARK_THEME.series[5]
    bars.apply_theme(LIGHT_THEME)
    assert opt(bars, "brush").color() == LIGHT_THEME.series[5]
    bars.set_bins(edges, np.zeros(10, dtype=np.int64), log_y=True)  # all empty: no bars
    assert bars.bars()[0].size == 0
    plot.grab()
    with pytest.raises(ValueError, match="edges do not bound"):
        bars.set_bins(edges, counts[:5], log_y=False)
    with pytest.raises(ValueError, match="integer"):
        bars.set_bins(edges, counts.astype(np.float64), log_y=False)


# ============================================================================== density
def test_density_colour_map_is_viridis_sliced_with_both_ends_at_3_to_1() -> None:
    viridis = pg.colormap.get(DENSITY_COLORMAP)
    for name, theme in THEMES.items():
        cmap = density_colormap(theme)
        lo, hi = theme.density_range
        ends = cmap.map(np.array([0.0, 1.0]), mode=pg.ColorMap.BYTE)
        want = viridis.map(np.array([lo, hi]), mode=pg.ColorMap.BYTE)
        assert np.array_equal(ends, want), name
        for rgba in ends:  # WCAG 1.4.11: graphics >= 3:1 against the plot background [CS5]
            assert wcag((int(rgba[0]), int(rgba[1]), int(rgba[2])), theme.background) >= 3.0, name
        lut = cmap.getLookupTable(0.0, 1.0, 64, alpha=False)
        for rgb_ in lut:  # every colour between the ends too
            assert wcag((int(rgb_[0]), int(rgb_[1]), int(rgb_[2])), theme.background) >= 3.0


@pytest.mark.parametrize("name", sorted(THEMES))
def test_density_image_zeros_are_transparent(make_plot: Callable[..., Plot], name: str) -> None:
    theme = THEMES[name]
    plot = make_plot(theme=theme)
    density = DensityImage(plot.pi, theme)
    counts = np.array(
        [[0, 1, 10, 0, 100, 1_000], [5, 0, 0, 2, 0, 0], [0, 0, 7, 0, 0, 1], [1, 0, 0, 0, 0, 0]],
        dtype=np.uint32,
    )
    snap = DensitySnapshot(counts, (0.0, 6.0), (0.0, 4.0), False, False, 1_131, 0, 0, True)
    density.set_counts(snap)
    data = density.image.image
    assert data.dtype == np.float32
    assert np.array_equal(np.isnan(data), counts == 0)
    positive = counts > 0
    assert np.array_equal(data[positive], np.log10(counts[positive]).astype(np.float32))
    assert density.levels() == (0.0, 3.0)
    assert density.image.isVisible()
    plot.set_ranges((0.0, 6.0), (0.0, 4.0))
    plot.grab()
    image = plot.grab()
    bg = (theme.background.red(), theme.background.green(), theme.background.blue())
    lut = density.color_map().getLookupTable(0.0, 1.0, 256, alpha=False)
    for iy in range(counts.shape[0]):
        for ix in range(counts.shape[1]):
            colour = plot.device_pixel(image, ix + 0.5, iy + 0.5)  # row iy is y bin iy
            if counts[iy, ix] == 0:
                assert colour == bg, (iy, ix)
            else:
                assert colour != bg, (iy, ix)
                assert wcag(colour, theme.background) >= 3.0, (iy, ix, colour)
    one = np.array(plot.device_pixel(image, 1.5, 0.5))  # a bin of one row: the bottom colour
    assert np.abs(one - lut[0].astype(int)).max() <= 2, (one, lut[0])
    top = np.array(plot.device_pixel(image, 5.5, 0.5))  # the largest count: the top colour
    assert np.abs(top - lut[-1].astype(int)).max() <= 2, (top, lut[-1])
    bar = density.color_bar
    assert bar.interactive is False
    assert bar.region is None
    assert bar.colorMapMenu is False  # pyqtgraph's colour-map menu never appears (rule 27)
    assert DENSITY_TITLE in bar.getAxis("left").labelString()
    ticks = bar.axis._tickLevels  # set by DensityImage: counts at their log10 positions
    assert [t for t, _ in ticks[0]] == [0.0, 1.0, 2.0, 3.0]
    assert [s for _, s in ticks[0]] == ["1", "10", "100", "1,000"]
    density.set_counts(  # all empty: nothing drawn
        snapshot(np.zeros((4, 6), np.uint32), (0.0, 6.0), (0.0, 4.0))
    )
    assert not density.image.isVisible()
    density.set_counts(  # a grid of one row in one bin: levels (0, 1), bottom colour
        snapshot(np.eye(2, dtype=np.uint32), (0.0, 6.0), (0.0, 4.0))
    )
    assert density.levels() == (0.0, 1.0)
    density.set_counts(  # ranges that are not finite and wide: hidden
        DensitySnapshot(counts, (-1e308, 1e308), (0.0, 4.0), False, False, 1, 0, 0, True)
    )
    assert not density.image.isVisible()
    density.remove()
    assert density.image.scene() is None
    assert bar.scene() is None
    density.remove()  # idempotent
    plot.grab()


def test_density_theme_switch_reslices_the_colour_map(plot: Plot) -> None:
    density = DensityImage(plot.pi, LIGHT_THEME)
    density.apply_theme(DARK_THEME)
    want = density_colormap(DARK_THEME).getLookupTable(0.0, 1.0, 8, alpha=False)
    got = density.color_map().getLookupTable(0.0, 1.0, 8, alpha=False)
    assert np.array_equal(got, want)
    assert density.color_bar.colorMap() is density.color_map()
    assert density.color_bar.getAxis("right").pen().color() == DARK_THEME.axis
    density.remove()


# ============================================================================== grid lines
def test_grid_lines_follow_the_major_ticks(make_plot: Callable[..., Plot]) -> None:
    plot = make_plot(size=(1200, 800))
    grid = GridLines(plot.theme, x_axis=plot.bottom, y_axis=plot.left)
    plot.vb.addItem(grid, ignoreBounds=True)
    plot.set_ranges((0.0, 1000.0), (-10.0, 10.0))
    image = plot.grab()
    xs, ys = grid.lines()
    for axis, values in ((plot.bottom, xs), (plot.left, ys)):
        size = axis_length_px(axis)
        assert size > 100
        assert values == axis.tickValues(axis.range[0], axis.range[1], size)[0][1]
        assert values == major_ticks(axis)
    assert len(xs) >= 3
    assert len(ys) >= 3
    colour = plot.theme.grid
    want = (colour.red(), colour.green(), colour.blue())
    for v in xs:  # an aliased 1 px line lands on the pixel its coordinate rounds to
        if 0.0 < v < 1000.0:
            near = {plot.device_pixel(image, v, 3.3, dx=d) for d in (-1, 0, 1)}
            assert want in near, v
    for v in ys:
        if -10.0 < v < 10.0:
            near = {plot.device_pixel(image, 333.3, v, dy=d) for d in (-1, 0, 1)}
            assert want in near, v
    assert grid.zValue() < 0  # under the data
    plot.left.set_log(True)  # log axis: lines at decades of the log10 coordinates
    plot.set_ranges((0.0, 1000.0), (-3.0, 3.0))
    plot.grab()
    assert grid.lines()[1] == major_ticks(plot.left)
    assert all(v == int(v) for v in grid.lines()[1])
    grid.set_axes(None, None)
    assert grid.lines() == ([], [])
    plot.grab()
    grid.apply_theme(DARK_THEME)
    assert grid._pen.color() == DARK_THEME.grid


def test_grid_lines_frame_cost(
    make_plot: Callable[..., Plot],
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """The grid's own paint at 1200 x 800 within ``ui_limit(0.93)`` ms: PL12 measured the whole
    frame of a curve with this custom grid at 0.93 ms (6.6 ms with pyqtgraph's axis grid)."""
    plot = make_plot(size=(1200, 800))
    grid = GridLines(plot.theme, x_axis=plot.bottom, y_axis=plot.left)
    plot.vb.addItem(grid, ignoreBounds=True)
    curve = SeriesCurve(0, plot.theme)
    plot.vb.addItem(curve)
    curve.set_points(walk_points(), columns=1100)
    plot.set_ranges((0.0, 100_000.0), (-500.0, 500.0))
    plot.grab()
    times: list[float] = []
    original = GridLines.paint

    def timed(self: GridLines, p: QPainter, *args: object) -> None:
        t0 = time.perf_counter()
        original(self, p, *args)
        times.append((time.perf_counter() - t0) * 1e3)

    monkeypatch.setattr(GridLines, "paint", timed)
    frame_median, frame_max = timed_median(plot.pw.grab, repeats=9)
    assert len(times) == 9
    median, worst = statistics.median(times), max(times)
    record_property(
        "grid_paint_ms", {"median": median, "max": worst, "frame": [frame_median, frame_max]}
    )
    assert median <= ui_limit(0.93), (median, worst)


# ============================================================================== markers
def test_crosshair_follows_and_never_takes_input(
    plot: Plot, monkeypatch: pytest.MonkeyPatch
) -> None:
    cross = Crosshair(plot.vb, plot.theme)
    v, h = cross.lines()
    assert v.parentItem() is plot.vb.childGroup  # added with ignoreBounds (not in addedItems)
    assert h.parentItem() is plot.vb.childGroup
    assert not now(cross, "visible")
    assert now(cross, "position") is None
    for line in (v, h):
        assert line.acceptedMouseButtons() == Qt.MouseButton.NoButton
        assert not line.acceptHoverEvents()
        assert not line.movable
        assert line.pen.isCosmetic()
        assert line.pen.width() == 1
        assert line.pen.color() == plot.theme.crosshair
        assert line.zValue() > 0
    cross.move(3.0, 4.0)
    assert now(cross, "visible")
    assert now(cross, "position") == (3.0, 4.0)
    assert (v.value(), h.value()) == (3.0, 4.0)
    moves: list[Any] = []
    original = pg.InfiniteLine.setPos

    def counting(line: Any, pos: Any) -> None:
        moves.append(pos)
        original(line, pos)

    monkeypatch.setattr(pg.InfiniteLine, "setPos", counting)
    cross.move(3.0, 4.0)  # the same position: nothing to do
    assert moves == []
    cross.move(5.0, math.nan)  # a bar: x only
    assert v.isVisible()
    assert not h.isVisible()
    assert v.value() == 5.0
    cross.hide()
    assert not now(cross, "visible")
    assert now(cross, "position") is None
    cross.move(26_843_545_599.0, 1e300)
    assert v.value() == 26_843_545_599.0
    cross.apply_theme(DARK_THEME)
    assert v.pen.color() == DARK_THEME.crosshair
    plot.grab()
    cross.remove()
    assert v.scene() is None
    assert h.scene() is None
    cross.remove()  # idempotent, no Qt warning


def test_row_marker(plot: Plot) -> None:
    marker = RowMarker(plot.theme)
    plot.vb.addItem(marker, ignoreBounds=True)
    assert not marker.isVisible()
    assert marker.acceptedMouseButtons() == Qt.MouseButton.NoButton
    assert marker.pen.color() == plot.theme.focus_ring
    assert marker.pen.isCosmetic()
    marker.set_row(26_843_545_599.0)
    assert marker.isVisible()
    assert marker.value() == 26_843_545_599.0
    marker.set_row(None)
    assert not marker.isVisible()
    marker.set_row(7.0)
    marker.set_row(math.nan)
    assert not marker.isVisible()
    marker.apply_theme(DARK_THEME)
    assert marker.pen.color() == DARK_THEME.focus_ring
    plot.grab()


# ============================================================================== edge datasets
EDGE_DATASETS: dict[str, tuple[NDArray[Any], AxisSpec]] = {
    "nan": (np.array([1.0, np.nan, 3.0, 4.0]), NUMBER),
    "nan_ends": (np.array([np.nan, 2.0, 3.0, np.nan]), NUMBER),
    "all_nan": (np.full(4, np.nan), NUMBER),
    "inf": (np.array([1.0, np.inf, 3.0, -np.inf]), NUMBER),
    "empty": (np.zeros(0), NUMBER),
    "one_point": (np.array([2.0]), NUMBER),
    "constant": (np.full(100, 5.0), NUMBER),
    "huge": (np.array([1e308, -1e308, 0.0]), NUMBER),
    "int64_big": (
        np.array([2**62, 2**62 + 1, -(2**62)], dtype=np.int64),
        AxisSpec("integer", "id", exact_ints=True),
    ),
}
#: Beyond [TS12]: unsigned values near 2**64, and times from year 1 to 9999 with NaT, as
#: seconds from the first value (4.1.2, 4.2.2).
_YEARS = np.array(["0001-01-01", "9999-12-31T23:59:59", "NaT", "2020-01-01"], dtype="M8[s]")
EXTRA_DATASETS: dict[str, tuple[NDArray[Any], AxisSpec]] = {
    "uint64_top": (
        np.array([2**64 - 1, 2**64 - 2, 2**63 + 5, 0], dtype=np.uint64),
        AxisSpec("integer", "u", exact_ints=True),
    ),
    "years_1_to_9999": (
        _YEARS.view(np.int64),
        AxisSpec(
            "time", "t (UTC)", origin=int(_YEARS.view(np.int64)[0]), unit_s=(1, 1), dt_unit="s"
        ),
    ),
}


def safe_range(values: NDArray[np.float64]) -> tuple[float, float]:
    """The finite min..max padded 2 % (overflow-safe), at least one unit wide, inside the
    view box's limits; (0, 1) without a finite value."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = float(finite.min()), float(finite.max())
    pad = max((hi / 2 - lo / 2) * 0.04, abs(lo) * 0.02, abs(hi) * 0.02, 0.5)
    lo, hi = lo - pad, hi + pad
    return max(lo, -VIEWBOX_LIMIT), min(hi, VIEWBOX_LIMIT)


@pytest.mark.parametrize("log", [False, True], ids=["linear", "log"])
@pytest.mark.parametrize("name", [*EDGE_DATASETS, *EXTRA_DATASETS])
def test_edge_datasets_raise_no_warning(plot: Plot, name: str, log: bool) -> None:
    """[TS12]'s 18 cases (9 datasets, linear and log Y), plus uint64 near 2**64 and times from
    year 1 to 9999, through every item, drawn, under warnings-as-errors; any exception inside
    a paint would be logged (and fail the test through the logged-errors guard)."""
    values, spec = {**EDGE_DATASETS, **EXTRA_DATASETS}[name]
    n = values.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = pa.to_coords(values, spec, log=log)
        x = np.arange(n, dtype=np.float64)
        plot.left.set_log(log)
        raw = SeriesCurve(0, plot.theme)
        plot.vb.addItem(raw)
        raw.set_points(points(x, y), columns=600)
        m4 = SeriesCurve(1, plot.theme, dashed=True)
        plot.vb.addItem(m4)
        if n:
            rec = aggregate(values, 0, even_edges(0, n, min(n, 3)))
            m4.set_points(
                line_points(rec, y_of_values=lambda v: pa.to_coords(v, spec, log=log)), columns=600
            )
            m4.set_joins(x[[0, -1]], y[[0, -1]])
        scatter = FastScatter(plot.theme)
        plot.vb.addItem(scatter, ignoreBounds=True)
        scatter.set_series(0, x, y, 2)
        bars = HistogramBars(3, plot.theme)
        plot.vb.addItem(bars)
        lo, hi = safe_range(y)
        edges = 2.0 * np.linspace(lo / 2, hi / 2, 11)
        bars.set_bins(edges, np.array([0, 1, 2, 0, 5, 1, 0, 0, 3, 1], dtype=np.int64), log_y=log)
        density = DensityImage(plot.pi, plot.theme)
        counts = np.zeros((8, 8), dtype=np.uint32)
        counts[2, 3] = min(n, 7)
        counts[5, 1] = 1
        density.set_counts(snapshot(counts, safe_range(x), (lo, hi), log_y=log))
        grid = GridLines(plot.theme, x_axis=plot.bottom, y_axis=plot.left)
        plot.vb.addItem(grid, ignoreBounds=True)
        cross = Crosshair(plot.vb, plot.theme)
        cross.move(float(x[0]) if n else math.nan, float(y[0]) if n else math.nan)
        marker = RowMarker(plot.theme)
        plot.vb.addItem(marker, ignoreBounds=True)
        marker.set_row(float(x[-1]) if n else None)
        plot.set_ranges(safe_range(x), (lo, hi))
        plot.grab()
        scatter.set_cache_reserve(lambda _n: False)  # the direct path too
        scatter.set_vector_mode(True)
        plot.grab()
        scatter.set_vector_mode(False)
        plot.grab()
        density.remove()
        cross.remove()
    assert (opt(raw, "connect") == "all") == bool(np.isfinite(y).all())


# ============================================================================== lifetime, theme
def test_removed_items_leave_no_qobject_to_the_cyclic_gc(plot: Plot) -> None:
    """[CR7]: every item added, drawn and removed again is freed by reference counting."""
    gc.collect()
    curve = SeriesCurve(0, plot.theme)
    plot.vb.addItem(curve)
    curve.set_points(walk_points(), columns=800)
    curve.set_joins(np.array([1.0, 2.0]), np.array([1.0, 1.0]))
    scatter = FastScatter(plot.theme)
    plot.vb.addItem(scatter, ignoreBounds=True)
    scatter.set_series(0, *scatter_data(1_000), 1)
    bars = HistogramBars(2, plot.theme)
    plot.vb.addItem(bars)
    bars.set_bins(np.linspace(0, 10, 11), np.arange(10, dtype=np.int64), log_y=False)
    grid = GridLines(plot.theme, x_axis=plot.bottom, y_axis=plot.left)
    plot.vb.addItem(grid, ignoreBounds=True)
    marker = RowMarker(plot.theme)
    plot.vb.addItem(marker, ignoreBounds=True)
    marker.set_row(3.0)
    cross = Crosshair(plot.vb, plot.theme)
    cross.move(1.0, 2.0)
    density = DensityImage(plot.pi, plot.theme)
    density.set_counts(snapshot(np.eye(4, dtype=np.uint32), (0.0, 10.0), (0.0, 10.0)))
    plot.grab()
    for item in (curve, scatter, bars, grid, marker):
        plot.vb.removeItem(item)
    cross.remove()
    density.remove()
    del curve, scatter, bars, grid, marker, cross, density
    plot.grab()
    gc.set_debug(gc.DEBUG_SAVEALL)
    try:
        gc.collect()
        live = sorted(
            type(o).__qualname__
            for o in gc.garbage
            if isinstance(o, QObject) and shiboken6.isValid(o)
        )
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.collect()
    assert live == []


def test_a_theme_switch_reapplies_every_colour(make_plot: Callable[..., Plot]) -> None:
    plot = make_plot(theme=LIGHT_THEME)
    scatter = FastScatter(LIGHT_THEME)
    plot.vb.addItem(scatter, ignoreBounds=True)
    scatter.set_series(0, np.array([5.0]), np.array([5.0]), 6)
    image = plot.grab()
    light = plot.device_pixel(image, 5.0, 5.0)
    c = LIGHT_THEME.series[6]
    assert light == (c.red(), c.green(), c.blue())
    curve = SeriesCurve(1, LIGHT_THEME)
    bars = HistogramBars(3, LIGHT_THEME)
    marker = RowMarker(LIGHT_THEME)
    grid = GridLines(LIGHT_THEME)
    for item in (curve, bars, marker, grid):
        plot.vb.addItem(item, ignoreBounds=True)
    for item in (scatter, curve, bars, marker, grid):
        item.apply_theme(DARK_THEME)
    image = plot.grab()
    d = DARK_THEME.series[6]
    assert plot.device_pixel(image, 5.0, 5.0) == (d.red(), d.green(), d.blue())
    assert opt(curve, "pen").color() == DARK_THEME.series[1]
    assert opt(bars, "brush").color() == DARK_THEME.series[3]
    assert marker.pen.color() == DARK_THEME.focus_ring
    assert grid._pen.color() == DARK_THEME.grid


# ============================================================================== DPR 2 (child)
def loop_wait(owner: QWidget, condition: Callable[[], bool], timeout_ms: int = 5_000) -> None:
    """Run the event loop until ``condition()`` (child process: no qtbot)."""
    loop = QEventLoop()
    timer = QTimer(owner)
    timer.setInterval(10)
    stop = QTimer(owner)
    stop.setSingleShot(True)
    stop.setInterval(timeout_ms)

    def check() -> None:
        if condition():
            loop.quit()

    timer.timeout.connect(check)
    stop.timeout.connect(loop.quit)
    timer.start()
    stop.start()
    check()
    if not condition():
        loop.exec()
    timer.stop()
    stop.stop()
    if not condition():
        raise TimeoutError("the plot did not settle")


def scatter_child() -> dict[str, Any]:
    plot = build_plot()
    plot.host.show()
    with plot_events():
        settle(plot, lambda cond: loop_wait(plot.host, cond))
        result = scatter_equivalence(plot)
    plot.host.deleteLater()
    return result


def test_cached_image_matches_drawing_the_points_at_dpr2(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "tests.ui.test_plot_items", "--child", "scatter"],
        cwd=plotdriver.REPO,
        env=plotdriver.offscreen_env(tmp_path, scale=2),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["dpr"] == 2.0
    check_equivalence(result)
    vw, vh = result["view_device"]
    assert vw > 1_000  # device pixels: twice the logical view box
    assert vh > 700


CHILD_CASES: dict[str, Callable[[], dict[str, Any]]] = {"scatter": scatter_child}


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

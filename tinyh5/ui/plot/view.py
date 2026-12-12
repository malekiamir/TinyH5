"""``PlotView``: the plot widget (contract 4.4.6, 6.2, 6.3) [PL19][PL27][PL31]. (pg): imports
pyqtgraph, so only ``panel.py`` imports it, inside a function, after ``PlotRuntime.ready``
(rule 26).

**What it draws.** A ``pg.PlotWidget`` with a :class:`~tinyh5.ui.plot.viewbox.TinyViewBox`, the
axes of :func:`~tinyh5.ui.plot.axes.axis_item` (bottom, left, and right when a series uses the
right axis), :class:`~tinyh5.ui.plot.items.GridLines` under the data, one
:class:`~tinyh5.ui.plot.items.SeriesCurve` per line series, one
:class:`~tinyh5.ui.plot.items.FastScatter` for every scatter series, a histogram
(:class:`~tinyh5.ui.plot.items.HistogramBars`) or a density grid
(:class:`~tinyh5.ui.plot.items.DensityImage`), a legend (a sample click toggles its series
[PL13]), the crosshair, the data grid's row marker and the selection marker. The view shows the
chart of the last data it was given: line points or scatter points show the series (and hide a
histogram or density), :meth:`PlotView.set_histogram` shows the bars, :meth:`PlotView.set_density`
the density grid. A right ``TinyViewBox`` (X linked) exists only while a series is on the right
axis (+0.4 ms per frame [PL14]); series changes add and remove items, never the view [CR7].

**Rule 27.** ``enableMenu=False``, ``hideButtons()``, ``scene().contextMenu = []``: no pyqtgraph
menu or export dialog ever appears; no ``name=``; ranges are always set explicitly
(:meth:`PlotView.set_ranges`), clamped to pyqtgraph's view limits (±1e307) and widened to a
representable span, so ±2^62, ±1e300 and ±1e308 data give finite ranges [TS11]. ``close()`` is
``QGraphicsView.close(self)`` [PL27].

**Input** (6.2, 6.3). The view box zooms, pans and draws the Shift+drag box; every such step
arrives here once and leaves as :attr:`PlotView.rangeChanged`. Keys (``keyPressEvent``; the view
accepts their ``ShortcutOverride``, so window shortcuts never take them [M3:L4]): R and Home
reset (:attr:`~PlotView.resetRequested`); ``+``/``=`` and ``-`` zoom 1.25× about the centre;
arrows pan 10 % of the span; End asks to go to the end of X (:attr:`~PlotView.endRequested`);
Ctrl/⌘+Left/Right ask for the previous/next drawn point (:attr:`~PlotView.stepRequested`);
Return/Enter show the selected point's row in the data grid; Escape ends a zoom box, else
clears the selection; Menu and Shift+F10 ask for the context menu; Tab leaves the plot.

**Click and double-click** (4.4.6). pyqtgraph reports the first press/release of a double-click
as an ordinary click and the double-click separately (``GraphicsScene.py:213-248``), twice
[PL19]. A click selects the nearest drawn point within :data:`~tinyh5.ui.plot.model.HIT_RADIUS_PX`
at once (:attr:`~PlotView.pointSelected`: marker, readout, Copy) and starts a parented
single-shot timer of the platform's double-click interval; when it fires,
:attr:`~PlotView.pointPicked` carries the point (the grid link). A double-click stops the timer,
restores the selection held before its first click and emits :attr:`~PlotView.resetRequested`
(idempotent). Histogram bars and density bins are selected as
:class:`~tinyh5.ui.plot.model.PlotBin` and never start the timer.

**Hover.** Every mouse move (``mouseRateLimit`` 60 per second) moves the crosshair to the
pointer and looks up the nearest drawn point: for lines a binary search on x (non-finite x filled
forward first, rule 30 [CS3]) then the pixel distance of the points within the hit radius
[PL20]; for scatter the pixel distance over the visible points; for a histogram the bar under the
pointer; for density the bin under the pointer. :attr:`~PlotView.pointHovered` is emitted when
the target changes. Only arrays the view already holds are read (rule 13).

**Pixel grid** (3.6 #2). :meth:`PlotView.pixel_grid` maps the X range's two ends to the scene
(``ViewBox.mapViewToScene``) and multiplies by ``devicePixelRatioF()``, so line buckets follow the
device columns the view paints [CS1].

**Paint trace.** Every frame (the viewport's paint event) is timed into the ``PaintTrace`` the
panel passed in, as a ``"plot"`` entry (an export's render as ``"plot export"``), which the
watchdog's stall reports and the debug overlay read. 4.4.6 named the ``drawBackground`` /
``drawForeground`` pair, but pyqtgraph caches the view's background (``CacheBackground``), so
``drawBackground`` runs only when that cache is invalid. The 2 px focus ring is drawn in
``drawForeground`` while the view has the focus (never in exports).

**Accessibility** [PL31]: objectName ``plotView``; accessible name "Plot of {dataset}"
(:meth:`PlotView.set_dataset`); the description is the panel's text
(:meth:`PlotView.set_description`).

**Additions to contract 4.4.6** (all used by the panel, the exporter or the tests):
:attr:`~PlotView.stepRequested`, :attr:`~PlotView.endRequested`,
:attr:`~PlotView.visibilityToggled`;
:meth:`~PlotView.set_dataset`, :meth:`~PlotView.curve`, :meth:`~PlotView.series_styles`,
:meth:`~PlotView.shown`, :meth:`~PlotView.selected`, :meth:`~PlotView.hovered`,
:meth:`~PlotView.density_snapshot`, :meth:`~PlotView.scatter_points`,
:meth:`~PlotView.export_mode`, :meth:`~PlotView.hit`, :meth:`~PlotView.right_range`,
:attr:`~PlotView.paint_trace`; the
keywords ``rows``/``values`` of :meth:`~PlotView.set_scatter` (the source rows and stored
values of scatter points, as ``PointsResult`` carries them) and ``slot`` of
:meth:`~PlotView.set_histogram` (default: the first visible series' slot).

Thread: UI.
"""

from __future__ import annotations

import contextlib
import html
import math
import operator
import time
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import pyqtgraph as pg
import shiboken6
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFocusEvent,
    QGuiApplication,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import QGraphicsItem, QGraphicsView, QWidget

from tinyh5.core.decimate import LinePoints, PixelGrid, fill_forward
from tinyh5.services.plot_axes import ROW_AXIS, AxisSpec
from tinyh5.services.plot_types import DensitySnapshot
from tinyh5.ui.errors import guarded
from tinyh5.ui.plot.axes import PlotAxis, axis_item
from tinyh5.ui.plot.items import (
    LOG_FLOOR,
    MARKER_Z,
    Crosshair,
    DensityImage,
    FastScatter,
    GridLines,
    HistogramBars,
    RowMarker,
    SeriesCurve,
    item_pen,
)
from tinyh5.ui.plot.model import HIT_RADIUS_PX, SERIES_SLOTS, PlotBin, PlotPoint, SeriesStyle
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.plot.viewbox import TinyViewBox, min_span, scene_to_view
from tinyh5.ui.theme import log_override_error

if TYPE_CHECKING:
    from tinyh5.ui.grid.controller import PaintTrace

__all__ = [
    "FOCUS_RING_PX",
    "HIT_CANDIDATES_MAX",
    "KEY_PAN_FRACTION",
    "KEY_ZOOM_FACTOR",
    "LEGEND_OFFSET",
    "RIGHT_AXIS_SUFFIX",
    "SELECTION_RADIUS_PX",
    "TRACE_EXPORT",
    "TRACE_PART",
    "VIEW_LIMIT",
    "PlotView",
    "clean_range",
    "panned",
    "zoomed",
]

#: The paint-trace part of a frame of the plot ("UI plot … ms" in stall reports, 4.5.6).
TRACE_PART: Final = "plot"
#: The paint-trace part of a frame rendered for an export.
TRACE_EXPORT: Final = "plot export"
#: + / = / - zoom by this factor about the centre (6.2).
KEY_ZOOM_FACTOR: Final = 1.25
#: Arrow keys pan by this share of the span (6.2).
KEY_PAN_FRACTION: Final = 0.1
#: pyqtgraph's view limits (``ViewBox`` state ``xLimits``/``yLimits``): ranges are clamped here.
VIEW_LIMIT: Final = 1e307
#: Width of the focus ring drawn while the view has the focus (4.4.6).
FOCUS_RING_PX: Final = 2
#: Radius of the selected point's ring, in logical pixels (product decision: just outside a
#: scatter symbol of ``items.SYMBOL_PX``).
SELECTION_RADIUS_PX: Final = 6.0
#: A line hit test looks at no more than this many points around the pointer's x (a dense view
#: at DPR 2 has about 80 points within the hit radius).
HIT_CANDIDATES_MAX: Final = 4_096
#: The legend's offset from the plot area's top-left corner (logical pixels).
LEGEND_OFFSET: Final = (10, 10)
#: Legend text after a right-axis series (5.2).
RIGHT_AXIS_SUFFIX: Final = " (right axis)"

type Range = tuple[float, float]
type Shown = Literal["series", "histogram", "density"]
type Hit = PlotPoint | PlotBin | None
type FloatArray = NDArray[np.float64]

_MOD_MASK: Final = (
    Qt.KeyboardModifier.ShiftModifier
    | Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)
_NONE: Final = Qt.KeyboardModifier.NoModifier
_SHIFT: Final = Qt.KeyboardModifier.ShiftModifier
_CTRL: Final = Qt.KeyboardModifier.ControlModifier
#: Keys the view always takes (with these modifiers; the keypad flag is ignored).
_ALWAYS_KEYS: Final[frozenset[tuple[int, int]]] = frozenset(
    (int(k.value), int(m.value))
    for k, m in (
        (Qt.Key.Key_R, _NONE),
        (Qt.Key.Key_Home, _NONE),
        (Qt.Key.Key_End, _NONE),
        (Qt.Key.Key_Plus, _NONE),
        (Qt.Key.Key_Plus, _SHIFT),  # "+" is Shift+= on many layouts
        (Qt.Key.Key_Equal, _NONE),
        (Qt.Key.Key_Minus, _NONE),
        (Qt.Key.Key_Left, _NONE),
        (Qt.Key.Key_Right, _NONE),
        (Qt.Key.Key_Up, _NONE),
        (Qt.Key.Key_Down, _NONE),
        (Qt.Key.Key_Left, _CTRL),
        (Qt.Key.Key_Right, _CTRL),
        (Qt.Key.Key_Menu, _NONE),
        (Qt.Key.Key_F10, _SHIFT),
    )
)
_RETURN_KEYS: Final = frozenset({int(Qt.Key.Key_Return.value), int(Qt.Key.Key_Enter.value)})
_ESCAPE: Final = int(Qt.Key.Key_Escape.value)
_K_R: Final = int(Qt.Key.Key_R.value)
_K_HOME: Final = int(Qt.Key.Key_Home.value)
_K_END: Final = int(Qt.Key.Key_End.value)
_K_PLUS: Final = int(Qt.Key.Key_Plus.value)
_K_EQUAL: Final = int(Qt.Key.Key_Equal.value)
_K_MINUS: Final = int(Qt.Key.Key_Minus.value)
_K_LEFT: Final = int(Qt.Key.Key_Left.value)
_K_RIGHT: Final = int(Qt.Key.Key_Right.value)
_K_UP: Final = int(Qt.Key.Key_Up.value)
_K_DOWN: Final = int(Qt.Key.Key_Down.value)
_K_MENU: Final = int(Qt.Key.Key_Menu.value)
_K_F10: Final = int(Qt.Key.Key_F10.value)


# =============================================================================================
# range arithmetic (pure; overflow-safe: spans beyond DBL_MAX are taken in halves [TS11])
# =============================================================================================
def _half_span(lo: float, hi: float) -> float:
    return hi / 2 - lo / 2


def clean_range(lo: float, hi: float) -> Range | None:
    """``(lo, hi)`` as a range the view can show: ordered, clamped to ±:data:`VIEW_LIMIT`
    and at least :func:`~tinyh5.ui.plot.viewbox.min_span` wide (widened about its centre);
    None when a bound is not finite."""
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    if hi < lo:
        lo, hi = hi, lo
    lo = min(max(lo, -VIEW_LIMIT), VIEW_LIMIT)
    hi = min(max(hi, -VIEW_LIMIT), VIEW_LIMIT)
    floor = min_span(lo, hi)
    if hi - lo < floor:
        centre = lo / 2 + hi / 2
        lo, hi = centre - floor / 2, centre + floor / 2
        if lo < -VIEW_LIMIT:
            lo, hi = -VIEW_LIMIT, -VIEW_LIMIT + floor
        elif hi > VIEW_LIMIT:
            lo, hi = VIEW_LIMIT - floor, VIEW_LIMIT
    return lo, hi


def zoomed(lo: float, hi: float, factor: float) -> Range:
    """``(lo, hi)`` zoomed in by ``factor`` (> 1; below 1 zooms out) about its centre,
    through :func:`clean_range` (a zoom in stops at the minimum span, a zoom out at the view
    limits)."""
    if not (factor > 0 and math.isfinite(factor)):
        raise ValueError(f"a zoom factor is positive and finite, not {factor!r}")
    centre = lo / 2 + hi / 2
    half = _half_span(lo, hi) / factor  # half the new span: never overflows
    out = clean_range(centre - half, centre + half)
    return (lo, hi) if out is None else out


def panned(lo: float, hi: float, fraction: float) -> Range:
    """``(lo, hi)`` moved by ``fraction`` of its span (positive: towards larger values),
    keeping the span: at the view limits the range stops there."""
    shift = _half_span(lo, hi) * 2 * fraction if math.isfinite(hi - lo) else 0.0
    if not math.isfinite(shift):
        shift = (_half_span(lo, hi) * fraction) * 2
    a, b = lo + shift, hi + shift
    if b > VIEW_LIMIT:
        a, b = a - (b - VIEW_LIMIT), VIEW_LIMIT
    if a < -VIEW_LIMIT:
        a, b = -VIEW_LIMIT, b + (-VIEW_LIMIT - a)
    out = clean_range(a, b)
    return (lo, hi) if out is None else out


def _fractions(values: FloatArray, lo: float, hi: float) -> FloatArray:
    """Where ``values`` lie in ``[lo, hi]`` (0 at lo, 1 at hi), overflow-safe."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out: FloatArray = (values * 0.5 - lo * 0.5) / _half_span(lo, hi)
    return out


def _lerp(lo: float, hi: float, f: float) -> float:
    """``lo + f * (hi - lo)``, overflow-safe (at half scale)."""
    return (lo / 2 + f * _half_span(lo, hi)) * 2


def _fraction(value: float, lo: float, hi: float) -> float:
    half = _half_span(lo, hi)
    if not half > 0:
        return math.nan
    return (value * 0.5 - lo * 0.5) / half


@dataclass(frozen=True, slots=True)
class _Area:
    """The pointer at pixel ``(px, py)`` of a ``w`` x ``h`` plot area showing ``x0..x1`` x
    ``y0..y1`` (y grows upwards in the data, downwards in pixels)."""

    px: float
    py: float
    w: float
    h: float
    x0: float
    x1: float
    y0: float
    y1: float


def _closest(x: FloatArray, y: FloatArray, area: _Area, *, offset: int) -> tuple[float, int] | None:
    """The index (plus ``offset``) of the point of ``(x, y)`` nearest to the pointer of
    ``area`` within ``HIT_RADIUS_PX`` pixels, and its squared pixel distance; points with a
    non-finite coordinate are never hit."""
    r = float(HIT_RADIUS_PX)
    with np.errstate(over="ignore", invalid="ignore"):
        dx = _fractions(x, area.x0, area.x1) * area.w - area.px
        dy = (1.0 - _fractions(y, area.y0, area.y1)) * area.h - area.py
        d2 = dx * dx + dy * dy
        ok = np.isfinite(d2) & (d2 <= r * r)
    if not bool(ok.any()):
        return None
    d2 = np.where(ok, d2, np.inf)
    k = int(np.argmin(d2))
    return float(d2[k]), k + offset


# =============================================================================================
# small graphics items of the view
# =============================================================================================
class _PointMarker(pg.GraphicsObject):
    """The selected point: a 1 px ring in the series colour with a ring of the background
    colour around it, ``SELECTION_RADIUS_PX`` logical pixels whatever the zoom."""

    def __init__(self) -> None:
        super().__init__()
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setAcceptHoverEvents(False)
        self.setZValue(MARKER_Z + 1)
        self._color = QColor("black")
        self._halo = QColor("white")
        self.hide()

    def set_colors(self, color: QColor, halo: QColor) -> None:
        self._color = QColor(color)
        self._halo = QColor(halo)
        self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802
        r = SELECTION_RADIUS_PX + 2
        return QRectF(-r, -r, 2 * r, 2 * r)

    @guarded
    def paint(self, p: QPainter, *_args: object) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(item_pen(self._halo))
        p.drawEllipse(QPointF(0.0, 0.0), SELECTION_RADIUS_PX + 1, SELECTION_RADIUS_PX + 1)
        p.setPen(item_pen(self._color))
        p.drawEllipse(QPointF(0.0, 0.0), SELECTION_RADIUS_PX, SELECTION_RADIUS_PX)


class _RectMarker(pg.GraphicsObject):
    """The selected histogram bar or density bin: a cosmetic 1 px outline of its rectangle
    (view coordinates)."""

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setAcceptHoverEvents(False)
        self.setZValue(MARKER_Z + 1)
        self._rect = QRectF()
        self._pen = item_pen(QColor("black"))
        self.hide()

    def set_color(self, color: QColor) -> None:
        self._pen = item_pen(color)
        self.update()

    def set_rect(self, rect: QRectF | None) -> None:
        self.prepareGeometryChange()
        if rect is None:
            self._rect = QRectF()
            self.hide()
            return
        self._rect = QRectF(rect)
        self.show()

    def boundingRect(self) -> QRectF:  # noqa: N802
        return QRectF(self._rect)

    @guarded
    def paint(self, p: QPainter, *_args: object) -> None:
        if self._rect.isEmpty():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(self._pen)
        p.drawRect(self._rect)


class _ScatterSample:
    """What a legend sample (``pg.ItemSample``) reads of a scatter series: ``opts`` (no line, a
    round symbol in the slot's colour), ``isVisible`` and ``setVisible`` (a sample click). Not a
    ``QObject``: it lives only in the legend's sample and the view's table."""

    def __init__(self, view: PlotView, series: int, color: QColor, visible: bool) -> None:
        self._view = weakref.ref(view)  # no reference cycle through the view (rule 25)
        self.series = series
        self._visible = bool(visible)
        self.opts: dict[str, Any] = {}
        self.set_color(color)

    def set_color(self, color: QColor) -> None:
        self.opts = {
            "pen": pg.mkPen(None),
            "symbol": "o",
            "size": 7,
            "brush": pg.mkBrush(QColor(color)),
            "antialias": True,
        }

    def isVisible(self) -> bool:  # noqa: N802  (the pyqtgraph sample's protocol)
        return self._visible

    def setVisible(self, on: bool) -> None:  # noqa: N802
        self._visible = bool(on)
        view = self._view()
        if view is not None and shiboken6.isValid(view):
            view._scatter_sample_toggled(self.series, self._visible)


@dataclass(slots=True)
class _Line:
    """A line series' drawn points and the x array its hit test searches (filled forward)."""

    pts: LinePoints
    xs: FloatArray  # x with non-finite values filled forward (rule 30), for searchsorted
    finite: bool  # xs holds at least one finite value


@dataclass(slots=True)
class _Scatter:
    x: FloatArray
    y: FloatArray
    rows: NDArray[np.int64] | None
    xv: NDArray[Any] | None
    yv: NDArray[Any] | None


@dataclass(slots=True)
class _Histogram:
    edges: FloatArray
    counts: NDArray[np.int64]
    log_y: bool
    slot: int


# =============================================================================================
# the view
# =============================================================================================
class PlotView(pg.PlotWidget):
    """The plot widget (module docstring). ``theme`` gives every colour; ``paint_trace`` (the
    panel's ``PaintTrace``) receives a ``"plot"`` entry per frame. Thread: UI."""

    rangeChanged = Signal(object)  # noqa: N815  ((x0, x1), (y0, y1)) of a user zoom or pan
    pointHovered = Signal(object)  # noqa: N815  PlotPoint | PlotBin | None
    pointSelected = Signal(object)  # noqa: N815  PlotPoint | PlotBin | None, at once on a click
    pointPicked = Signal(object)  # noqa: N815  PlotPoint, once the double-click interval passed
    resetRequested = Signal()  # noqa: N815
    showInDataRequested = Signal()  # noqa: N815
    contextMenuRequested = Signal(object)  # noqa: N815  global QPoint
    stepRequested = Signal(object)  # noqa: N815  -1 / +1: Ctrl/⌘+Left / Right (6.2)
    endRequested = Signal()  # noqa: N815  End: go to the end of X, keeping the span (6.2)
    visibilityToggled = Signal(object)  # noqa: N815  (series, visible): a legend sample click

    def __init__(
        self, theme: PlotTheme, paint_trace: PaintTrace, parent: QWidget | None = None
    ) -> None:
        vb = TinyViewBox()
        bottom = axis_item(ROW_AXIS, "bottom", theme=theme)
        left = axis_item(AxisSpec("number", ""), "left", theme=theme)
        super().__init__(
            parent,
            background=QColor(theme.background),
            viewBox=vb,
            enableMenu=False,
            axisItems={"bottom": bottom, "left": left},
        )
        self.setObjectName("plotView")
        self.setAccessibleName("Plot")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._theme = theme
        self._trace = paint_trace
        self._vb = vb
        plot_item = self.getPlotItem()
        plot_item.hideButtons()
        self.scene().contextMenu = []  # rule 27: no pyqtgraph scene menu [PL29][UX12]
        self._axes: dict[str, PlotAxis] = {"bottom": bottom, "left": left}
        self._axis_specs: dict[str, AxisSpec | None] = {
            "bottom": ROW_AXIS,
            "left": left.spec,
            "right": None,
        }
        self._log_x = False
        self._log_y = False
        self._right_vb: TinyViewBox | None = None
        self._styles: tuple[SeriesStyle, ...] = ()
        self._curves: dict[int, SeriesCurve] = {}
        self._lines: dict[int, _Line] = {}
        self._scatter_item: FastScatter | None = None
        self._scatters: dict[int, _Scatter] = {}
        self._scatter_samples: dict[int, _ScatterSample] = {}
        self._scatter_reserve: Callable[[int], bool] | None = None
        self._bars: HistogramBars | None = None
        self._hist: _Histogram | None = None
        self._density: DensityImage | None = None
        self._density_snap: DensitySnapshot | None = None
        self._shown: Shown = "series"
        self._grid_on = True
        self._legend_on = True
        self._selected: Hit = None
        self._before_click: Hit = None
        self._hovered: Hit = None
        self._pending_pick: PlotPoint | None = None
        self._exporting = False

        self._grid = GridLines(theme, x_axis=bottom, y_axis=left)
        vb.addItem(self._grid, ignoreBounds=True)
        self._row_marker = RowMarker(theme)
        vb.addItem(self._row_marker, ignoreBounds=True)
        self._crosshair = Crosshair(vb, theme)
        self._point_marker = _PointMarker()
        vb.addItem(self._point_marker, ignoreBounds=True)
        self._rect_marker = _RectMarker()
        vb.addItem(self._rect_marker, ignoreBounds=True)
        self._legend = pg.LegendItem(offset=LEGEND_OFFSET)
        self._legend.setParentItem(vb)
        self._legend.sigSampleClicked.connect(self._on_sample_clicked)

        self._pick_timer = QTimer(self)
        self._pick_timer.setSingleShot(True)
        self._pick_timer.timeout.connect(self._on_pick_timeout)

        vb.rangeChangedByUser.connect(self._on_user_range)
        # every geometry change, not only resizes (sigResized): when one axis narrows by what the
        # other widens, the view box moves without a resize, and a right view left behind would
        # shift X against the main view (pyqtgraph lines linked views up by screen position)
        vb.geometryChanged.connect(self._sync_right_geometry)
        scene = self.scene()
        scene.sigMouseMoved.connect(self._on_mouse_moved)
        scene.sigMouseClicked.connect(self._on_mouse_clicked)
        self.apply_theme(theme)

    # =========================================================================== lifetime
    def close(self) -> bool:
        """``QGraphicsView.close(self)``: pyqtgraph's ``PlotWidget.close()`` would leave its
        items to the cyclic garbage collector and its ``GraphicsView.close()`` crashed in one
        configuration [PL27]. The view is deleted with its host's ``deleteLater()``."""
        return bool(QGraphicsView.close(self))

    # =========================================================================== content
    def set_dataset(self, name: str) -> None:
        """The accessible name "Plot of {name}" [PL31] (4.6)."""
        self.setAccessibleName(f"Plot of {name}" if name else "Plot")

    def set_description(self, text: str) -> None:
        """The accessible description (the panel's "{Chart} of {series} against {x}; …")."""
        self.setAccessibleDescription(text)

    def set_axes(self, x: AxisSpec, left: AxisSpec, right: AxisSpec | None) -> None:
        """The bottom, left and (None: no) right axes. An axis keeps its item while its class
        draws the new kind (``set_spec``), else a new item replaces it."""
        self._axis_specs = {"bottom": x, "left": left, "right": right}
        self._install_axis("bottom", x)
        self._install_axis("left", left)
        if right is not None:
            self._install_axis("right", right)
        self._sync_right()
        self._grid.set_axes(self._axes["bottom"], self._axes["left"])

    def set_series(self, series: Sequence[SeriesStyle]) -> None:
        """The series of the plot, in order (index = series number): line series get a
        :class:`SeriesCurve` (in the right view box when ``right``), scatter series share the
        :class:`FastScatter`. Items of unchanged kind and side are kept with their points; the
        others are removed and added again empty."""
        styles = tuple(series)
        if len(styles) > SERIES_SLOTS:
            raise ValueError(f"at most {SERIES_SLOTS} series, not {len(styles)}")
        old = self._styles
        self._styles = styles
        for i in range(max(len(old), len(styles))):
            before = old[i] if i < len(old) else None
            after = styles[i] if i < len(styles) else None
            self._update_series_item(i, before, after)
        if not any(s.kind == "scatter" for s in styles):
            self._drop_scatter_item()
        self._sync_right()
        self._rebuild_legend()
        self._apply_visibility()
        self._update_right_title()
        if isinstance(self._selected, PlotPoint):
            if self._selected.series >= len(styles):
                self._selected = None
                self._pick_timer.stop()
                self._pending_pick = None
            self._place_selection()

    def set_line_points(self, i: int, pts: LinePoints, *, columns: int) -> None:
        """Draw ``pts`` (plot coordinates) for line series ``i``; antialiased only below
        ``columns`` points (rule 27). Shows the series (hides a histogram or density)."""
        curve = self._curve(i)
        curve.set_points(pts, columns=columns)
        x = np.asarray(pts.x, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            finite = bool(np.isfinite(x).any()) if x.shape[0] else False
            all_finite = bool(np.isfinite(x).all())
        xs = x if all_finite or not finite else np.asarray(fill_forward(x), dtype=np.float64)
        self._lines[i] = _Line(pts, xs, finite)
        self._show("series")
        self._refresh_selection_marker()

    def set_joins(self, i: int, x: FloatArray, y: FloatArray) -> None:
        """Dotted preview joins of line series ``i`` (3.4); empty arrays remove them."""
        self._curve(i).set_joins(x, y)

    def set_scatter(
        self,
        i: int,
        x: FloatArray,
        y: FloatArray,
        *,
        rows: NDArray[np.int64] | None = None,
        values: tuple[NDArray[Any], NDArray[Any]] | None = None,
    ) -> None:
        """Scatter series ``i``'s points (plot coordinates). ``rows`` are the points' source
        rows (``PointsResult.rows``; default: the positions) and ``values`` their stored X and
        Y (``PointsResult.xv``, ``.yv``) for the hover readout. Shows the series."""
        style = self._style(i)
        if style.kind != "scatter":
            raise ValueError(f"series {i} is a {style.kind} series, not a scatter series")
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        if xa.shape != ya.shape or xa.ndim != 1:
            raise ValueError("scatter x and y must be 1-D arrays of one length")
        r = None if rows is None else np.asarray(rows, dtype=np.int64)
        if r is not None and r.shape != xa.shape:
            raise ValueError("scatter rows must have one per point")
        xv = yv = None
        if values is not None:
            xv, yv = values
            if len(xv) != xa.shape[0] or len(yv) != xa.shape[0]:
                raise ValueError("scatter values must have one per point")
        item = self._ensure_scatter_item()
        item.set_series(i, xa, ya, style.slot)
        self._scatters[i] = _Scatter(xa, ya, r, xv, yv)
        self._show("series")
        self._refresh_selection_marker()

    def set_scatter_cache_reserve(self, reserve: Callable[[int], bool] | None) -> None:
        """The reservation callback of the scatter's cached image (``plot_buffers``, 3.10):
        called with the image's bytes before it is (re)allocated, with 0 when it is released;
        False draws the points directly. None: no reservation."""
        self._scatter_reserve = reserve
        if self._scatter_item is not None:
            self._scatter_item.set_cache_reserve(reserve)

    def set_density(self, snap: DensitySnapshot) -> None:
        """Show the density grid ``snap`` (plot coordinates: log10 units on a log axis) and its
        colour bar; hides the series and a histogram."""
        if self._density is None:
            self._density = DensityImage(self.getPlotItem(), self._theme)
        self._density.set_counts(snap)
        self._density_snap = snap
        self._show("density")
        self._refresh_selection_marker()

    def set_histogram(
        self,
        edges: FloatArray,
        counts: NDArray[np.int64],
        *,
        log_y: bool,
        slot: int | None = None,
    ) -> None:
        """Show the histogram ``counts`` between ``edges`` (``len(edges) == len(counts) + 1``)
        in palette ``slot`` (default: the first visible series' slot); on Log Y the bars run
        from ``LOG_FLOOR`` to ``log10(count)``. Hides the series and a density grid."""
        e = np.asarray(edges, dtype=np.float64)
        c = np.asarray(counts)
        if slot is None:
            slot = next((s.slot for s in self._styles if s.visible), 0)
        slot = operator.index(slot)
        if self._bars is None:
            self._bars = HistogramBars(slot, self._theme)
            self._vb.addItem(self._bars)
        elif self._bars.slot != slot:
            self._bars.set_slot(slot, self._theme)
        self._bars.set_bins(e, c, log_y=log_y)  # validates the shapes
        self._hist = _Histogram(e, c.astype(np.int64, copy=False), bool(log_y), slot)
        self._show("histogram")
        self._refresh_selection_marker()

    # =========================================================================== ranges
    def set_ranges(self, x: Range, y: Range, y_right: Range | None = None) -> None:
        """Set the view range explicitly (no padding, no automatic range, rule 27): X and Y of
        the main view box and Y of the right one. Each range is ordered, clamped to
        ±:data:`VIEW_LIMIT` and widened to a representable span (:func:`clean_range`); a range
        with a bound that is not finite is ignored. Not a user change: no :attr:`rangeChanged`."""
        xr = clean_range(*x)
        yr = clean_range(*y)
        if xr is not None or yr is not None:
            self._vb.setRange(xRange=xr, yRange=yr, padding=0)
        right = self._right_vb
        if y_right is not None and right is not None:
            rr = clean_range(*y_right)
            if rr is not None:
                right.setYRange(*rr, padding=0)
        # the axes' new widths laid out now: the next frame draws (and a cached scatter
        # renders) at the final size, not once before the axes resize and once after
        resized = False
        for side in ("left", "right"):
            axis = self._axes.get(side)
            if axis is not None and axis.settle_text_space():
                resized = True
        if resized:
            self.getPlotItem().layout.activate()
        self._refresh_selection_marker()

    def view_range(self) -> tuple[Range, Range]:
        """``((x0, x1), (y0, y1))`` of the main view box as Python floats."""
        return self._vb.user_range()

    def right_range(self) -> Range | None:
        """``(y0, y1)`` of the right view box, or None when there is none."""
        right = self._right_vb
        if right is None:
            return None
        (_, _), (y0, y1) = right.viewRange()
        return float(y0), float(y1)

    def pixel_grid(self, *, stride: int = 1, log_x: bool = False) -> PixelGrid:
        """Where the X range paints in device pixels: ``mapViewToScene`` of its two ends times
        ``devicePixelRatioF()`` (3.6 #2) [CS1]. A view not laid out yet gives a grid of zero
        width (no columns)."""
        (x0, x1), (y0, _y1) = self.view_range()
        dpr = float(self.devicePixelRatioF())
        a = self._vb.mapViewToScene(QPointF(x0, y0))
        b = self._vb.mapViewToScene(QPointF(x1, y0))
        left, right = float(a.x()) * dpr, float(b.x()) * dpr
        width = right - left
        if not (math.isfinite(left) and math.isfinite(width) and width > 0):
            return PixelGrid(0.0, 0.0, stride, log_x)
        return PixelGrid(left, width, stride, log_x)

    def plot_size_px(self) -> tuple[int, int]:
        """The view box in logical pixels (the density grid's size, 5.2)."""
        rect = self._vb.sceneBoundingRect()
        return max(0, round(rect.width())), max(0, round(rect.height()))

    # =========================================================================== toggles
    def set_log(self, *, x: bool, y: bool) -> None:
        """Tick the axes as log10 coordinates; the controller maps the data (pyqtgraph's log
        mode is not used) [PL17]."""
        self._log_x, self._log_y = bool(x), bool(y)
        self._axes["bottom"].set_log(self._log_x)
        self._axes["left"].set_log(self._log_y)
        right = self._axes.get("right")
        if right is not None:
            right.set_log(self._log_y)
        self._grid.update()

    def set_grid_lines(self, on: bool) -> None:
        """Show or hide the grid lines."""
        self._grid_on = bool(on)
        self._grid.setVisible(self._grid_on)

    def set_legend(self, on: bool) -> None:
        """Show or hide the legend (series charts only)."""
        self._legend_on = bool(on)
        self._apply_visibility()

    def set_row_marker(self, x: float | None) -> None:
        """Mark the data grid's current row at plot x ``x`` (None hides the marker)."""
        self._row_marker.set_row(x)

    def set_selected(self, point: PlotPoint | PlotBin | None) -> None:
        """Show ``point`` as the selection (marker only: no signal). A grid link still pending
        for another point (the double-click interval of a click) is dropped; the same row's
        point with its stored values (``PlotController.select``) keeps it."""
        pending = self._pending_pick
        if pending is not None and not (
            isinstance(point, PlotPoint)
            and (point.series, point.row) == (pending.series, pending.row)
        ):
            self._pick_timer.stop()
            self._pending_pick = None
        self._selected = point
        self._place_selection()

    def apply_theme(self, theme: PlotTheme) -> None:
        """Every colour from ``theme``: background, axes, items, legend, crosshair, markers,
        the zoom box and the focus ring. A series keeps its slot (7 #8)."""
        self._theme = theme
        self.setBackground(QColor(theme.background))
        for axis in self._axes.values():
            axis.apply_theme(theme)
        for curve in self._curves.values():
            curve.apply_theme(theme)
        if self._scatter_item is not None:
            self._scatter_item.apply_theme(theme)
        for i, sample in self._scatter_samples.items():
            if i < len(self._styles):
                sample.set_color(theme.series_color(self._styles[i].slot))
        if self._bars is not None:
            self._bars.apply_theme(theme)
        if self._density is not None:
            self._density.apply_theme(theme)
        self._grid.apply_theme(theme)
        self._crosshair.apply_theme(theme)
        self._row_marker.apply_theme(theme)
        self._rect_marker.set_color(theme.focus_ring)
        self._vb.set_box_color(theme.focus_ring)
        if self._right_vb is not None:
            self._right_vb.set_box_color(theme.focus_ring)
        self._legend.setPen(item_pen(theme.legend_border))
        self._legend.setBrush(pg.mkBrush(QColor(theme.legend_bg)))
        self._legend.setLabelTextColor(QColor(theme.legend_text))
        self._update_right_title()
        self._place_selection()
        self._legend.update()
        self.viewport().update()

    # =========================================================================== queries
    @property
    def paint_trace(self) -> PaintTrace:
        """The panel's paint trace this view records its frames into."""
        return self._trace

    def curve(self, i: int) -> SeriesCurve:
        """The curve of line series ``i`` (``plotdriver.curve_data``)."""
        return self._curve(i)

    def series_styles(self) -> tuple[SeriesStyle, ...]:
        """The series as the view draws them (a legend click changes ``visible``)."""
        return self._styles

    def shown(self) -> Shown:
        """Which chart the view shows: the series, a histogram or a density grid."""
        return self._shown

    def selected(self) -> PlotPoint | PlotBin | None:
        return self._selected

    def hovered(self) -> PlotPoint | PlotBin | None:
        return self._hovered

    def density_snapshot(self) -> DensitySnapshot | None:
        """The density grid shown (exports merge it, ``export.render_svg``)."""
        return self._density_snap if self._shown == "density" else None

    def scatter_points(self) -> int:
        """The scatter points an export would draw: visible series' points with finite
        coordinates inside the current view range."""
        if self._shown != "series":
            return 0
        (x0, x1), (y0, y1) = self.view_range()
        total = 0
        for i, s in self._scatters.items():
            if i >= len(self._styles) or not self._styles[i].visible:
                continue
            with np.errstate(invalid="ignore"):
                inside = (s.x >= x0) & (s.x <= x1) & (s.y >= y0) & (s.y <= y1)
            total += int(np.count_nonzero(inside))
        return total

    def hit(self, scene_pos: QPointF) -> PlotPoint | PlotBin | None:
        """What a click or hover at ``scene_pos`` (scene = logical viewport coordinates)
        targets: the nearest drawn point within ``HIT_RADIUS_PX`` (series), the bar or the bin
        under the pointer, or None outside the plot area."""
        rect = self._vb.sceneBoundingRect()
        if not rect.contains(scene_pos):
            return None
        if self._shown == "histogram":
            return self._hit_bar(scene_pos)
        if self._shown == "density":
            return self._hit_bin(scene_pos)
        return self._hit_point(scene_pos, rect)

    @contextlib.contextmanager
    def export_mode(
        self, *, antialias: bool, vector: bool, density: DensitySnapshot | None = None
    ) -> Iterator[None]:
        """Prepare the view for rendering an export (``export.py``): no crosshair, no focus
        ring, items antialiased (PNG) or scatter points as vector circles (SVG), and the
        density grid ``density`` (a merged copy) in place of the shown one. Everything is
        restored afterwards."""
        crosshair = self._crosshair.position
        self._crosshair.hide()
        hint = self.renderHints() & QPainter.RenderHint.Antialiasing
        cache = self.cacheMode()
        items: list[Any] = []
        self._exporting = True
        try:
            # the background drawn, not pyqtgraph's cached screen pixmap of it (an SVG would
            # embed it as an image; a 2x PNG would scale it)
            self.setCacheMode(QGraphicsView.CacheModeFlag.CacheNone)
            if antialias:
                self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                for item in self.scene().items():
                    if isinstance(item, pg.GraphicsItem) and not isinstance(item, pg.PlotItem):
                        item.setExportMode(True, {"antialias": True})
                        items.append(item)
            if vector and self._scatter_item is not None:
                self._scatter_item.set_vector_mode(True)
            if density is not None and self._density is not None:
                self._density.set_counts(density)
            self.scene().prepareForPaint()
            yield
        finally:
            self._exporting = False
            self.setCacheMode(cache)
            for item in items:
                if shiboken6.isValid(item):
                    item.setExportMode(False)
            self.setRenderHint(QPainter.RenderHint.Antialiasing, bool(hint))
            if self._scatter_item is not None:
                self._scatter_item.set_vector_mode(False)
            if density is not None and self._density is not None and self._density_snap:
                self._density.set_counts(self._density_snap)
            if crosshair is not None:
                self._crosshair.move(*crosshair)

    # =========================================================================== Qt overrides
    @guarded
    def paintEvent(self, ev: QPaintEvent) -> None:  # noqa: N802
        # One frame of the plot, timed into the paint trace. pyqtgraph caches the view's
        # background (``CacheBackground``), so ``drawBackground`` runs only when that cache is
        # invalid and cannot start the clock; the viewport's paint event is every frame.
        started = time.perf_counter_ns()
        try:
            super().paintEvent(ev)
        finally:
            ms = (time.perf_counter_ns() - started) / 1e6
            self._trace.record(TRACE_EXPORT if self._exporting else TRACE_PART, started, ms)

    @guarded
    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802
        super().drawForeground(painter, rect)
        if not (self.hasFocus() and not self._exporting):
            return
        painter.save()
        try:
            painter.resetTransform()
            pen = QPen(QColor(self._theme.focus_ring))
            pen.setWidth(FOCUS_RING_PX)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            inset = FOCUS_RING_PX / 2
            vp = QRectF(self.viewport().rect())
            painter.drawRect(vp.adjusted(inset, inset, -inset, -inset))
        finally:
            painter.restore()

    def event(self, ev: QEvent) -> bool:
        try:
            if (
                ev.type() == QEvent.Type.ShortcutOverride
                and isinstance(ev, QKeyEvent)
                and self._takes_key(ev)
            ):
                ev.accept()
                return True
        except Exception:
            log_override_error(self, "event")
        return bool(super().event(ev))

    @guarded
    def keyPressEvent(self, ev: QKeyEvent) -> None:  # noqa: N802
        if not self._takes_key(ev):
            super().keyPressEvent(ev)
            return
        ev.accept()
        key = int(ev.key())
        ctrl = int((ev.modifiers() & _MOD_MASK).value) == int(_CTRL.value)
        if key in (_K_R, _K_HOME):
            self.resetRequested.emit()
        elif key in (_K_PLUS, _K_EQUAL):
            self._key_zoom(KEY_ZOOM_FACTOR)
        elif key == _K_MINUS:
            self._key_zoom(1.0 / KEY_ZOOM_FACTOR)
        elif key in (_K_LEFT, _K_RIGHT) and ctrl:
            self.stepRequested.emit(-1 if key == _K_LEFT else 1)
        elif key in (_K_LEFT, _K_RIGHT, _K_UP, _K_DOWN):
            self._key_pan(key)
        elif key == _K_END:
            self.endRequested.emit()
        elif key in _RETURN_KEYS:
            if isinstance(self._selected, PlotPoint):
                self.showInDataRequested.emit()
        elif key == _ESCAPE:
            if not self._vb.cancel_box_drag():
                self._pick_timer.stop()
                self._pending_pick = None
                self._selected = None
                self._place_selection()
                self.pointSelected.emit(None)
        elif key in (_K_MENU, _K_F10):
            self.contextMenuRequested.emit(self._menu_pos())

    @guarded
    def focusInEvent(self, ev: QFocusEvent) -> None:  # noqa: N802
        super().focusInEvent(ev)
        self.viewport().update()

    @guarded
    def focusOutEvent(self, ev: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(ev)
        self.viewport().update()

    @guarded
    def focusNextPrevChild(self, next: bool) -> bool:  # noqa: N802
        # Tab leaves the plot (no keyboard trap, 6.2): the scene's focusable view boxes would
        # otherwise keep the focus inside the scene
        return bool(QWidget.focusNextPrevChild(self, next))

    @guarded
    def leaveEvent(self, ev: QEvent) -> None:  # noqa: N802
        super().leaveEvent(ev)
        self._crosshair.hide()
        self._set_hovered(None)

    # =========================================================================== slots
    @guarded
    def _on_user_range(self, rng: object) -> None:
        self._refresh_selection_marker()
        self.rangeChanged.emit(rng)

    @guarded
    def _on_mouse_moved(self, scene_pos: QPointF) -> None:
        if not self._vb.sceneBoundingRect().contains(scene_pos):
            self._crosshair.hide()
            self._set_hovered(None)
            return
        x, y = scene_to_view(self._vb, scene_pos)
        if math.isfinite(x) and math.isfinite(y):
            self._crosshair.move(x, y)
        else:
            self._crosshair.hide()
        self._set_hovered(self.hit(scene_pos))

    @guarded
    def _on_mouse_clicked(self, ev: Any) -> None:
        if ev.isAccepted():  # a legend sample took it (visibility toggled)
            return
        button = ev.button()
        if button == Qt.MouseButton.RightButton:
            self.contextMenuRequested.emit(ev.screenPos().toPoint())
            return
        if button != Qt.MouseButton.LeftButton:
            return
        if ev.double():
            self._pick_timer.stop()
            self._pending_pick = None
            self._selected = self._before_click
            self._place_selection()
            self.pointSelected.emit(self._selected)
            self.resetRequested.emit()
            return
        pos = ev.scenePos()
        if not self._vb.sceneBoundingRect().contains(pos):
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        target = self.hit(pos)
        self._before_click = self._selected
        self._selected = target
        self._place_selection()
        self._pick_timer.stop()
        self._pending_pick = None
        self.pointSelected.emit(target)
        if isinstance(target, PlotPoint):
            self._pending_pick = target
            hints = QGuiApplication.styleHints()
            self._pick_timer.start(max(1, int(hints.mouseDoubleClickInterval())))

    @guarded
    def _on_pick_timeout(self) -> None:
        point, self._pending_pick = self._pending_pick, None
        if point is not None:
            self.pointPicked.emit(point)

    @guarded
    def _on_sample_clicked(self, item: object) -> None:
        for i, curve in self._curves.items():
            if curve is item:
                self._set_style_visible(i, curve.isVisible())
                return
        if isinstance(item, _ScatterSample):
            self._set_style_visible(item.series, item.isVisible())

    @guarded
    def _sync_right_geometry(self, *_args: object) -> None:
        right = self._right_vb
        if right is None:
            return
        # the main box's geometry in the scene: its sceneBoundingRect is half a pixel wider
        # and taller (pyqtgraph's ViewBox.boundingRect), which, rounded to device pixels, can
        # shift the right view's X by a pixel against the main one
        right.setGeometry(self._vb.mapRectToScene(self._vb.rect()))
        right.linkedViewChanged(self._vb, right.XAxis)

    # =========================================================================== internals
    def _style(self, i: int) -> SeriesStyle:
        if not 0 <= i < len(self._styles):
            raise IndexError(f"there is no series {i} (the plot has {len(self._styles)})")
        return self._styles[i]

    def _curve(self, i: int) -> SeriesCurve:
        curve = self._curves.get(operator.index(i))
        if curve is None:
            raise ValueError(f"series {i} is not a line series of this plot")
        return curve

    def _install_axis(self, side: str, spec: AxisSpec) -> None:
        current = self._axes.get(side)
        if current is not None and spec.kind in type(current).KINDS:
            current.set_spec(spec)
            return
        orientation: Literal["bottom", "left", "right"] = (
            "bottom" if side == "bottom" else "left" if side == "left" else "right"
        )
        new = axis_item(spec, orientation, theme=self._theme)
        new.set_log(self._log_x if side == "bottom" else self._log_y)
        self.getPlotItem().setAxisItems({side: new})
        self._axes[side] = new
        if side == "right":
            if self._right_vb is not None:
                new.linkToView(self._right_vb)
            self.getPlotItem().showAxis("right", self._right_vb is not None)
            self._update_right_title()

    def _needs_right(self) -> bool:
        if self._axis_specs.get("right") is not None:
            return True
        return any(s.right and s.kind == "line" for s in self._styles)

    def _sync_right(self) -> None:
        """Create or remove the right view box and its axis as the series and axes need."""
        plot_item = self.getPlotItem()
        if self._needs_right():
            if self._right_vb is None:
                right = TinyViewBox()
                right.set_box_color(self._theme.focus_ring)
                self.scene().addItem(right)
                self._vb.link_right(right)
                self._right_vb = right
                if "right" not in self._axes:
                    spec = self._axis_specs.get("right") or AxisSpec("number", "")
                    self._install_axis("right", spec)
                self._axes["right"].linkToView(right)
                self._sync_right_geometry()
                for i, curve in self._curves.items():
                    if self._styles[i].right:
                        self._move_curve(curve, right)
            plot_item.showAxis("right", True)
            return
        right_vb = self._right_vb
        if right_vb is None:
            if "right" in self._axes:
                plot_item.showAxis("right", False)
            return
        for curve in self._curves.values():
            if curve.getViewBox() is right_vb:
                self._move_curve(curve, self._vb)
        if self._point_marker.getViewBox() is right_vb:  # deleted with the box otherwise
            right_vb.removeItem(self._point_marker)
            self._vb.addItem(self._point_marker, ignoreBounds=True)
            self._point_marker.hide()
        self._vb.link_right(None)
        axis = self._axes.get("right")
        if axis is not None:
            axis.linkToView(self._vb)
            plot_item.showAxis("right", False)
        scene = right_vb.scene()
        if scene is not None:
            scene.removeItem(right_vb)
        self._right_vb = None

    def _move_curve(self, curve: SeriesCurve, target: pg.ViewBox) -> None:
        current = curve.getViewBox()
        if current is target:
            return
        if current is not None:
            current.removeItem(curve)
        target.addItem(curve)

    def _update_series_item(
        self, i: int, before: SeriesStyle | None, after: SeriesStyle | None
    ) -> None:
        curve = self._curves.get(i)
        if after is None or after.kind != "line":
            if curve is not None:
                box = curve.getViewBox()
                if box is not None:
                    box.removeItem(curve)
                del self._curves[i]
            self._lines.pop(i, None)
        if after is None or after.kind != "scatter":
            if i in self._scatters and self._scatter_item is not None:
                self._scatter_item.remove_series(i)
            self._scatters.pop(i, None)
            self._scatter_samples.pop(i, None)
        if after is None:
            return
        if after.kind == "line":
            target: pg.ViewBox = self._vb
            if after.right and self._right_vb is not None:
                target = self._right_vb
            if curve is None or before is None or before.kind != "line":
                curve = SeriesCurve(after.slot, self._theme, dashed=after.right)
                target.addItem(curve)
                self._curves[i] = curve
                self._lines.pop(i, None)
            else:
                if curve.slot != after.slot:
                    curve.set_slot(after.slot, self._theme)
                curve.set_dashed(after.right)
                self._move_curve(curve, target)
            return
        # scatter
        changed = before is None or before.kind != "scatter" or before.slot != after.slot
        sample = self._scatter_samples.get(i)
        color = self._theme.series_color(after.slot)
        if sample is None:
            self._scatter_samples[i] = _ScatterSample(self, i, color, after.visible)
        else:
            sample.set_color(color)
            sample._visible = after.visible
        if changed and i in self._scatters and self._scatter_item is not None:
            s = self._scatters[i]
            self._scatter_item.set_series(i, s.x, s.y, after.slot)

    def _ensure_scatter_item(self) -> FastScatter:
        item = self._scatter_item
        if item is None:
            item = FastScatter(self._theme)
            item.set_cache_reserve(self._scatter_reserve)
            self._vb.addItem(item, ignoreBounds=True)
            self._scatter_item = item
            for i, style in enumerate(self._styles):
                if style.kind == "scatter":
                    item.set_visible(i, style.visible)
        return item

    def _drop_scatter_item(self) -> None:
        item = self._scatter_item
        if item is None:
            return
        self._scatter_item = None
        item.set_cache_reserve(None)  # its image's bytes go back (reserve(0))
        self._vb.removeItem(item)
        self._scatters.clear()
        self._scatter_samples.clear()

    def _rebuild_legend(self) -> None:
        self._legend.clear()
        for i, style in enumerate(self._styles):
            label = html.escape(style.label + (RIGHT_AXIS_SUFFIX if style.right else ""))
            if style.kind == "line":
                self._legend.addItem(self._curves[i], label)
            else:
                self._legend.addItem(self._scatter_samples[i], label)
        self._legend.setLabelTextColor(QColor(self._theme.legend_text))

    def _apply_visibility(self) -> None:
        series = self._shown == "series"
        for i, curve in self._curves.items():
            curve.setVisible(series and self._styles[i].visible)
        if self._scatter_item is not None:
            for i, style in enumerate(self._styles):
                if style.kind == "scatter":
                    self._scatter_item.set_visible(i, style.visible)
            self._scatter_item.setVisible(series)
        self._legend.setVisible(self._legend_on and series and bool(self._styles))
        if self._bars is not None:
            self._bars.setVisible(self._shown == "histogram")
        if self._density is not None:
            self._density.set_visible(self._shown == "density")

    def _show(self, shown: Shown) -> None:
        if shown == self._shown:
            if shown == "series":
                self._apply_visibility()
            return
        self._shown = shown
        if shown != "histogram" and self._bars is not None:
            self._vb.removeItem(self._bars)
            self._bars = None
            self._hist = None
        if shown != "density" and self._density is not None:
            self._density.remove()
            self._density = None
            self._density_snap = None
        self._selected = None  # a point, bar or bin of another chart
        self._before_click = None
        self._pick_timer.stop()
        self._pending_pick = None
        self._apply_visibility()
        self._place_selection()

    def _set_style_visible(self, i: int, on: bool) -> None:
        if not 0 <= i < len(self._styles):
            return
        style = self._styles[i]
        if style.visible != bool(on):
            styles = list(self._styles)
            styles[i] = replace(style, visible=bool(on))
            self._styles = tuple(styles)
        self._apply_visibility()
        self._place_selection()
        self.visibilityToggled.emit((i, bool(on)))

    def _scatter_sample_toggled(self, i: int, on: bool) -> None:
        if self._scatter_item is not None:
            self._scatter_item.set_visible(i, on)

    def _update_right_title(self) -> None:
        axis = self._axes.get("right")
        if axis is None:
            return
        right = [s for s in self._styles if s.right and s.kind == "line"]
        color = self._theme.series_color(right[0].slot) if right else None
        axis.set_title_color(color)

    def _set_hovered(self, target: Hit) -> None:
        if target != self._hovered:
            self._hovered = target
            self.pointHovered.emit(target)

    def _menu_pos(self) -> QPoint:
        """Where a keyboard-opened context menu appears: at the selected point when it is in
        view, else at the plot area's centre (global coordinates)."""
        scene_pos = self._vb.sceneBoundingRect().center()
        point = self._selected
        if isinstance(point, PlotPoint):
            box = self._box_of(point.series)
            if box is not None:
                at = box.mapViewToScene(QPointF(point.x, point.y))
                if self._vb.sceneBoundingRect().contains(at):
                    scene_pos = at
        local = self.mapFromScene(scene_pos)
        return self.viewport().mapToGlobal(local)

    def _box_of(self, series: int) -> pg.ViewBox | None:
        if not 0 <= series < len(self._styles):
            return None
        style = self._styles[series]
        if style.right and style.kind == "line" and self._right_vb is not None:
            return self._right_vb
        return self._vb

    def _takes_key(self, ev: QKeyEvent) -> bool:
        key = int(ev.key())
        mods = int((ev.modifiers() & _MOD_MASK).value)
        if (key, mods) in _ALWAYS_KEYS:
            return True
        if key in _RETURN_KEYS and mods == 0:
            return isinstance(self._selected, PlotPoint)
        if key == _ESCAPE and mods == 0:
            return self._vb.box_dragging or self._selected is not None
        return False

    def _key_zoom(self, factor: float) -> None:
        (x0, x1), (y0, y1) = self.view_range()
        xr, yr = zoomed(x0, x1, factor), zoomed(y0, y1, factor)
        self._vb.setRange(xRange=xr, yRange=yr, padding=0)
        right = self._right_vb
        if right is not None:
            ry = self.right_range()
            if ry is not None:
                right.setYRange(*zoomed(*ry, factor), padding=0)
        self._emit_user_range()

    def _key_pan(self, key: int) -> None:
        (x0, x1), (y0, y1) = self.view_range()
        if key in (_K_LEFT, _K_RIGHT):
            sign = -1.0 if key == _K_LEFT else 1.0
            self._vb.setRange(xRange=panned(x0, x1, sign * KEY_PAN_FRACTION), padding=0)
        else:
            sign = 1.0 if key == _K_UP else -1.0
            self._vb.setRange(yRange=panned(y0, y1, sign * KEY_PAN_FRACTION), padding=0)
            ry = self.right_range()
            if ry is not None and self._right_vb is not None:
                self._right_vb.setYRange(*panned(*ry, sign * KEY_PAN_FRACTION), padding=0)
        self._emit_user_range()

    def _emit_user_range(self) -> None:
        self._refresh_selection_marker()
        self.rangeChanged.emit(self.view_range())

    # -- hit tests ---------------------------------------------------------------------------
    def _hit_point(self, scene_pos: QPointF, rect: QRectF) -> PlotPoint | None:
        w, h = rect.width(), rect.height()
        if not (w > 0 and h > 0):
            return None
        best: tuple[float, int, int] | None = None  # (distance², series, index)
        px, py = scene_pos.x() - rect.left(), scene_pos.y() - rect.top()
        for i, style in enumerate(self._styles):
            if not style.visible:
                continue
            box = self._box_of(i)
            if box is None:
                continue
            (x0, x1), (y0, y1) = box.viewRange()
            area = _Area(px, py, w, h, float(x0), float(x1), float(y0), float(y1))
            if style.kind == "line":
                found = self._nearest_on_line(i, area)
            else:
                s = self._scatters.get(i)
                found = None if s is None else _closest(s.x, s.y, area, offset=0)
            if found is not None and (best is None or found[0] < best[0]):
                best = (found[0], i, found[1])
        if best is None:
            return None
        _, i, k = best
        return self._point(i, k)

    def _nearest_on_line(self, i: int, area: _Area) -> tuple[float, int] | None:
        """The drawn point of line series ``i`` nearest to the pointer: a binary search for
        the points within the hit radius in x, then their pixel distances."""
        line = self._lines.get(i)
        if line is None or not line.finite or line.xs.shape[0] == 0:
            return None
        r = float(HIT_RADIUS_PX)
        cx = _lerp(area.x0, area.x1, area.px / area.w)  # the pointer's x
        lo_x = _lerp(area.x0, area.x1, (area.px - r) / area.w)
        hi_x = _lerp(area.x0, area.x1, (area.px + r) / area.w)
        if not (math.isfinite(lo_x) and math.isfinite(hi_x)):
            return None
        xs = line.xs
        lo = int(np.searchsorted(xs, lo_x, side="left"))
        hi = int(np.searchsorted(xs, hi_x, side="right"))
        if hi - lo > HIT_CANDIDATES_MAX:
            mid = int(np.searchsorted(xs, cx, side="left"))
            lo = max(lo, mid - HIT_CANDIDATES_MAX // 2)
            hi = min(hi, lo + HIT_CANDIDATES_MAX)
        if hi <= lo:
            return None
        return _closest(line.pts.x[lo:hi], line.pts.y[lo:hi], area, offset=lo)

    def _point(self, i: int, k: int) -> PlotPoint:
        style = self._styles[i]
        if style.kind == "line":
            pts = self._lines[i].pts
            row = int(pts.rows[k])
            x, y = float(pts.x[k]), float(pts.y[k])
            yv: object = pts.values[k]
            x_exact = bool(pts.x_exact[k])
            bottom = self._axis_specs["bottom"]
            row_x = bottom is not None and bottom.kind == "row"
            xv: object = row if row_x else (_pow10(x) if self._log_x else x)
            return PlotPoint(i, row, x, y, xv, yv, x_exact)
        s = self._scatters[i]
        row = int(s.rows[k]) if s.rows is not None else k
        x, y = float(s.x[k]), float(s.y[k])
        xv = s.xv[k] if s.xv is not None else (_pow10(x) if self._log_x else x)
        yv = s.yv[k] if s.yv is not None else (_pow10(y) if self._log_y else y)
        return PlotPoint(i, row, x, y, xv, yv, True)

    def _hit_bar(self, scene_pos: QPointF) -> PlotBin | None:
        hist = self._hist
        if hist is None or hist.counts.shape[0] == 0:
            return None
        cx, _ = scene_to_view(self._vb, scene_pos)
        e = hist.edges
        if not (math.isfinite(cx) and cx >= e[0] and cx <= e[-1]):
            return None
        k = int(np.searchsorted(e, cx, side="right")) - 1
        k = min(max(k, 0), hist.counts.shape[0] - 1)
        count = int(hist.counts[k])
        return PlotBin("bar", float(e[k]), float(e[k + 1]), 0.0, float(count), count)

    def _hit_bin(self, scene_pos: QPointF) -> PlotBin | None:
        snap = self._density_snap
        if snap is None:
            return None
        cx, cy = scene_to_view(self._vb, scene_pos)
        ny, nx = snap.counts.shape
        (xa, xb), (ya, yb) = snap.x_range, snap.y_range
        fx, fy = _fraction(cx, xa, xb), _fraction(cy, ya, yb)
        if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0) or nx == 0 or ny == 0:
            return None
        ix, iy = min(int(fx * nx), nx - 1), min(int(fy * ny), ny - 1)
        bx0, bx1 = self._bin_edge(xa, xb, ix, nx), self._bin_edge(xa, xb, ix + 1, nx)
        by0, by1 = self._bin_edge(ya, yb, iy, ny), self._bin_edge(ya, yb, iy + 1, ny)
        if snap.log_x:
            bx0, bx1 = _pow10(bx0), _pow10(bx1)
        if snap.log_y:
            by0, by1 = _pow10(by0), _pow10(by1)
        return PlotBin("bin", bx0, bx1, by0, by1, int(snap.counts[iy, ix]))

    @staticmethod
    def _bin_edge(lo: float, hi: float, k: int, n: int) -> float:
        if k >= n:
            return float(hi)
        return float(_lerp(lo, hi, k / n))

    # -- selection marker --------------------------------------------------------------------
    def _place_selection(self) -> None:
        point = self._selected
        self._point_marker.hide()
        self._rect_marker.set_rect(None)
        if isinstance(point, PlotPoint):
            self._place_point_marker(point)
        elif isinstance(point, PlotBin):
            self._place_rect_marker(point)

    def _refresh_selection_marker(self) -> None:
        if self._selected is not None:
            self._place_selection()

    def _place_point_marker(self, point: PlotPoint) -> None:
        box = self._box_of(point.series)
        if box is None or not self._styles[point.series].visible or self._shown != "series":
            return
        (x0, x1), (y0, y1) = box.viewRange()
        if not (
            math.isfinite(point.x)
            and math.isfinite(point.y)
            and x0 <= point.x <= x1
            and y0 <= point.y <= y1
        ):
            return
        marker = self._point_marker
        if marker.parentItem() is not box.childGroup:
            current = marker.getViewBox()
            if current is not None:
                current.removeItem(marker)
            box.addItem(marker, ignoreBounds=True)
        marker.set_colors(
            self._theme.series_color(self._styles[point.series].slot), self._theme.background
        )
        marker.setPos(QPointF(point.x, point.y))
        marker.show()

    def _place_rect_marker(self, b: PlotBin) -> None:
        if b.kind == "bar" and self._shown == "histogram" and self._hist is not None:
            if b.count <= 0:
                return
            y0, y1 = (LOG_FLOOR, math.log10(b.count)) if self._hist.log_y else (0.0, b.y1)
            rect = _rect(b.x0, b.x1, y0, y1)
        elif b.kind == "bin" and self._shown == "density" and self._density_snap is not None:
            snap = self._density_snap
            x0, x1 = (_log10(b.x0), _log10(b.x1)) if snap.log_x else (b.x0, b.x1)
            y0, y1 = (_log10(b.y0), _log10(b.y1)) if snap.log_y else (b.y0, b.y1)
            rect = _rect(x0, x1, y0, y1)
        else:
            return
        self._rect_marker.set_rect(rect)


def _pow10(v: float) -> float:
    return 10.0**v if v < 308.0 else math.inf


def _log10(v: float) -> float:
    return math.log10(v) if v > 0 and math.isfinite(v) else math.nan


def _rect(x0: float, x1: float, y0: float, y1: float) -> QRectF | None:
    w, h = x1 - x0, y1 - y0
    if not all(math.isfinite(v) for v in (x0, y0, w, h)) or not (w > 0 and h > 0):
        return None
    return QRectF(x0, y0, w, h)

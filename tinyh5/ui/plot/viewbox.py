"""``TinyViewBox``: the plot's pyqtgraph ``ViewBox`` (contract 4.4.5, 6.3) [PL14][PL18].

* **Wheel** in the plot area: zooms X and Y of this view about the pointer, by pyqtgraph's
  ``1.02 ** (delta * wheelScaleFactor)`` (one 120-unit notch scales each span by
  ``1.02 ** -15`` = 0.743 [TS9]), and the Y of the linked right-axis view by the same factor about
  the pointer's height in that view (the plot-area wheel never reaches the right view by
  itself [PL14]). A wheel over an axis zooms that axis only (pyqtgraph's ``AxisItem`` calls
  :meth:`wheelEvent` with ``axis``).
* **Drag** with the left (or middle) button pans; the right view's Y pans by the same pixels.
  An axis drag pans that axis only.
* **Shift+drag** draws a zoom box; on release X and Y are set to the box exactly (no padding)
  and the right view's Y to the same pixel band. The box is decided per drag, when it starts.
  pyqtgraph's own box mode is not switched on for the drag: ``setMouseMode(PanMode)`` afterwards
  drops its scale-box item without removing it (``ViewBox.py:377-378``), which would leave one
  hidden item in the scene per box zoom. :meth:`cancel_box_drag` ends a box drag without zooming
  (Escape, 6.2).
* **No menu, no name, explicit ranges** (rule 27): ``enableMenu=False``, never ``name=`` (named
  views join class-level registries [PL2]), auto range off from the start (pyqtgraph's
  automatic ranges stick at ±1.005e6 before layout and are wrong from 1e13 [TS11]).
* **No keys**: :meth:`keyPressEvent` ignores every key, so pyqtgraph's zoom-history keys (-, +,
  =, Backspace) never act and the view's key map (6.2) has them all.
* :attr:`rangeChangedByUser` carries ``((x0, x1), (y0, y1))`` once per wheel event, pan move or
  box zoom that changed this view's range.

**Mapping.** Pointer positions are turned into view coordinates here, from the view range and
the box's rectangle (:func:`scene_to_view`), never through pyqtgraph's inverted matrix
(``mapSceneToView``): pyqtgraph inverts it through its determinant, the product of the two
scales, which underflows to 0 when both spans are huge (±1e300 on 800 x 600 pixels: then a
pseudo-inverse fallback that NumPy 2.5 deprecates, a warning on every wheel event and an
exception under ``-W error``) and overflows when both are tiny (then an all-zero inverse, every
position mapped to 0). The arithmetic here is overflow-safe (a span that overflows is taken in
halves, as 3.6 sets ranges [TS11]), and a 64-row view at 2.68 x 10^10 rows maps every row back
to itself [CR9].

**Zoom floor.** A zoom in never makes a span narrower than :func:`min_span`: 64 float64 steps of
the range's larger end (at least ``MIN_SPAN_ABS``). Narrower, neighbouring values share a pixel
column; pyqtgraph's own floor (about 10 steps of the centre, ``ViewBox.setRange``) is signed and
does nothing for negative centres. Zooming out stops at pyqtgraph's limits (±1e307), so ranges
stay finite.

Coordinates are taken from the events' scene positions, so a view that receives a plot-area
event for its partner (a right view stacked over the main one) hands it over unchanged.

Thread: UI.
"""

from __future__ import annotations

import math
import weakref
from typing import Final

import pyqtgraph as pg
import shiboken6
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QKeyEvent, QPen, QTransform
from PySide6.QtWidgets import QGraphicsItem

from tinyh5.ui.errors import guarded

__all__ = [
    "BOX_FILL_ALPHA",
    "MIN_BOX_PX",
    "MIN_SPAN_ABS",
    "MIN_SPAN_ULPS",
    "TinyViewBox",
    "min_span",
    "scene_to_view",
]

#: A zoom box narrower or lower than this (logical pixels) zooms nothing: it was a slip, and a
#: 1 px box would zoom one axis by hundreds of times.
MIN_BOX_PX: Final = 3.0
#: Alpha of the zoom box's fill (its outline is opaque).
BOX_FILL_ALPHA: Final = 48
#: A zoom in stops at a span of this many float64 steps (ulps) of the range's larger end.
MIN_SPAN_ULPS: Final = 64
#: ... and at this absolute span, so the view's scale (pixels per unit) stays finite.
MIN_SPAN_ABS: Final = 1e-290

_PAN_BUTTONS: Final = (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton)

type Range = tuple[tuple[float, float], tuple[float, float]]


def _finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


def _alive[V: pg.ViewBox](ref: weakref.ref[V] | None) -> V | None:
    """The view ``ref`` names while its C++ object exists: a view the scene deleted (its
    Python wrapper may outlive it) is treated as unlinked rather than raising."""
    view = None if ref is None else ref()
    return view if view is not None and shiboken6.isValid(view) else None


def _part(lo: float, hi: float, f: float) -> float:
    """``f * (hi - lo)``, overflow-safe: a span that overflows is taken in halves [TS11]."""
    span = hi - lo
    if math.isfinite(span):
        return f * span
    return (f * (hi / 2 - lo / 2)) * 2


def _lerp(lo: float, hi: float, f: float) -> float:
    """``lo + f * (hi - lo)``, overflow-safe."""
    return lo + _part(lo, hi, f)


def min_span(lo: float, hi: float) -> float:
    """The narrowest span a zoom in reaches on the range ``[lo, hi]``: ``MIN_SPAN_ULPS`` float64
    steps of its larger end, and at least ``MIN_SPAN_ABS``."""
    return max(MIN_SPAN_ULPS * math.ulp(max(abs(lo), abs(hi))), MIN_SPAN_ABS)


def _limited(lo: float, hi: float, factor: float) -> float:
    """``factor`` for scaling the span of ``[lo, hi]``, limited so that a zoom in stops at
    :func:`min_span`; 1.0 when the span is already that narrow."""
    span = hi - lo
    if factor >= 1.0 or not math.isfinite(span):
        return factor
    floor = min_span(lo, hi)
    if span * factor >= floor:
        return factor
    return min(1.0, floor / span) if span > 0 else 1.0


def _widened(lo: float, hi: float) -> tuple[float, float]:
    """``(lo, hi)`` widened about its centre to :func:`min_span` when it is narrower."""
    floor = min_span(lo, hi)
    if hi - lo >= floor:
        return lo, hi
    centre = lo / 2 + hi / 2
    return centre - floor / 2, centre + floor / 2


def _fractions(view: pg.ViewBox, scene_pos: QPointF) -> tuple[float, float]:
    """Where ``scene_pos`` lies in ``view``'s rectangle: (0, 0) at its left/top corner, (1, 1)
    at its right/bottom one; NaN while the view has no size."""
    p = view.mapFromScene(scene_pos)
    rect = view.rect()
    w, h = rect.width(), rect.height()
    if not (w > 0 and h > 0):
        return math.nan, math.nan
    return (p.x() - rect.left()) / w, (p.y() - rect.top()) / h


def scene_to_view(view: pg.ViewBox, scene_pos: QPointF) -> tuple[float, float]:
    """``scene_pos`` in ``view``'s data coordinates, computed from its current view range and
    rectangle: the inverse of pyqtgraph's ``updateMatrix`` without inverting a matrix, so it
    holds for every finite range (see the module docstring; ``PlotView``'s hover and click
    can use it too). NaN while the view has no size."""
    fx, fy = _fractions(view, scene_pos)
    (x0, x1), (y0, y1) = view.state["viewRange"]
    if view.state["xInverted"]:
        fx = 1.0 - fx
    if not view.state["yInverted"]:  # view y grows upwards: the top edge is y1
        fy = 1.0 - fy
    return _lerp(float(x0), float(x1), fx), _lerp(float(y0), float(y1), fy)


def _pan_delta(view: pg.ViewBox, last: QPointF, now: QPointF) -> tuple[float, float]:
    """The view-coordinate translation that keeps the data under ``last`` under ``now``."""
    lx, ly = _fractions(view, last)
    nx, ny = _fractions(view, now)
    (x0, x1), (y0, y1) = view.state["viewRange"]
    dx, dy = lx - nx, ly - ny
    if view.state["xInverted"]:
        dx = -dx
    if not view.state["yInverted"]:
        dy = -dy
    return _part(float(x0), float(x1), dx), _part(float(y0), float(y1), dy)


class TinyViewBox(pg.ViewBox):
    """The plot's view box: wheel zoom, drag pan and Shift+drag box zoom, forwarded to a
    linked right-axis view (:meth:`link_right`); no menu, no keys, explicit ranges only."""

    rangeChangedByUser = Signal(object)  # noqa: N815  ((x0, x1), (y0, y1))

    def __init__(self, parent: QGraphicsItem | None = None) -> None:
        super().__init__(parent, enableMenu=False)
        self.disableAutoRange()  # ranges are always set explicitly (rule 27) [TS11]
        self._right: weakref.ref[pg.ViewBox] | None = None  # the right-axis view of a main view
        self._left: weakref.ref[TinyViewBox] | None = None  # the main view of a right view
        self._box = False  # the current left drag draws a zoom box
        self._box_cancelled = False
        self._box_color: QColor | None = None

    # -- links -------------------------------------------------------------------------------
    def link_right(self, right: pg.ViewBox | None) -> None:
        """Make ``right`` this view's right-axis view: its X follows this view's X, and the
        plot-area wheel, pans and box zooms of this view move its Y too [PL14]. ``None``
        unlinks the current right view (no series on the right axis)."""
        old = self.right_view()
        if old is not None and old is not right:
            old.setXLink(None)
            if isinstance(old, TinyViewBox):
                old._left = None
        if right is None:
            self._right = None
            return
        if right is self:
            raise ValueError("a view cannot be its own right-axis view")
        self._right = weakref.ref(right)
        if isinstance(right, TinyViewBox):
            right._left = weakref.ref(self)
        right.setXLink(self)

    def right_view(self) -> pg.ViewBox | None:
        """The linked right-axis view, if any (None once it was deleted)."""
        return _alive(self._right)

    def left_view(self) -> TinyViewBox | None:
        """For a right-axis view: the main view it is linked to (None once it was deleted)."""
        return _alive(self._left)

    # -- appearance --------------------------------------------------------------------------
    def set_box_color(self, color: QColor) -> None:
        """The zoom box's colour (a theme token): a cosmetic 1 px outline and a translucent
        fill. pyqtgraph's default box is yellow."""
        self._box_color = QColor(color)
        pen = QPen(self._box_color)
        pen.setCosmetic(True)
        pen.setWidth(1)
        fill = QColor(self._box_color)
        fill.setAlpha(BOX_FILL_ALPHA)
        box = self.rbScaleBox
        box.setPen(pen)
        box.setBrush(QBrush(fill))

    # -- state -------------------------------------------------------------------------------
    @property
    def box_dragging(self) -> bool:
        """A Shift+drag zoom box is being drawn (and was not cancelled). A right-axis view
        answers for its main view, which draws every plot-area box."""
        left = self.left_view()
        if left is not None:
            return left.box_dragging
        return self._box and not self._box_cancelled

    def cancel_box_drag(self) -> bool:
        """End the zoom box being drawn without zooming (Escape, 6.2). The rest of that drag is
        ignored. True when a box was being drawn."""
        left = self.left_view()
        if left is not None:
            return left.cancel_box_drag()
        if not self.box_dragging:
            return False
        self._box_cancelled = True
        self.rbScaleBox.hide()
        return True

    def user_range(self) -> Range:
        """The view range as plain floats: ``((x0, x1), (y0, y1))``."""
        (x0, x1), (y0, y1) = self.viewRange()
        return (float(x0), float(x1)), (float(y0), float(y1))

    # -- Qt / pyqtgraph overrides ------------------------------------------------------------
    @guarded
    def wheelEvent(self, ev, axis=None):  # noqa: N802
        left = self.left_view()
        if axis is None and left is not None:  # a right view: the main view zooms both
            left.wheelEvent(ev, None)
            return
        if axis in (0, 1):
            mask = [False, False]
            mask[axis] = bool(self.state["mouseEnabled"][axis])
        else:
            mask = [bool(m) for m in self.state["mouseEnabled"]]
        if not any(mask):
            ev.ignore()
            return
        ev.accept()
        factor = 1.02 ** (ev.delta() * self.state["wheelScaleFactor"])
        if factor == 1.0 or not math.isfinite(factor):
            return
        scene_pos = ev.scenePos()
        cx, cy = scene_to_view(self, scene_pos)
        if not _finite(cx, cy):
            return
        before = self.user_range()
        (x0, x1), (y0, y1) = before
        fx = _limited(x0, x1, factor) if mask[0] else 1.0
        fy = _limited(y0, y1, factor) if mask[1] else 1.0
        if fx != 1.0 or fy != 1.0:
            self._resetTarget()
            self.scaleBy(
                x=fx if fx != 1.0 else None, y=fy if fy != 1.0 else None, center=QPointF(cx, cy)
            )
        if axis is None:
            self._scale_right(scene_pos, factor)
        self.sigRangeChangedManually.emit(mask)
        self._emit_if_changed(before)

    @guarded
    def mouseDragEvent(self, ev, axis=None):  # noqa: N802
        left = self.left_view()
        if axis is None and left is not None:  # a right view: the main view pans or zooms both
            left.mouseDragEvent(ev, None)
            return
        if ev.button() not in _PAN_BUTTONS:
            ev.ignore()  # no right-button drag zoom: right-click opens the plot's menu (6.3)
            return
        ev.accept()
        if ev.isStart():
            self._box = (
                axis is None
                and ev.button() == Qt.MouseButton.LeftButton
                and bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            )
            self._box_cancelled = False
        if self._box:
            self._box_step(ev)
        else:
            self._pan_step(ev, axis)

    @guarded
    def keyPressEvent(self, ev: QKeyEvent) -> None:  # noqa: N802
        ev.ignore()  # the plot view's key map handles every plot key (6.2)

    # -- internals ---------------------------------------------------------------------------
    def _scale_right(self, scene_pos: QPointF, factor: float) -> None:
        """The plot-area wheel: the right view's Y by ``factor`` about the pointer."""
        right = self.right_view()
        if right is None or not right.state["mouseEnabled"][1]:
            return
        _, ry = scene_to_view(right, scene_pos)
        (_, _), (r0, r1) = right.viewRange()
        fy = _limited(float(r0), float(r1), factor)
        if math.isfinite(ry) and fy != 1.0:
            right._resetTarget()
            right.scaleBy(y=fy, center=QPointF(0.0, ry))  # X is not scaled: its centre is unused

    def _show_box(self, start: QPointF, end: QPointF) -> None:
        """Draw the zoom box between two scene positions (in view coordinates, so no inverted
        matrix is needed, see the module docstring)."""
        ax, ay = scene_to_view(self, start)
        bx, by = scene_to_view(self, end)
        box = self.rbScaleBox
        w, h = abs(bx - ax), abs(by - ay)
        if not (_finite(ax, ay, bx, by, w, h) and w > 0 and h > 0):
            box.hide()
            return
        box.setPos(QPointF(min(ax, bx), min(ay, by)))
        box.setTransform(QTransform.fromScale(w, h))
        box.show()

    def _box_step(self, ev) -> None:
        if self._box_cancelled:
            if ev.isFinish():
                self._box = self._box_cancelled = False
            return
        start = ev.buttonDownScenePos(Qt.MouseButton.LeftButton)
        end = ev.scenePos()
        if not ev.isFinish():
            self._show_box(start, end)
            return
        self.rbScaleBox.hide()
        self._box = False
        if abs(end.x() - start.x()) < MIN_BOX_PX or abs(end.y() - start.y()) < MIN_BOX_PX:
            return
        ax, ay = scene_to_view(self, start)
        bx, by = scene_to_view(self, end)
        if not _finite(ax, ay, bx, by):
            return
        before = self.user_range()
        enabled = self.state["mouseEnabled"]
        x_range = _widened(min(ax, bx), max(ax, bx)) if enabled[0] else None
        y_range = _widened(min(ay, by), max(ay, by)) if enabled[1] else None
        if x_range is None and y_range is None:
            return
        self._resetTarget()
        self.setRange(xRange=x_range, yRange=y_range, padding=0)
        right = self.right_view()
        if right is not None and right.state["mouseEnabled"][1]:
            _, ra = scene_to_view(right, start)
            _, rb = scene_to_view(right, end)
            if _finite(ra, rb) and ra != rb:
                right._resetTarget()
                right.setYRange(*_widened(min(ra, rb), max(ra, rb)), padding=0)
        self.sigRangeChangedManually.emit(enabled)
        self._emit_if_changed(before)

    def _pan_step(self, ev, axis: int | None) -> None:
        enabled = self.state["mouseEnabled"]
        use_x = bool(enabled[0]) and axis in (None, 0)
        use_y = bool(enabled[1]) and axis in (None, 1)
        if not (use_x or use_y):
            return
        last, now = ev.lastScenePos(), ev.scenePos()
        if last == now:
            return
        dx, dy = _pan_delta(self, last, now)
        if not _finite(dx, dy):
            return
        before = self.user_range()
        self._resetTarget()
        self.translateBy(x=dx if use_x else None, y=dy if use_y else None)
        if axis is None:
            right = self.right_view()
            if right is not None and right.state["mouseEnabled"][1]:
                _, rdy = _pan_delta(right, last, now)
                if math.isfinite(rdy) and rdy != 0.0:
                    right._resetTarget()
                    right.translateBy(y=rdy)
        self.sigRangeChangedManually.emit(enabled)
        self._emit_if_changed(before)

    def _emit_if_changed(self, before: Range) -> None:
        after = self.user_range()
        if after != before:
            self.rangeChangedByUser.emit(after)

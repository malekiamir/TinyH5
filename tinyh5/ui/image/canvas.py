"""``ImageCanvas``: the Image tab's drawing surface (Milestone 5a contract 4.4.2, 6.4) [IM1][IM2]
[IM5]. (pg): imports pyqtgraph, so only ``panel.py`` imports it, inside a function, after
``PlotRuntime.ready`` (rule 48).

**What it draws.** A ``pg.PlotWidget`` with M4's :class:`~tinyh5.ui.plot.viewbox.TinyViewBox`
(row 0 at the top: ``invertY(True)``; square pixels: ``setAspectLocked(True, 1.0)``, both set
after construction), M4's :class:`~tinyh5.ui.plot.axes.RowAxis` for rows (left) and columns
(bottom), so ticks are exact integers up to 10**10 ("10,000,000,000"), the overview and the
detail layer (:class:`~tinyh5.ui.image.model.ImageLayer`, the detail above), the colour bar, the
selected pixel's outline and the focus ring. Data pixel ``(row, col)`` covers
``[col, col + 1) × [row, row + 1)`` of the view, so the overview covers ``(0, 0, cols, rows)``.

**Rule 49.** Every image item is a ``pg.ImageItem(axisOrder="row-major")`` fed only ``uint8``
colormap indices with a 256-entry RGBA lookup table (Qt's ``Indexed8``: 0.07-0.2 ms per render
at 14.7 Mpx) or ``uint8`` RGB/RGBA values, always with ``levels=None``: pyqtgraph never rescales
(25-129 ms for float or int16 at 14.7 Mpx [IM1]) nor downsamples them (an array side above
32,767 would switch its downsampling on, so larger layers are drawn as several items). The
colour bar is a separate 256 × 1 ``uint8`` ramp in its own non-interactive ``pg.ViewBox`` (no
``name=``) with the same lookup table and an axis showing the two level texts; it is never
linked to the image items, and no ``ColorBarItem``, ``HistogramLUTItem`` or ``ImageView`` is
used.

**Bounded drawing (measured here).** Qt's raster engine draws nothing, or the wrong texels, when
an image item's rectangle reaches about 10**11 device pixels (the 1,193 × 977 overview of
``/grid_1e10x1e6`` zoomed to its last 64 rows), and clipping such an item to a parent's shape
failed the same way. So each layer is drawn as *pieces* whose device rectangles stay within
:data:`DRAW_LIMIT_PX` of the view box: a layer that fits is drawn whole; otherwise only its
visible texels plus a margin of :data:`DRAW_MARGIN_PX` are drawn (re-cut when a pan leaves
them), and texels larger than :data:`HUGE_TEXEL_PX` are drawn one by one, each clipped to the
view. A layer's last row or column of blocks may reach past the image (block means of the
rows that exist): it is drawn as its own piece clipped to the image, so every drawn texel covers
exactly its ``kr × kc`` data pixels. Cutting copies at most the visible texels plus the margin
(no value is read or mapped: rule 50 is the controller's).

**Input** (6.4; :meth:`keyPressEvent`, accepted as ``ShortcutOverride`` so window shortcuts
never take these keys [M3:L4]): R and Home fit (:meth:`fit`, then :attr:`resetRequested`); 1
actual pixels (:meth:`actual_pixels`, then :attr:`actualPixelsRequested`); ``+``, ``=`` / ``-``
zoom 1.25× about the centre; arrows pan 10 %; Shift+arrows move the selected pixel by one (the
first one, with no pixel selected, selects the pixel at the centre of the view, so a pixel can
be chosen without a mouse) and pan to keep it in view; PgUp / PgDown ask for the previous / next
slice; Return, Enter show the selected pixel in the data grid; Escape ends a box drag, else
clears the selection; Menu and Shift+F10 ask for the image menu; Tab and Shift+Tab leave the
canvas. Mouse: the wheel zooms about the pointer (0.743× per notch), a drag pans, Shift+drag
zooms to a box, a double-click fits, a click selects a pixel, a right-click asks for the menu,
hover reports the pixel under the pointer (at most 60 times a second: pyqtgraph's
``mouseRateLimit``). Zooming stops at :data:`MAX_DEVICE_PX_PER_PIXEL` device pixels per data
pixel and at :data:`MIN_FIT_FRACTION` of the fitted size (pyqtgraph view limits, recomputed when
the view box is resized; Actual Pixels is always reachable).

**Signals.** :attr:`rangeChanged` carries the :class:`~tinyh5.ui.image.model.ViewRect` whenever
the visible rectangle changes: once per wheel event, drag move or box zoom, and also after
keys, :meth:`fit`, :meth:`actual_pixels`, :meth:`zoom`, :meth:`set_view_rect`,
:meth:`set_square` and a resize of the view box (the device target changed), so the controller
can follow every change from this one signal. :attr:`pixelHovered` and :attr:`pixelClicked`
carry ``(row, col)`` as Python ints (row 9,999,999,999 of a 10**10-row image arrives exactly),
or None (outside the image; a click outside it, Escape and a double-click's restore clear the
selection).

**Rule 27.** ``enableMenu=False``, ``hideButtons()``, ``scene().contextMenu = []``; ranges are
explicit; :meth:`close` is ``QGraphicsView.close(self)``; nothing in a ``paint()`` or
``boundingRect()`` starts work (rule 13).

**Paint trace.** Every frame is timed into the ``PaintTrace`` of :meth:`set_paint_trace` as an
``"image"`` entry (a PNG render as ``"image export"``): the watchdog's "UI image … ms".

**Additions to contract 4.4.2** (the panel, the controller's tests and ``imagedriver`` use
them): :meth:`set_dataset`, :meth:`set_description`, :meth:`set_backdrop`,
:meth:`apply_theme`, :meth:`selected`, :meth:`hovered`, :meth:`image_size`,
:meth:`overview_layer`, :meth:`detail_layer`, :meth:`drawn_pieces`, :meth:`lut`,
:meth:`colorbar_visible`, :meth:`colorbar_texts`, :meth:`export_mode`, :attr:`paint_trace`
and :meth:`pixel_at`.

Thread: UI.
"""

from __future__ import annotations

import contextlib
import math
import operator
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import pyqtgraph as pg
import shiboken6
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFocusEvent,
    QImage,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QRegion,
)
from PySide6.QtWidgets import QGraphicsItem, QGraphicsRectItem, QGraphicsView, QWidget

from tinyh5.services.plot_axes import AxisSpec
from tinyh5.ui.errors import guarded
from tinyh5.ui.image.colormaps import LUT_SIZE
from tinyh5.ui.image.colormaps import lut as colormap_lut
from tinyh5.ui.image.model import ImageLayer, ViewRect
from tinyh5.ui.plot.axes import RowAxis
from tinyh5.ui.plot.export import PNG_SCALE
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.plot.viewbox import TinyViewBox, scene_to_view
from tinyh5.ui.theme import log_override_error

if TYPE_CHECKING:
    from tinyh5.ui.grid.controller import PaintTrace

__all__ = [
    "COLORBAR_GAP_PX",
    "COLORBAR_WIDTH_PX",
    "COLUMN_AXIS",
    "DRAW_LIMIT_PX",
    "DRAW_MARGIN_PX",
    "FOCUS_RING_PX",
    "HUGE_TEXEL_PX",
    "ITEM_MAX_SIDE",
    "KEY_PAN_FRACTION",
    "KEY_ZOOM_FACTOR",
    "MARKER_MIN_PX",
    "MAX_DEVICE_PX_PER_PIXEL",
    "MIN_FIT_FRACTION",
    "ROW_AXIS_SPEC",
    "TRACE_EXPORT",
    "TRACE_PART",
    "DrawnPiece",
    "ImageCanvas",
    "render_png",
]

#: The paint-trace part of a frame of the image ("UI image … ms" in stall reports, 4.5 #7).
TRACE_PART: Final = "image"
#: The paint-trace part of a frame rendered for a PNG export.
TRACE_EXPORT: Final = "image export"
#: + / = / - zoom by this factor about the centre (6.4).
KEY_ZOOM_FACTOR: Final = 1.25
#: Arrow keys pan by this share of the visible span (6.4).
KEY_PAN_FRACTION: Final = 0.1
#: Zooming in stops at this many device pixels per data pixel (4.4.2).
MAX_DEVICE_PX_PER_PIXEL: Final = 64
#: Zooming out stops when the image is this many times smaller than fitted (4.4.2: "fit / 4").
MIN_FIT_FRACTION: Final = 4
#: pyqtgraph switches an ``ImageItem``'s own downsampling on above this many texels a side
#: (``ImageItem.setImage``), so no item gets a larger array (rule 49).
ITEM_MAX_SIDE: Final = 32_767
#: A drawn piece reaches at most this many device pixels beyond the view box (Qt's fast image
#: path keeps device coordinates within ±32,767; far larger ones were drawn wrongly, see the
#: module docstring).
DRAW_LIMIT_PX: Final = 8_192.0
#: A cut layer keeps this many device pixels of texels beyond each side of the view, so pans
#: within it need no new cut.
DRAW_MARGIN_PX: Final = 2_048.0
#: Texels taller or wider than this (device pixels) are drawn one by one, clipped to the view.
HUGE_TEXEL_PX: Final = 2_048.0
#: The colour bar's width and its gap from the image (logical pixels).
COLORBAR_WIDTH_PX: Final = 16
COLORBAR_GAP_PX: Final = 10
#: The selected pixel's outline is at least this many logical pixels a side.
MARKER_MIN_PX: Final = 7.0
#: Width of the focus ring drawn while the canvas has the focus.
FOCUS_RING_PX: Final = 2
#: The axes: rows on the left, columns at the bottom (RowAxis: exact integer ticks).
ROW_AXIS_SPEC: Final = AxisSpec(kind="row", title="Row")
COLUMN_AXIS: Final = AxisSpec(kind="row", title="Column")

type Which = Literal["overview", "detail"]
type Pixel = tuple[int, int]

_BACKDROP_Z: Final = 1.0
_OVERVIEW_Z: Final = 2.0
_DETAIL_Z: Final = 3.0
_MARKER_Z: Final = 10.0
#: The colour bar's columns in the plot item's grid layout (the view box is column 1, the
#: right axis column 2; ``ColorBarItem`` inserts itself the same way).
_GAP_COL: Final = 3
_BAR_COL: Final = 4
_BAR_AXIS_COL: Final = 5
_BAR_ROW: Final = 2
#: The ramp the colour bar draws: indices 0..255 bottom to top (slot 0, NaN, is below the
#: visible range [1, 256]).
_RAMP: Final = np.arange(LUT_SIZE, dtype=np.uint8).reshape(LUT_SIZE, 1)

_MOD_MASK: Final = (
    Qt.KeyboardModifier.ShiftModifier
    | Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)
_NONE: Final = int(Qt.KeyboardModifier.NoModifier.value)
_SHIFT: Final = int(Qt.KeyboardModifier.ShiftModifier.value)
_K_R: Final = int(Qt.Key.Key_R.value)
_K_HOME: Final = int(Qt.Key.Key_Home.value)
_K_1: Final = int(Qt.Key.Key_1.value)
_K_PLUS: Final = int(Qt.Key.Key_Plus.value)
_K_EQUAL: Final = int(Qt.Key.Key_Equal.value)
_K_MINUS: Final = int(Qt.Key.Key_Minus.value)
_K_LEFT: Final = int(Qt.Key.Key_Left.value)
_K_RIGHT: Final = int(Qt.Key.Key_Right.value)
_K_UP: Final = int(Qt.Key.Key_Up.value)
_K_DOWN: Final = int(Qt.Key.Key_Down.value)
_K_PGUP: Final = int(Qt.Key.Key_PageUp.value)
_K_PGDOWN: Final = int(Qt.Key.Key_PageDown.value)
_K_MENU: Final = int(Qt.Key.Key_Menu.value)
_K_F10: Final = int(Qt.Key.Key_F10.value)
_K_ESCAPE: Final = int(Qt.Key.Key_Escape.value)
_RETURN_KEYS: Final = frozenset({int(Qt.Key.Key_Return.value), int(Qt.Key.Key_Enter.value)})
_ARROWS: Final = frozenset({_K_LEFT, _K_RIGHT, _K_UP, _K_DOWN})
#: Keys the canvas always takes, with these modifiers (the keypad flag is ignored).
_ALWAYS_KEYS: Final[frozenset[tuple[int, int]]] = frozenset(
    {
        (_K_R, _NONE),
        (_K_HOME, _NONE),
        (_K_1, _NONE),
        (_K_PLUS, _NONE),
        (_K_PLUS, _SHIFT),  # "+" is Shift+= on many layouts
        (_K_EQUAL, _NONE),
        (_K_MINUS, _NONE),
        (_K_PGUP, _NONE),
        (_K_PGDOWN, _NONE),
        (_K_MENU, _NONE),
        (_K_F10, _SHIFT),
        *((k, _NONE) for k in _ARROWS),
        *((k, _SHIFT) for k in _ARROWS),
    }
)


# =============================================================================================
# piece planning (pure arithmetic; Python ints for data positions)
# =============================================================================================
@dataclass(frozen=True, slots=True)
class _Segment:
    """Texels ``[a, b)`` of a layer along one axis, drawn over data ``[lo, hi)``."""

    a: int
    b: int
    lo: float
    hi: float


@dataclass(frozen=True, slots=True)
class _Axis:
    """What one axis of the view shows: data ``[v0, v1)`` over ``dev`` device pixels."""

    v0: float
    v1: float
    dev: float

    @property
    def px(self) -> float:
        """Device pixels per data pixel (0 while the view box has no size)."""
        span = self.v1 - self.v0
        return self.dev / span if span > 0 and self.dev > 0 else 0.0


@dataclass(frozen=True, slots=True)
class DrawnPiece:
    """One image item of a drawn layer: texels ``[i0, i1) × [j0, j1)`` of the layer shown over
    the data rectangle ``rect`` (x = columns, y = rows). The ``item`` is the ``pg.ImageItem``."""

    i0: int
    i1: int
    j0: int
    j1: int
    rect: QRectF
    item: Any


@dataclass(frozen=True, slots=True)
class _Run:
    """One axis of a layer: ``n`` texels of ``k`` data pixels from data ``start``, in an image
    that ends at data ``extent``."""

    n: int
    start: int
    k: int
    extent: int

    def lo(self, t: int) -> int:
        """Data position where texel ``t`` starts."""
        return self.start + t * self.k


def _segments(run: _Run, a: int, b: int, clip: tuple[float, float] | None) -> list[_Segment]:
    """Texels ``[a, b)`` of ``run`` as drawable segments: at most :data:`ITEM_MAX_SIDE` texels
    each, the layer's last texel on its own when it reaches past the image's end (clipped
    there), and with ``clip`` (huge texels) one segment per texel clipped to that data range."""
    out: list[_Segment] = []
    if clip is not None:
        for t in range(a, b):
            lo = max(float(run.lo(t)), clip[0])
            hi = min(float(run.lo(t + 1)), float(run.extent), clip[1])
            if hi > lo:
                out.append(_Segment(t, t + 1, lo, hi))
        return out
    partial = run.lo(run.n) > run.extent
    stop = b - 1 if partial and b == run.n else b
    t = a
    while t < stop:
        u = min(stop, t + ITEM_MAX_SIDE)
        out.append(_Segment(t, u, float(run.lo(t)), float(run.lo(u))))
        t = u
    if stop < b:
        lo, hi = run.lo(b - 1), run.extent
        if hi > lo:
            out.append(_Segment(b - 1, b, float(lo), float(hi)))
    return out


def _axis_plan(
    run: _Run, view: _Axis | None, current: tuple[int, int] | None
) -> tuple[tuple[int, int], list[_Segment]]:
    """The texel window of one axis of a layer and its segments (module docstring: whole when
    it fits within :data:`DRAW_LIMIT_PX`, else the visible texels plus a margin, kept while a
    pan stays inside it; texels above :data:`HUGE_TEXEL_PX` one by one, clipped to the view)."""
    n, start, k = run.n, run.start, run.k
    end = min(run.lo(n), run.extent)
    if n <= 0 or end <= start:
        return (0, 0), []
    px = 0.0 if view is None else view.px
    if px <= 0.0 or view is None:
        return (0, n), _segments(run, 0, n, None)
    d0, d1 = (start - view.v0) * px, (end - view.v0) * px
    if n <= ITEM_MAX_SIDE and d0 >= -DRAW_LIMIT_PX and d1 <= view.dev + DRAW_LIMIT_PX:
        return (0, n), _segments(run, 0, n, None)
    va = min(max(math.floor((view.v0 - start) / k), 0), n)
    vb = min(max(math.ceil((view.v1 - start) / k), 0), n)
    if va >= vb:
        return (0, 0), []
    texel = k * px
    if texel > HUGE_TEXEL_PX:
        pad = (view.v1 - view.v0) * 0.5
        return (va, vb), _segments(run, va, vb, (view.v0 - pad, view.v1 + pad))
    if current is not None:
        a, b = current
        if (
            a <= va
            and vb <= b
            and (run.lo(a) - view.v0) * px >= -DRAW_LIMIT_PX
            and (min(run.lo(b), run.extent) - view.v0) * px <= view.dev + DRAW_LIMIT_PX
        ):
            return (a, b), _segments(run, a, b, None)
    margin = max(1, int(DRAW_MARGIN_PX // texel))
    a, b = max(0, va - margin), min(n, vb + margin)
    return (a, b), _segments(run, a, b, None)


def _cosmetic_pen(color: QColor) -> QPen:
    pen = QPen(QColor(color))
    pen.setCosmetic(True)
    pen.setWidth(1)
    return pen


# =============================================================================================
# graphics items
# =============================================================================================
class _LayerView:
    """Draws one :class:`ImageLayer` as pieces (``pg.ImageItem``\\ s in the view box, module
    docstring). Not a QObject: the canvas owns it; its items belong to the scene."""

    def __init__(self, box: pg.ViewBox, z: float) -> None:
        self._box = box
        self._z = z
        self.layer: ImageLayer | None = None
        self._windows: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._pieces: list[DrawnPiece] = []

    @property
    def pieces(self) -> tuple[DrawnPiece, ...]:
        return tuple(self._pieces)

    def show(
        self,
        layer: ImageLayer | None,
        lut: NDArray[np.uint8],
        size: tuple[int, int] | None,
        view: tuple[_Axis, _Axis] | None,
    ) -> None:
        """Draw ``layer`` (None: nothing), re-setting every item's array (the controller may
        have mapped more of its index in place)."""
        self.layer = layer
        self._windows = None
        self._apply(lut, size, view, force=True)

    def refresh(
        self, lut: NDArray[np.uint8], size: tuple[int, int] | None, view: tuple[_Axis, _Axis] | None
    ) -> None:
        """Follow a change of the view or the image size: new cuts only where needed."""
        self._apply(lut, size, view, force=False)

    def set_lut(self, lut: NDArray[np.uint8]) -> None:
        layer = self.layer
        if layer is None or layer.rgb:
            return
        for piece in self._pieces:
            piece.item.setLookupTable(lut)

    def _source(self) -> NDArray[Any] | None:
        layer = self.layer
        if layer is None:
            return None
        return layer.values if layer.rgb else layer.index

    def _apply(
        self,
        lut: NDArray[np.uint8],
        size: tuple[int, int] | None,
        view: tuple[_Axis, _Axis] | None,
        *,
        force: bool,
    ) -> None:
        layer = self.layer
        source = self._source()
        if layer is None or source is None:
            self._windows = None
            self._drop_items(0)
            return
        h, w = layer.shape
        r_end, c_end = layer.data_rows()[1], layer.data_cols()[1]
        rows, cols = size if size is not None else (r_end, c_end)
        row_view, col_view = (None, None) if view is None else view
        current = self._windows
        rwin, rsegs = _axis_plan(
            _Run(h, layer.r0, layer.kr, rows), row_view, None if current is None else current[0]
        )
        cwin, csegs = _axis_plan(
            _Run(w, layer.c0, layer.kc, cols), col_view, None if current is None else current[1]
        )
        self._windows = (rwin, cwin)
        plan = [(rs, cs) for rs in rsegs for cs in csegs]
        same = not force and len(plan) == len(self._pieces)
        if same:
            for (rs, cs), piece in zip(plan, self._pieces, strict=True):
                if (rs.a, rs.b, cs.a, cs.b) != (piece.i0, piece.i1, piece.j0, piece.j1):
                    same = False
                    break
        if same:
            pieces = []
            for (rs, cs), old in zip(plan, self._pieces, strict=True):
                rect = QRectF(cs.lo, rs.lo, cs.hi - cs.lo, rs.hi - rs.lo)
                if rect != old.rect:
                    old.item.setRect(rect)
                pieces.append(DrawnPiece(old.i0, old.i1, old.j0, old.j1, rect, old.item))
            self._pieces = pieces
            return
        self._drop_items(len(plan))
        pieces = []
        for k, (rs, cs) in enumerate(plan):
            item = self._pieces[k].item if k < len(self._pieces) else self._new_item()
            block = source[rs.a : rs.b, cs.a : cs.b]
            if not block.flags.c_contiguous:
                block = np.ascontiguousarray(block)
            if layer.rgb:
                item.setImage(block, autoLevels=False, levels=None, lut=None)
            else:
                item.setImage(block, autoLevels=False, levels=None, lut=lut)
            rect = QRectF(cs.lo, rs.lo, cs.hi - cs.lo, rs.hi - rs.lo)
            item.setRect(rect)
            pieces.append(DrawnPiece(rs.a, rs.b, cs.a, cs.b, rect, item))
        self._pieces = pieces

    def _new_item(self) -> Any:
        item = pg.ImageItem(axisOrder="row-major")
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        item.setAcceptHoverEvents(False)
        item.setZValue(self._z)
        self._box.addItem(item, ignoreBounds=True)
        return item

    def _drop_items(self, keep: int) -> None:
        """Remove the items beyond the first ``keep`` from the view box."""
        extra = self._pieces[keep:]
        self._pieces = self._pieces[:keep]
        for piece in extra:
            item = piece.item
            if shiboken6.isValid(item) and item.scene() is not None:
                self._box.removeItem(item)


class _PixelMarker(pg.GraphicsObject):
    """The selected pixel: a 1 px outline around it in the focus-ring colour with a 1 px halo
    of the background colour outside, at least :data:`MARKER_MIN_PX` logical pixels a side
    whatever the zoom."""

    def __init__(self) -> None:
        super().__init__()
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setAcceptHoverEvents(False)
        self.setZValue(_MARKER_Z)
        self._color = QColor("black")
        self._halo = QColor("white")
        self._hw = MARKER_MIN_PX / 2
        self._hh = MARKER_MIN_PX / 2
        self.hide()

    def set_colors(self, color: QColor, halo: QColor) -> None:
        self._color = QColor(color)
        self._halo = QColor(halo)
        self.update()

    def set_half_size(self, hw: float, hh: float) -> None:
        if (hw, hh) != (self._hw, self._hh):
            self.prepareGeometryChange()
            self._hw, self._hh = hw, hh

    def boundingRect(self) -> QRectF:  # noqa: N802
        hw, hh = self._hw + 2, self._hh + 2
        return QRectF(-hw, -hh, 2 * hw, 2 * hh)

    @guarded
    def paint(self, p: QPainter, *_args: object) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setBrush(Qt.BrushStyle.NoBrush)
        hw, hh = self._hw, self._hh
        p.setPen(_cosmetic_pen(self._halo))
        p.drawRect(QRectF(-hw - 1, -hh - 1, 2 * hw + 2, 2 * hh + 2))
        p.setPen(_cosmetic_pen(self._color))
        p.drawRect(QRectF(-hw, -hh, 2 * hw, 2 * hh))


class _ColorBar:
    """The colour bar (rule 49): a non-interactive ``pg.ViewBox`` (no ``name=``) right of the
    image holding an ``ImageItem`` of the 256 × 1 ``uint8`` ramp with the image's lookup table
    and ``levels=None`` (y range ``[1, 256]``, so the NaN slot is never shown), and an axis
    whose two ticks are the level texts. Never linked to the image items. Not a QObject."""

    def __init__(self, plot_item: Any, theme: PlotTheme, lut: NDArray[np.uint8]) -> None:
        self._layout = plot_item.layout
        self.box = pg.ViewBox(enableMenu=False)
        self.box.setMouseEnabled(False, False)
        self.box.disableAutoRange()
        self.box.setMinimumWidth(COLORBAR_WIDTH_PX)
        self.box.setMaximumWidth(COLORBAR_WIDTH_PX)
        self.box.setRange(xRange=(0.0, 1.0), yRange=(1.0, float(LUT_SIZE)), padding=0)
        self.ramp = pg.ImageItem(axisOrder="row-major")
        self.ramp.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.ramp.setImage(_RAMP, autoLevels=False, levels=None, lut=lut)
        self.ramp.setRect(QRectF(0.0, 0.0, 1.0, float(LUT_SIZE)))
        self.box.addItem(self.ramp, ignoreBounds=True)
        self.axis = pg.AxisItem("right")
        self.axis.linkToView(self.box)
        self.axis.setStyle(hideOverlappingLabels=False)
        self.texts: tuple[str, str] = ("", "")
        self._set_ticks()
        self.visible = False
        self.set_visible(True)
        self.apply_theme(theme)

    def set_lut(self, lut: NDArray[np.uint8]) -> None:
        self.ramp.setLookupTable(lut)

    def set_texts(self, texts: tuple[str, str]) -> None:
        lo, hi = texts
        if (lo, hi) != self.texts:
            self.texts = (str(lo), str(hi))
            self._set_ticks()

    def set_visible(self, on: bool) -> None:
        on = bool(on)
        if on == self.visible:
            return
        self.visible = on
        layout = self._layout
        if on:
            layout.setColumnFixedWidth(_GAP_COL, COLORBAR_GAP_PX)
            layout.addItem(self.box, _BAR_ROW, _BAR_COL)
            layout.addItem(self.axis, _BAR_ROW, _BAR_AXIS_COL)
            self.box.show()
            self.axis.show()
        else:
            layout.removeItem(self.box)
            layout.removeItem(self.axis)
            self.box.hide()
            self.axis.hide()
            layout.setColumnFixedWidth(_GAP_COL, 0)

    def apply_theme(self, theme: PlotTheme) -> None:
        self.axis.setPen(pg.mkPen(QColor(theme.axis), width=1))
        self.axis.setTextPen(pg.mkPen(QColor(theme.tick_text), width=1))
        self.box.setBorder(pg.mkPen(QColor(theme.axis), width=1))

    def _set_ticks(self) -> None:
        lo, hi = self.texts
        self.axis.setTicks([[(1.0, lo), (float(LUT_SIZE), hi)]])


# =============================================================================================
# the canvas
# =============================================================================================
class ImageCanvas(pg.PlotWidget):
    """The Image tab's drawing surface (module docstring). ``theme`` gives every colour.
    Parent: the ``ImagePanel``. Thread: UI."""

    rangeChanged = Signal(object)  # noqa: N815  ViewRect
    pixelHovered = Signal(object)  # noqa: N815  (row, col) Python ints, or None
    pixelClicked = Signal(object)  # noqa: N815  (row, col), or None (selection cleared)
    resetRequested = Signal()  # noqa: N815  double-click, R, Home (the canvas has fitted)
    actualPixelsRequested = Signal()  # noqa: N815  1 (the canvas shows actual pixels)
    sliceStepRequested = Signal(object)  # noqa: N815  PgUp -1 / PgDown +1 (R10: no Signal(int))
    showInDataRequested = Signal()  # noqa: N815  Return / Enter with a selected pixel
    contextMenuRequested = Signal(object)  # noqa: N815  global QPoint

    def __init__(self, theme: PlotTheme, parent: QWidget | None = None) -> None:
        vb = TinyViewBox()
        left = RowAxis("left", ROW_AXIS_SPEC, theme=theme)
        bottom = RowAxis("bottom", COLUMN_AXIS, theme=theme)
        super().__init__(
            parent,
            background=QColor(theme.background),
            viewBox=vb,
            enableMenu=False,
            axisItems={"left": left, "bottom": bottom},
        )
        vb.invertY(True)  # row 0 at the top
        vb.setAspectLocked(True, 1.0)  # square pixels until set_square(False)
        self.setObjectName("imageCanvas")
        self.setAccessibleName("Image")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        plot_item = self.getPlotItem()
        plot_item.hideButtons()
        self.scene().contextMenu = []  # rule 27: no pyqtgraph scene menu
        self._theme = theme
        self._vb = vb
        self._axes = (left, bottom)
        self._trace: PaintTrace | None = None
        self._size: tuple[int, int] | None = None
        self._square = True
        self._lut = colormap_lut("gray")
        self._overview = _LayerView(vb, _OVERVIEW_Z)
        self._detail = _LayerView(vb, _DETAIL_Z)
        self._selected: Pixel | None = None
        self._before_click: Pixel | None = None
        self._hovered: Pixel | None = None
        self._exporting = False
        self._limits: tuple[float, float, float, float] | None = None
        self._backdrop = QGraphicsRectItem()
        self._backdrop.setPen(QPen(Qt.PenStyle.NoPen))
        self._backdrop.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._backdrop.setZValue(_BACKDROP_Z)
        self._backdrop.hide()
        vb.addItem(self._backdrop, ignoreBounds=True)
        self._backdrop_on = False
        self._marker = _PixelMarker()
        vb.addItem(self._marker, ignoreBounds=True)
        self._bar = _ColorBar(plot_item, theme, self._lut)

        vb.sigRangeChanged.connect(self._on_range_changed)
        vb.sigResized.connect(self._on_resized)
        scene = self.scene()
        scene.sigMouseMoved.connect(self._on_mouse_moved)
        scene.sigMouseClicked.connect(self._on_mouse_clicked)
        self.apply_theme(theme)
        self.fit()

    # =========================================================================== lifetime
    def close(self) -> bool:
        """``QGraphicsView.close(self)`` (M4 rule 27 [PL27]); the canvas is deleted with its
        panel's ``deleteLater()``."""
        return bool(QGraphicsView.close(self))

    # =========================================================================== content
    def set_dataset(self, name: str) -> None:
        """The accessible name "Image of {name}" (5.4)."""
        self.setAccessibleName(f"Image of {name}" if name else "Image")

    def set_description(self, text: str) -> None:
        """The accessible description (the panel's "{rows:,} × {cols:,} pixels; …", 5.4)."""
        self.setAccessibleDescription(text)

    def set_image_size(self, rows: int, cols: int) -> None:
        """The image is ``rows × cols`` data pixels (Python ints, 10**10 fine): the axes, the
        zoom limits, the layers' clipping, then :meth:`fit`. A selected pixel outside the new
        size is cleared (no signal)."""
        rows, cols = operator.index(rows), operator.index(cols)
        if rows < 1 or cols < 1:
            raise ValueError(f"an image has at least one pixel a side, not {rows} × {cols}")
        self._size = (rows, cols)
        if self._selected is not None and not self._inside(*self._selected):
            self._selected = None
            self._before_click = None
        self._update_limits()
        self._refresh_layers()
        self._update_backdrop()
        self.fit()
        self._place_marker()

    def image_size(self) -> tuple[int, int] | None:
        """``(rows, cols)`` of :meth:`set_image_size`, or None before it."""
        return self._size

    def set_overview(self, layer: ImageLayer | None) -> None:
        """Draw ``layer`` as the overview (below the detail; its pixels cover
        ``(0, 0, cols, rows)``), or nothing. Call again after the layer's index changed in
        place. A gray layer whose ``index`` is None draws nothing yet."""
        self._overview.show(layer, self._lut, self._size, self._view_axes())

    def set_detail(self, layer: ImageLayer | None) -> None:
        """Draw ``layer`` as the detail, above the overview at its region, or nothing."""
        self._detail.show(layer, self._lut, self._size, self._view_axes())

    def overview_layer(self) -> ImageLayer | None:
        return self._overview.layer

    def detail_layer(self) -> ImageLayer | None:
        return self._detail.layer

    def drawn_pieces(self, which: Which) -> tuple[DrawnPiece, ...]:
        """The image items drawing the overview or the detail now (tests, ``imagedriver``)."""
        return (self._overview if which == "overview" else self._detail).pieces

    def set_lut(self, lut: NDArray[np.uint8]) -> None:
        """The ``(256, 4)`` ``uint8`` RGBA lookup table (``colormaps.lut``) of both layers and
        the colour bar; the items' levels stay None (rule 49)."""
        table = np.asarray(lut)
        if table.dtype != np.uint8 or table.shape != (LUT_SIZE, 4):
            raise ValueError(f"a lookup table is uint8 of shape (256, 4), not {table.shape}")
        self._lut = table
        self._overview.set_lut(table)
        self._detail.set_lut(table)
        self._bar.set_lut(table)

    def lut(self) -> NDArray[np.uint8]:
        """The lookup table in use."""
        return self._lut

    def set_colorbar(self, visible: bool, texts: tuple[str, str]) -> None:
        """Show (or hide) the colour bar with the low and high level texts
        (``ImageLevels.texts``)."""
        self._bar.set_texts(texts)
        self._bar.set_visible(visible)

    def colorbar_visible(self) -> bool:
        return self._bar.visible

    def colorbar_texts(self) -> tuple[str, str]:
        return self._bar.texts

    def set_backdrop(self, color: QColor | None) -> None:
        """Fill the image's rectangle with ``color`` under the layers (the skeleton colour while
        the overview builds, so unbuilt rows show it, 5.1), or nothing (NaN pixels then show
        the canvas background, 7 #6)."""
        self._backdrop_on = color is not None
        if color is not None:
            self._backdrop.setBrush(QBrush(QColor(color)))
        self._update_backdrop()

    def set_square(self, on: bool) -> None:
        """Square pixels (aspect locked 1:1) or stretched to the view box. An image that was
        shown whole is fitted again; otherwise the view keeps its centre."""
        on = bool(on)
        if on == self._square:
            return
        whole = self._shows_whole()
        self._square = on
        self._vb.setAspectLocked(on, 1.0)
        self._update_limits()
        if whole:
            self.fit()

    @property
    def square(self) -> bool:
        """Pixels are square (the aspect is locked)."""
        return self._square

    # =========================================================================== view
    def view_rect(self) -> ViewRect:
        """The visible rectangle in data coordinates."""
        (x0, x1), (y0, y1) = self._vb.user_range()
        return ViewRect(y0, y1, x0, x1)

    def set_view_rect(self, rect: ViewRect) -> None:
        """Show ``rect`` (with square pixels, pyqtgraph widens one side to keep the aspect)."""
        self._vb.setRange(xRange=(rect.c0, rect.c1), yRange=(rect.r0, rect.r1), padding=0)

    def fit(self) -> None:
        """The whole image, centred (stretched: filling the view box)."""
        rows, cols = self._size if self._size is not None else (1, 1)
        self._vb.setRange(xRange=(0.0, float(cols)), yRange=(0.0, float(rows)), padding=0)

    def actual_pixels(self) -> None:
        """One data pixel per device pixel on both axes, about the centre."""
        w, h = self._device_size()
        if w <= 0 or h <= 0:
            return
        (x0, x1), (y0, y1) = self._vb.user_range()
        cx, cy = x0 / 2 + x1 / 2, y0 / 2 + y1 / 2
        self._vb.setRange(
            xRange=(cx - w / 2, cx + w / 2), yRange=(cy - h / 2, cy + h / 2), padding=0
        )

    def zoom(self, factor: float) -> None:
        """Zoom in by ``factor`` (below 1: out) about the centre, within the limits: at most
        :data:`MAX_DEVICE_PX_PER_PIXEL` device pixels per data pixel, at least the fitted size
        divided by :data:`MIN_FIT_FRACTION`."""
        if not (factor > 0 and math.isfinite(factor)):
            raise ValueError(f"a zoom factor is positive and finite, not {factor!r}")
        (x0, x1), (y0, y1) = self._vb.user_range()
        sx, sy = x1 - x0, y1 - y0
        if not (sx > 0 and sy > 0):
            return
        limits = self._limits
        if limits is None:
            fx = fy = factor
        else:
            min_x, max_x, min_y, max_y = limits
            fx = _clamp(factor, sx / max_x, sx / min_x)
            fy = _clamp(factor, sy / max_y, sy / min_y)
            if self._square:
                fx = fy = _clamp(factor, max(sx / max_x, sy / max_y), min(sx / min_x, sy / min_y))
        cx, cy = x0 / 2 + x1 / 2, y0 / 2 + y1 / 2
        nx, ny = sx / fx, sy / fy
        self._vb.setRange(
            xRange=(cx - nx / 2, cx + nx / 2), yRange=(cy - ny / 2, cy + ny / 2), padding=0
        )

    def device_target(self) -> tuple[int, int]:
        """``(rows, cols)`` of device pixels of the view box: its logical size times
        ``devicePixelRatioF()`` (3.4 #2)."""
        w, h = self._device_size()
        return max(0, round(h)), max(0, round(w))

    # =========================================================================== selection
    def set_selected(self, pixel: Pixel | None) -> None:
        """Outline ``pixel`` (``(row, col)``; None: nothing). No signal."""
        if pixel is not None:
            row, col = (operator.index(v) for v in pixel)
            pixel = (row, col)
        self._selected = pixel
        self._place_marker()

    def selected(self) -> Pixel | None:
        """The outlined pixel."""
        return self._selected

    def hovered(self) -> Pixel | None:
        """The pixel under the pointer (the last :attr:`pixelHovered`)."""
        return self._hovered

    def pixel_at(self, scene_pos: QPointF) -> Pixel | None:
        """The data pixel under ``scene_pos`` (logical viewport coordinates) as Python ints,
        or None outside the view box or the image (no inverted matrix: ``scene_to_view``)."""
        if self._size is None or not self._box_rect().contains(scene_pos):
            return None
        x, y = scene_to_view(self._vb, scene_pos)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        row, col = math.floor(y), math.floor(x)
        return (row, col) if self._inside(row, col) else None

    # =========================================================================== appearance
    def set_paint_trace(self, trace: PaintTrace | None) -> None:
        """Record every frame into ``trace`` as an ``"image"`` entry (None: stop)."""
        self._trace = trace

    @property
    def paint_trace(self) -> PaintTrace | None:
        return self._trace

    def apply_theme(self, theme: PlotTheme) -> None:
        """Every colour from ``theme``: background, axes, colour bar, zoom box, the selected
        pixel's outline and the focus ring."""
        self._theme = theme
        self.setBackground(QColor(theme.background))
        for axis in self._axes:
            axis.apply_theme(theme)
        self._bar.apply_theme(theme)
        self._vb.set_box_color(theme.focus_ring)
        self._marker.set_colors(theme.focus_ring, theme.background)
        self.viewport().update()

    @contextlib.contextmanager
    def export_mode(self) -> Iterator[None]:
        """Prepare the canvas for rendering an export (:func:`render_png`): no focus ring, no
        selection outline, the background drawn rather than pyqtgraph's cached pixmap of it;
        everything restored afterwards."""
        marker = self._marker.isVisible()
        cache = self.cacheMode()
        self._exporting = True
        try:
            self._marker.hide()
            self.setCacheMode(QGraphicsView.CacheModeFlag.CacheNone)
            self.scene().prepareForPaint()
            yield
        finally:
            self._exporting = False
            self.setCacheMode(cache)
            if marker:
                self._marker.show()

    # =========================================================================== Qt overrides
    @guarded
    def paintEvent(self, ev: QPaintEvent) -> None:  # noqa: N802
        started = time.perf_counter_ns()
        try:
            super().paintEvent(ev)
        finally:
            trace = self._trace
            if trace is not None:
                ms = (time.perf_counter_ns() - started) / 1e6
                trace.record(TRACE_EXPORT if self._exporting else TRACE_PART, started, ms)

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
            kind = ev.type()
            if (
                kind == QEvent.Type.ShortcutOverride
                and isinstance(ev, QKeyEvent)
                and self._takes_key(ev)
            ):
                ev.accept()
                return True
            if kind == QEvent.Type.DevicePixelRatioChange:
                self._view_resized()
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
        shift = int((ev.modifiers() & _MOD_MASK).value) == _SHIFT
        if key in (_K_R, _K_HOME):
            self.fit()
            self.resetRequested.emit()
        elif key == _K_1:
            self.actual_pixels()
            self.actualPixelsRequested.emit()
        elif key in (_K_PLUS, _K_EQUAL):
            self.zoom(KEY_ZOOM_FACTOR)
        elif key == _K_MINUS:
            self.zoom(1.0 / KEY_ZOOM_FACTOR)
        elif key in _ARROWS and shift:
            self._step_selection(key)
        elif key in _ARROWS:
            self._key_pan(key)
        elif key in (_K_PGUP, _K_PGDOWN):
            self.sliceStepRequested.emit(-1 if key == _K_PGUP else 1)
        elif key in _RETURN_KEYS:
            if self._selected is not None:
                self.showInDataRequested.emit()
        elif key == _K_ESCAPE:
            if not self._vb.cancel_box_drag() and self._selected is not None:
                self._selected = None
                self._place_marker()
                self.pixelClicked.emit(None)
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
        # Tab leaves the canvas (no keyboard trap, 6.4): the scene's focusable view boxes
        # would otherwise keep the focus inside the scene
        return bool(QWidget.focusNextPrevChild(self, next))

    @guarded
    def leaveEvent(self, ev: QEvent) -> None:  # noqa: N802
        super().leaveEvent(ev)
        self._set_hovered(None)

    # =========================================================================== slots
    @guarded
    def _on_range_changed(self, *_args: object) -> None:
        self._refresh_layers()
        self._update_backdrop()
        self._place_marker()
        self.rangeChanged.emit(self.view_rect())

    @guarded
    def _on_resized(self, *_args: object) -> None:
        self._view_resized()

    @guarded
    def _on_mouse_moved(self, scene_pos: QPointF) -> None:
        self._set_hovered(self.pixel_at(scene_pos))

    @guarded
    def _on_mouse_clicked(self, ev: Any) -> None:
        if ev.isAccepted():
            return
        button = ev.button()
        if button == Qt.MouseButton.RightButton:
            self.contextMenuRequested.emit(ev.screenPos().toPoint())
            return
        if button != Qt.MouseButton.LeftButton:
            return
        if ev.double():
            self._selected = self._before_click
            self._place_marker()
            self.pixelClicked.emit(self._selected)
            self.fit()
            self.resetRequested.emit()
            return
        pos = ev.scenePos()
        if not self._box_rect().contains(pos):
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        target = self.pixel_at(pos)
        self._before_click = self._selected
        self._selected = target
        self._place_marker()
        self.pixelClicked.emit(target)

    # =========================================================================== internals
    def _box_rect(self) -> QRectF:
        """The view box's area in scene (logical viewport) coordinates: the rectangle its view
        range is mapped onto (``sceneBoundingRect()`` is half a pixel larger: its pen)."""
        vb = self._vb
        return QRectF(vb.mapRectToScene(vb.rect()))

    def _inside(self, row: int, col: int) -> bool:
        size = self._size
        return size is not None and 0 <= row < size[0] and 0 <= col < size[1]

    def _device_size(self) -> tuple[float, float]:
        """``(width, height)`` of the view box in device pixels."""
        rect = self._box_rect()
        dpr = float(self.devicePixelRatioF())
        return max(0.0, rect.width() * dpr), max(0.0, rect.height() * dpr)

    def _view_axes(self) -> tuple[_Axis, _Axis] | None:
        """``(rows axis, columns axis)`` of the view, or None while it has no size."""
        w, h = self._device_size()
        if w <= 0 or h <= 0:
            return None
        (x0, x1), (y0, y1) = self._vb.user_range()
        return _Axis(y0, y1, h), _Axis(x0, x1, w)

    def _refresh_layers(self) -> None:
        view = self._view_axes()
        self._overview.refresh(self._lut, self._size, view)
        self._detail.refresh(self._lut, self._size, view)

    def _view_resized(self) -> None:
        self._update_limits()
        self._refresh_layers()
        self._update_backdrop()
        self._place_marker()
        self.rangeChanged.emit(self.view_rect())

    def _fit_spans(self, w: float, h: float) -> tuple[float, float]:
        """The data spans of :meth:`fit` on a ``w × h`` view box (any unit, same ratio)."""
        rows, cols = self._size if self._size is not None else (1, 1)
        if not self._square:
            return float(cols), float(rows)
        ratio = w / h
        if cols / rows > ratio:
            return float(cols), cols / ratio
        return rows * ratio, float(rows)

    def _update_limits(self) -> None:
        """pyqtgraph's view limits from the view box's device size: spans of at least
        ``size / MAX_DEVICE_PX_PER_PIXEL`` data pixels and at most the larger of
        ``MIN_FIT_FRACTION`` times the fitted span and the actual-pixels span."""
        w, h = self._device_size()
        if w <= 0 or h <= 0:
            self._limits = None
            self._vb.setLimits(minXRange=None, maxXRange=None, minYRange=None, maxYRange=None)
            return
        fx, fy = self._fit_spans(w, h)
        min_x, min_y = w / MAX_DEVICE_PX_PER_PIXEL, h / MAX_DEVICE_PX_PER_PIXEL
        max_x = max(MIN_FIT_FRACTION * fx, w, min_x)
        max_y = max(MIN_FIT_FRACTION * fy, h, min_y)
        self._limits = (min_x, max_x, min_y, max_y)
        self._vb.setLimits(minXRange=min_x, maxXRange=max_x, minYRange=min_y, maxYRange=max_y)

    def _shows_whole(self) -> bool:
        if self._size is None:
            return True
        rows, cols = self._size
        (x0, x1), (y0, y1) = self._vb.user_range()
        tol_x, tol_y = (x1 - x0) * 1e-6, (y1 - y0) * 1e-6
        return x0 <= tol_x and x1 >= cols - tol_x and y0 <= tol_y and y1 >= rows - tol_y

    def _update_backdrop(self) -> None:
        """The backdrop covers the image's visible part plus half a view on each side (never a
        rectangle of 10**11 device pixels, see the module docstring)."""
        item = self._backdrop
        if not self._backdrop_on or self._size is None:
            item.hide()
            return
        rows, cols = self._size
        (x0, x1), (y0, y1) = self._vb.user_range()
        px, py = (x1 - x0) * 0.5, (y1 - y0) * 0.5
        left, right = max(0.0, x0 - px), min(float(cols), x1 + px)
        top, bottom = max(0.0, y0 - py), min(float(rows), y1 + py)
        if right <= left or bottom <= top:
            item.hide()
            return
        item.setRect(QRectF(left, top, right - left, bottom - top))
        item.show()

    def _place_marker(self) -> None:
        marker = self._marker
        pixel = self._selected
        if pixel is None or not self._inside(*pixel):
            marker.hide()
            return
        row, col = pixel
        (x0, x1), (y0, y1) = self._vb.user_range()
        if not (x0 < col + 1 and col < x1 and y0 < row + 1 and row < y1):
            marker.hide()
            return
        rect = self._box_rect()
        px = rect.width() / (x1 - x0) if x1 > x0 else 0.0
        py = rect.height() / (y1 - y0) if y1 > y0 else 0.0
        half = MARKER_MIN_PX / 2
        marker.set_half_size(max(half, min(px / 2, 1e4)), max(half, min(py / 2, 1e4)))
        marker.setPos(QPointF(col + 0.5, row + 0.5))
        marker.show()

    def _set_hovered(self, pixel: Pixel | None) -> None:
        if pixel != self._hovered:
            self._hovered = pixel
            self.pixelHovered.emit(pixel)

    def _menu_pos(self) -> QPoint:
        """Where a keyboard-opened menu appears: at the selected pixel when it is in view,
        else at the view box's centre (global coordinates)."""
        rect = self._box_rect()
        scene_pos = rect.center()
        pixel = self._selected
        if pixel is not None and self._marker.isVisible():
            at = self._marker.scenePos()
            if rect.contains(at):
                scene_pos = at
        return self.viewport().mapToGlobal(self.mapFromScene(scene_pos))

    def _takes_key(self, ev: QKeyEvent) -> bool:
        key = int(ev.key())
        mods = int((ev.modifiers() & _MOD_MASK).value)
        if (key, mods) in _ALWAYS_KEYS:
            return True
        if key in _RETURN_KEYS and mods == _NONE:
            return self._selected is not None
        if key == _K_ESCAPE and mods == _NONE:
            return self._vb.box_dragging or self._selected is not None
        return False

    def _key_pan(self, key: int) -> None:
        (x0, x1), (y0, y1) = self._vb.user_range()
        if key in (_K_LEFT, _K_RIGHT):
            shift = (x1 - x0) * KEY_PAN_FRACTION * (-1.0 if key == _K_LEFT else 1.0)
            self._vb.setRange(xRange=(x0 + shift, x1 + shift), padding=0)
        else:  # up moves towards row 0 (the top of the image)
            shift = (y1 - y0) * KEY_PAN_FRACTION * (-1.0 if key == _K_UP else 1.0)
            self._vb.setRange(yRange=(y0 + shift, y1 + shift), padding=0)

    def _step_selection(self, key: int) -> None:
        """Shift+arrow: move the selection by one pixel, or select the centre pixel."""
        if self._size is None:
            return
        rows, cols = self._size
        (x0, x1), (y0, y1) = self._vb.user_range()
        if self._selected is None:
            row = math.floor(y0 / 2 + y1 / 2)
            col = math.floor(x0 / 2 + x1 / 2)
        else:
            row, col = self._selected
            if key == _K_LEFT:
                col -= 1
            elif key == _K_RIGHT:
                col += 1
            elif key == _K_UP:
                row -= 1
            else:
                row += 1
        pixel = (min(max(row, 0), rows - 1), min(max(col, 0), cols - 1))
        self._selected = pixel
        self._ensure_visible(*pixel)
        self._place_marker()
        self.pixelClicked.emit(pixel)

    def _ensure_visible(self, row: int, col: int) -> None:
        (x0, x1), (y0, y1) = self._vb.user_range()
        dx = col - x0 if col < x0 else (col + 1 - x1 if col + 1 > x1 else 0.0)
        dy = row - y0 if row < y0 else (row + 1 - y1 if row + 1 > y1 else 0.0)
        if dx or dy:
            self._vb.setRange(xRange=(x0 + dx, x1 + dx), yRange=(y0 + dy, y1 + dy), padding=0)


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(max(value, lo), hi) if lo <= hi else value


# =============================================================================================
# PNG export
# =============================================================================================
def render_png(canvas: ImageCanvas) -> QImage:
    """UI: the canvas (axes and colour bar included; no focus ring and no selection outline)
    at :data:`~tinyh5.ui.plot.export.PNG_SCALE` × its logical size, text antialiased, pixels
    drawn nearest-neighbour (M4 ``export.render_png``'s rules; encode and write it with
    ``export.encode_png``)."""
    viewport = canvas.viewport()
    w, h = max(1, viewport.width()), max(1, viewport.height())
    image = QImage(w * PNG_SCALE, h * PNG_SCALE, QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(float(PNG_SCALE))
    image.fill(canvas.backgroundBrush().color())
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        with canvas.export_mode():
            viewport.render(
                painter, QPoint(0, 0), QRegion(), QWidget.RenderFlag.DrawWindowBackground
            )
    finally:
        painter.end()
    return image

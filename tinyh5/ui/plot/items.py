"""The plot's drawn items (contract 4.4.4, 3.4, 6.4) [PL9][PL12][PL21][PL22][PL23][RV2]. (pg):
imports pyqtgraph.

* :class:`SeriesCurve`: one line series, a ``PlotCurveItem`` with a cosmetic 1 px pen in its
  palette slot's colour (dashed on the right axis, 5.2). ``connect="all"`` with the finite check
  skipped when every point is finite, else ``connect="finite"`` so NaN and ±Inf break the line
  [PL9][PL10][DC10]; antialiased only when it has fewer points than the plot has bucket columns
  (rule 27). Preview joins across unsampled rows (3.4) are a child ``PlotCurveItem`` drawn
  ``connect="pairs"`` with a dotted pen (7 #24).
* :class:`FastScatter`: every scatter series of a plot in one item. Each series is drawn with
  one symbol pixmap per palette slot through ``QPainter.drawPixmapFragments`` [PL21] into a
  cached image (ARGB32 premultiplied, the device pixels of the view box) that a repaint only
  blits: the image is rendered again only when points, visibility, the view range, the plot
  size, the device pixel ratio, a slot or the theme change. A hover or crosshair repaint
  therefore costs about 0.8 ms at 199,999 points on DPR 2 against 36.4 ms drawing the points;
  culling to the exposed rect would not help, it is the whole view [RV2]. The image's bytes are
  asked of a reservation callback first (``plot_buffers``, 3.10); refused, the points are drawn
  directly on every repaint. In vector mode (SVG export) each point is a ``drawEllipse`` [PL24].
* :class:`DensityImage`: a density grid as an ``ImageItem`` with a ``ColorBarItem`` titled
  "Rows per bin (log)" [PL22]: ``log10`` of the counts in float32 on the UI thread, empty bins
  NaN, which pyqtgraph draws transparent; the colour map is viridis sliced to the theme's
  ``density_range``, the part that keeps 3:1 against the plot background [CS5] (7 #14).
* :class:`HistogramBars`: a ``BarGraphItem`` of one series' bins; on Log Y the bars run from
  :data:`LOG_FLOOR` to ``log10(count)``; empty bins draw nothing [PL17][PL23].
* :class:`GridLines`: the major-tick lines of the bottom and left axes in one ``drawLines``
  call, 0.3-0.5 ms where pyqtgraph's axis grid costs 6-25 ms per frame [PL12]. It asks each axis
  for its ticks with the same arguments the axis draws with, so lines and ticks coincide.
* :class:`Crosshair`: two ``InfiniteLine`` s that follow the pointer [PL20][UX11];
  :class:`RowMarker`: an ``InfiniteLine`` at the data grid's current row (7 #5).

Every pen is cosmetic and exactly 1 px wide [PL5] (6.4). Plot coordinates are float64 and
already mapped by the controller (``log10`` under a log axis, non-positive values NaN [PL17]):
pyqtgraph's own log mode, downsampling and clipping are never used (rule 27). ``paint`` and
``boundingRect`` only read arrays the items hold (rule 13); NumPy work in them runs under
``np.errstate`` so extreme coordinates (±1e308, a 64-ulp zoom) never warn [TS12].

**Lifetime** (rule 25, [CR7]): every item is a ``QGraphicsObject`` that the view adds to and
removes from its view box (``removeItem`` leaves nothing to the cyclic garbage collector);
:class:`Crosshair` and :class:`DensityImage` are plain objects that own their pyqtgraph items
and take them out again with ``remove()``; they know their view box or plot item only by weak
reference. No item holds a strong Python reference to its view.

**Files.** pyqtgraph's viridis is loaded once, when this module is imported (``pg.colormap.get``
reads an 8 KB table from pyqtgraph's package and caches it), never while plotting (rule 40).

Thread: UI.
"""

from __future__ import annotations

import math
import operator
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
import pyqtgraph as pg
import shiboken6
from numpy.typing import NDArray
from pyqtgraph.Qt import internals as pg_internals
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import QGraphicsItem

from tinyh5.core.decimate import LinePoints
from tinyh5.services.plot_types import DensitySnapshot
from tinyh5.ui.errors import guarded
from tinyh5.ui.plot.model import SERIES_SLOTS
from tinyh5.ui.plot.theme import DENSITY_COLORMAP, PlotTheme
from tinyh5.ui.theme import log_override_error

__all__ = [
    "CACHE_SIDE_MAX",
    "DENSITY_LUT_POINTS",
    "DENSITY_TITLE",
    "LOG_FLOOR",
    "PEN_WIDTH_PX",
    "SYMBOL_PX",
    "Crosshair",
    "DensityImage",
    "FastScatter",
    "GridLines",
    "HistogramBars",
    "RowMarker",
    "SeriesCurve",
    "axis_length_px",
    "density_colormap",
    "item_pen",
    "major_ticks",
]

#: Every pen of the plot is cosmetic and this wide (logical pixels) [PL5].
PEN_WIDTH_PX: Final = 1
#: Diameter of a scatter symbol in logical pixels (the size FastScatter was measured at
#: [PL21][RV2]).
SYMBOL_PX: Final = 5.0
#: Bottom of a histogram bar on Log Y, in log10 units (half a count): a bar of one value keeps
#: a visible height, and a log axis never sees 0 [PL17] (4.4.4).
LOG_FLOOR: Final = -0.3
#: Title of the density plot's colour bar (4.6).
DENSITY_TITLE: Final = "Rows per bin (log)"
#: Colours sampled from viridis between the theme's ``density_range`` ends.
DENSITY_LUT_POINTS: Final = 256
#: A scatter cache image wider or taller than this many device pixels is not allocated (the
#: points are drawn directly): far beyond any screen, below Qt's 32,767 limit.
CACHE_SIDE_MAX: Final = 16_384

#: Z values inside a view box: grid lines and density under the data, markers above.
GRID_Z: Final = -100.0
DENSITY_Z: Final = -50.0
MARKER_Z: Final = 900.0
CROSSHAIR_Z: Final = 1_000.0

#: viridis, read once at import (module docstring).
_VIRIDIS: Final[Any] = pg.colormap.get(DENSITY_COLORMAP)
#: Fields of one ``QPainter.PixmapFragment``: x, y (centre), source left, top, width, height,
#: scale x, scale y, rotation, opacity.
_FRAGMENT_FIELDS: Final = 10

type FloatArray = NDArray[np.float64]


# =============================================================================================
# helpers
# =============================================================================================
def _slot(slot: int) -> int:
    value = operator.index(slot)
    if not 0 <= value < SERIES_SLOTS:
        raise ValueError(f"slot {value} is not a palette slot (0-{SERIES_SLOTS - 1})")
    return value


def item_pen(color: QColor, style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> QPen:
    """A cosmetic pen exactly :data:`PEN_WIDTH_PX` wide in ``color`` [PL5] (6.4)."""
    pen = pg.mkPen(QColor(color), width=PEN_WIDTH_PX)
    pen.setCosmetic(True)
    pen.setStyle(style)
    return pen


def _float_array(values: object, name: str) -> FloatArray:
    """``values`` as a 1-D float64 array (no copy when it already is one)."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, not of shape {a.shape}")
    return a


def _pair(x: object, y: object) -> tuple[FloatArray, FloatArray]:
    xa, ya = _float_array(x, "x"), _float_array(y, "y")
    if xa.shape != ya.shape:
        raise ValueError(f"x and y differ in length: {xa.shape[0]:,} and {ya.shape[0]:,}")
    return xa, ya


def _finite_rect(x0: float, y0: float, x1: float, y1: float) -> QRectF | None:
    """``QRectF`` from two corners when its width and height are finite and positive."""
    w, h = x1 - x0, y1 - y0
    if not all(math.isfinite(v) for v in (x0, y0, w, h)) or not (w > 0 and h > 0):
        return None
    return QRectF(x0, y0, w, h)


# =============================================================================================
# line series
# =============================================================================================
class SeriesCurve(pg.PlotCurveItem):
    """One line series (4.4.4). ``slot`` is its palette slot (0-7) and ``dashed`` marks a
    right-axis series (5.2). Additions to the contract: :attr:`slot`, :attr:`dashed`,
    :meth:`set_dashed`, :meth:`apply_theme` and :meth:`joins` (the preview-join child)."""

    def __init__(self, slot: int, theme: PlotTheme, *, dashed: bool = False) -> None:
        super().__init__(antialias=False)
        self._slot = _slot(slot)
        self._dashed = bool(dashed)
        self._color = theme.series_color(self._slot)
        self._joins: pg.PlotCurveItem | None = None
        self._apply_pens()

    # -- state ---------------------------------------------------------------------------------
    @property
    def slot(self) -> int:
        """The palette slot (0-7)."""
        return self._slot

    @property
    def dashed(self) -> bool:
        """True for a right-axis series: its pen is dashed (5.2)."""
        return self._dashed

    def joins(self) -> pg.PlotCurveItem | None:
        """The child item that draws the preview joins (None until :meth:`set_joins` first
        drew some)."""
        return self._joins

    # -- data ----------------------------------------------------------------------------------
    def set_points(self, pts: LinePoints, *, columns: int) -> None:
        """Draw ``pts`` (plot coordinates). ``connect="all"`` with the finite check skipped
        when every x and y is finite, else ``connect="finite"``: a NaN or ±Inf point breaks the
        line there [PL9][PL10]. Antialiased only when the series has fewer points than the
        plot's ``columns`` bucket columns (rule 27, 6.4). The arrays are drawn as they are
        (``getData()`` returns them; no copy, no downsampling [TS9])."""
        x, y = _pair(pts.x, pts.y)
        with np.errstate(invalid="ignore"):
            finite = bool(np.isfinite(y).all() and np.isfinite(x).all())
        self.setData(
            x=x,
            y=y,
            connect="all" if finite else "finite",
            skipFiniteCheck=finite,
            antialias=x.shape[0] < operator.index(columns),
        )

    def set_joins(self, x: FloatArray, y: FloatArray) -> None:
        """Dotted joins across rows the preview did not sample (3.4): consecutive points pair
        up (``connect="pairs"``), drawn by a child curve with a cosmetic 1 px ``Qt.DotLine``
        pen in the slot's colour. Empty arrays remove them (the child is hidden and emptied)."""
        xa, ya = _pair(x, y)
        if xa.shape[0] % 2:
            raise ValueError(f"joins come in pairs; got {xa.shape[0]:,} points")
        if xa.shape[0] == 0:
            if self._joins is not None:
                self._joins.setData(x=xa, y=ya)
                self._joins.hide()
            return
        if self._joins is None:
            self._joins = pg.PlotCurveItem(parent=self, antialias=False)
            self._joins.setPen(self._join_pen())
        self._joins.setData(x=xa, y=ya, connect="pairs", skipFiniteCheck=False)
        self._joins.show()

    # -- appearance ----------------------------------------------------------------------------
    def set_slot(self, slot: int, theme: PlotTheme) -> None:
        """Draw the series (and its joins) in palette ``slot`` of ``theme``."""
        self._slot = _slot(slot)
        self._color = theme.series_color(self._slot)
        self._apply_pens()

    def apply_theme(self, theme: PlotTheme) -> None:
        """Re-apply the slot's colour from ``theme`` (a series keeps its slot, 7 #8)."""
        self.set_slot(self._slot, theme)

    def set_dashed(self, dashed: bool) -> None:
        """Dashed (right axis) or solid pen."""
        dashed = bool(dashed)
        if dashed != self._dashed:
            self._dashed = dashed
            self._apply_pens()

    # -- Qt overrides ---------------------------------------------------------------------------
    def boundingRect(self) -> QRectF:  # noqa: N802
        # pyqtgraph bounds a series without one finite Y (a never-written gap) by NaN (NumPy's
        # nanmin of nothing). Qt turns an item's rect into device pixels with a float-to-int
        # conversion that is undefined for NaN: 0 on arm64 (a 1 px strip of the plot is
        # repainted on every update), INT_MIN on x86-64 (nothing is). Such a series draws
        # nothing, so its rect is empty on every platform; the line it replaces is still
        # erased (``prepareGeometryChange`` repaints the rect painted before).
        try:
            rect = super().boundingRect()
            if any(math.isnan(v) for v in (rect.x(), rect.y(), rect.width(), rect.height())):
                return QRectF()
            return QRectF(rect)
        except Exception:
            log_override_error(self, "boundingRect")
            return QRectF()

    def _join_pen(self) -> QPen:
        return item_pen(self._color, Qt.PenStyle.DotLine)

    def _apply_pens(self) -> None:
        style = Qt.PenStyle.DashLine if self._dashed else Qt.PenStyle.SolidLine
        self.setPen(item_pen(self._color, style))
        if self._joins is not None:
            self._joins.setPen(self._join_pen())


# =============================================================================================
# items as large as their view box
# =============================================================================================
class _ViewSized(pg.GraphicsObject):
    """A ``GraphicsObject`` whose bounding rect is its view box's visible rect (it draws over
    the whole view): the rect follows every range or size change of the view."""

    def __init__(self, parent: QGraphicsItem | None = None) -> None:
        super().__init__(parent)
        self._bounds: QRectF | None = None

    def _has_content(self) -> bool:
        return True

    def _invalidate_bounds(self) -> None:
        self.prepareGeometryChange()
        self._bounds = None

    def boundingRect(self) -> QRectF:  # noqa: N802
        try:
            if self._bounds is None:
                rect = self.viewRect() if self._has_content() else None
                self._bounds = QRectF() if rect is None else QRectF(rect)
            return QRectF(self._bounds)
        except Exception:
            log_override_error(self, "boundingRect")
            return QRectF()

    @guarded
    def viewTransformChanged(self, *_args: object) -> None:  # noqa: N802
        # a slot of the view box's sigTransformChanged(view box); pyqtgraph's own is a
        # zero-argument Slot, so the argument is dropped here
        self._invalidate_bounds()
        super().viewTransformChanged()


# =============================================================================================
# scatter
# =============================================================================================
@dataclass(slots=True)
class _Series:
    x: FloatArray
    y: FloatArray
    slot: int
    visible: bool = True


class FastScatter(_ViewSized):
    """Every scatter series of one plot (4.4.4, module docstring) [PL21][RV2].

    Additions to the contract: :meth:`apply_theme`, :meth:`release` (drops the cache image and
    returns its bytes: ``reserve(0)``), :meth:`series`, :attr:`cache_image`,
    :attr:`cache_renders` and :attr:`direct_paints` (counters for tests and measurements),
    ``set_cache_reserve(None)``, and the keyword ``symbol_px``."""

    def __init__(
        self,
        theme: PlotTheme,
        *,
        symbol_px: float = SYMBOL_PX,
        parent: QGraphicsItem | None = None,
    ) -> None:
        super().__init__(parent)
        if not (math.isfinite(symbol_px) and symbol_px > 0):
            raise ValueError(f"symbol_px must be positive, not {symbol_px!r}")
        self._symbol_px = float(symbol_px)
        self._colors: tuple[QColor, ...] = tuple(QColor(c) for c in theme.series)
        self._series: dict[int, _Series] = {}
        self._pixmaps: dict[tuple[int, int, float], QPixmap] = {}
        self._frags = pg_internals.PrimitiveArray(QPainter.PixmapFragment, _FRAGMENT_FIELDS)
        self._reserve: Callable[[int], bool] | None = None
        self._vector = False
        self._version = 0
        self._image: QImage | None = None
        self._image_key: tuple[object, ...] | None = None
        self._image_bytes = 0  # bytes the reservation callback granted the current image
        self._refused_bytes = 0  # an image size the callback refused (direct until it changes)
        self._renders = 0
        self._direct = 0

    # -- series --------------------------------------------------------------------------------
    def set_series(self, i: int, x: FloatArray, y: FloatArray, slot: int) -> None:
        """Series ``i``'s points (plot coordinates, float64; non-finite pairs are not drawn)
        in palette ``slot``. The arrays are kept as they are (no copy, no pass over them), so
        this costs microseconds at 200,000 points. The same arrays (the same objects) in the
        same slot again change nothing: the panel pushes every series again on a full sync,
        and a render of 200,000 points took 70-110 ms on CI's Windows runner (P4)."""
        key = operator.index(i)
        if key < 0:
            raise ValueError(f"series {key} is negative")
        xa, ya = _pair(x, y)
        old = self._series.get(key)
        if old is not None and old.x is xa and old.y is ya and old.slot == _slot(slot):
            return
        visible = True if old is None else old.visible
        had = self._has_content()
        self._series[key] = _Series(xa, ya, _slot(slot), visible)
        self._changed(had)

    def remove_series(self, i: int) -> None:
        """Forget series ``i`` (unknown series: nothing happens). With no series left the
        cache image is released."""
        had = self._has_content()
        if self._series.pop(operator.index(i), None) is not None:
            self._changed(had)
        if not self._series:
            self.release()

    def set_visible(self, i: int, on: bool) -> None:
        """Show or hide series ``i`` (unknown series: nothing happens)."""
        series = self._series.get(operator.index(i))
        if series is None or series.visible == bool(on):
            return
        had = self._has_content()
        series.visible = bool(on)
        self._changed(had)

    def series(self, i: int) -> tuple[FloatArray, FloatArray, int, bool] | None:
        """``(x, y, slot, visible)`` of series ``i``, or None."""
        s = self._series.get(operator.index(i))
        return None if s is None else (s.x, s.y, s.slot, s.visible)

    # -- cache and modes -----------------------------------------------------------------------
    def set_cache_reserve(self, reserve: Callable[[int], bool] | None) -> None:
        """``reserve(nbytes)`` is called before the cache image is (re)allocated with its size
        in bytes (4 per device pixel of the view box); False draws the points directly on every
        repaint until the size changes. ``reserve(0)`` is called when the image is released.
        The image held so far is released first (through the previous callback). None: no
        reservation (the image is always allocated)."""
        self.release()
        self._reserve = reserve
        self._refused_bytes = 0

    def set_vector_mode(self, on: bool) -> None:
        """Draw every point as a vector circle (``drawEllipse``) instead of the cached image:
        for SVG export only, where 10,000 circles take 64 ms [PL24]."""
        on = bool(on)
        if on != self._vector:
            self._vector = on
            self.update()

    def release(self) -> None:
        """Drop the cache image (its bytes go back: ``reserve(0)``), the symbol pixmaps and the
        fragment buffer. The next paint renders again."""
        self._image = None
        self._image_key = None
        self._pixmaps.clear()
        # a new buffer: resize(0) would keep its capacity (80 B per point drawn)
        self._frags = pg_internals.PrimitiveArray(QPainter.PixmapFragment, _FRAGMENT_FIELDS)
        held, self._image_bytes = self._image_bytes, 0
        if held and self._reserve is not None:
            self._reserve(0)

    def apply_theme(self, theme: PlotTheme) -> None:
        """Re-apply the palette of ``theme`` (each series keeps its slot, 7 #8)."""
        self._colors = tuple(QColor(c) for c in theme.series)
        self._pixmaps.clear()
        self._changed(self._has_content())

    @property
    def cache_image(self) -> QImage | None:
        """The cached device-pixel image (None before the first render, after a refusal or a
        release)."""
        return self._image

    @property
    def cache_renders(self) -> int:
        """How often the points were drawn into the cache image."""
        return self._renders

    @property
    def direct_paints(self) -> int:
        """How often a paint drew the points directly (reservation refused, or an image too
        large to cache)."""
        return self._direct

    # -- Qt / pyqtgraph overrides ----------------------------------------------------------------
    @guarded
    def paint(self, p: QPainter, *_args: object) -> None:
        if not self._has_content():
            return
        if self._vector:
            self._paint_vector(p)
            return
        vr = self.viewRect()
        if vr is None:
            return
        device = p.deviceTransform()  # item -> device pixels (the real target's scale)
        world = p.transform()  # item -> logical pixels
        logical = math.hypot(world.m11(), world.m12())
        if not device.isInvertible() or not logical > 0:
            return
        scale = math.hypot(device.m11(), device.m12()) / logical  # device px per logical px
        drect = device.mapRect(vr)
        edges = (drect.left(), drect.top(), drect.right(), drect.bottom())
        if not (all(math.isfinite(v) for v in edges) and math.isfinite(scale) and scale > 0):
            return
        # the image reaches a symbol's radius beyond the view rect: the view box clips its
        # children at pixel rows the rect only partly covers, and a symbol straddling the edge
        # must keep its fringe there (the view box clips everything further out)
        pad = math.ceil(self._symbol_px * scale / 2) + 1
        x0, y0 = math.floor(drect.left()) - pad, math.floor(drect.top()) - pad
        w = math.ceil(drect.right()) + pad - x0
        h = math.ceil(drect.bottom()) + pad - y0
        if w <= 0 or h <= 0:
            return
        key = (
            device.m11(),
            device.m12(),
            device.m21(),
            device.m22(),
            device.dx(),
            device.dy(),
            x0,
            y0,
            w,
            h,
            scale,
            self._version,
        )
        if self._image is None or key != self._image_key:
            if not self._allocate(w, h):
                self._paint_direct(p, device, (x0, y0, w, h), scale)
                return
            self._render(device, x0, y0, scale)
            self._image_key = key
        image = self._image
        if image is None:
            return
        p.save()
        try:
            p.resetTransform()
            inverse, ok = p.deviceTransform().inverted()
            if ok:
                p.setWorldTransform(inverse)  # device coordinates: an exact, unscaled blit
                p.drawImage(QPointF(x0, y0), image)
        finally:
            p.restore()

    # -- internals -----------------------------------------------------------------------------
    def _has_content(self) -> bool:
        return any(s.visible and s.x.shape[0] for s in self._series.values())

    def _changed(self, had_content: bool) -> None:
        """Points, visibility, a slot or the theme changed: render again at the next paint."""
        self._version += 1
        if had_content != self._has_content():
            self._invalidate_bounds()
        self.update()

    def _allocate(self, w: int, h: int) -> bool:
        """An image of ``w`` x ``h`` device pixels is ready to render into (the current one
        when its size fits); False when it is too large or its reservation was refused."""
        nbytes = 4 * w * h
        if w > CACHE_SIDE_MAX or h > CACHE_SIDE_MAX:
            self.release()
            return False
        image = self._image
        if image is not None and image.width() == w and image.height() == h:
            return True
        if nbytes != self._image_bytes:
            if nbytes == self._refused_bytes:
                return False
            self._image = None  # never two images at once
            if self._reserve is not None and not self._reserve(nbytes):
                self._refused_bytes = nbytes
                self.release()
                return False
            self._image_bytes = nbytes
            self._refused_bytes = 0
        self._image = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
        return True

    def _render(self, device: QTransform, x0: int, y0: int, scale: float) -> None:
        """Draw the points into the cache image, whose pixel (0, 0) is device pixel
        ``(x0, y0)``."""
        image = self._image
        if image is None:
            return
        image.fill(0)
        q = QPainter(image)
        try:
            clip = (x0, y0, image.width(), image.height())
            self._draw_points(q, device, (float(x0), float(y0)), clip, scale)
        finally:
            q.end()
        self._renders += 1

    def _paint_direct(
        self, p: QPainter, device: QTransform, rect: tuple[int, int, int, int], scale: float
    ) -> None:
        """The points straight onto the painter, in device coordinates."""
        p.save()
        try:
            p.resetTransform()
            inverse, ok = p.deviceTransform().inverted()
            if not ok:
                return
            p.setWorldTransform(inverse)
            self._draw_points(p, device, (0.0, 0.0), rect, scale)
        finally:
            p.restore()
        self._direct += 1

    def _symbol(self, slot: int, scale: float) -> QPixmap:
        """The symbol of ``slot`` at ``scale`` device pixels per logical pixel: an antialiased
        filled circle of :attr:`symbol_px` logical pixels, one pixel of margin around it."""
        diameter = self._symbol_px * scale
        color = self._colors[slot]
        key = (slot, color.rgba(), round(diameter, 6))
        pixmap = self._pixmaps.get(key)
        if pixmap is None:
            side = math.ceil(diameter) + 2
            image = QImage(side, side, QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(0)
            q = QPainter(image)
            try:
                q.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                q.setPen(Qt.PenStyle.NoPen)
                q.setBrush(QBrush(color))
                q.drawEllipse(
                    QRectF((side - diameter) / 2, (side - diameter) / 2, diameter, diameter)
                )
            finally:
                q.end()
            pixmap = QPixmap.fromImage(image)
            self._pixmaps[key] = pixmap
        return pixmap

    def _draw_points(
        self,
        p: QPainter,
        device: QTransform,
        origin: tuple[float, float],
        clip: tuple[int, int, int, int],
        scale: float,
    ) -> None:
        """Every visible series onto ``p``, whose coordinates are device pixels shifted by
        ``origin`` (whole pixels): one ``drawPixmapFragments`` call per series, points outside
        ``clip`` (left, top, width, height in device pixels, plus a symbol's margin) culled.

        Each symbol's top-left corner is put on a whole device pixel (what Qt does with an
        unscaled pixmap anyway) before the shift, so the cached image and a direct paint place
        every symbol on the same pixel: Qt rounds a corner at exactly .5 differently for
        negative coordinates, which a direct paint has at the view's top and left edges."""
        m11, m12, m21, m22 = device.m11(), device.m12(), device.m21(), device.m22()
        dx, dy = device.dx(), device.dy()
        ox, oy = origin
        left, top, width, height = clip
        for index in sorted(self._series):
            s = self._series[index]
            if not (s.visible and s.x.shape[0]):
                continue
            pixmap = self._symbol(s.slot, scale)
            side = float(pixmap.width())
            margin = side / 2
            with np.errstate(over="ignore", invalid="ignore"):
                px = m11 * s.x + m21 * s.y + dx
                py = m12 * s.x + m22 * s.y + dy
                keep = (
                    (px > left - margin)
                    & (px < left + width + margin)
                    & (py > top - margin)
                    & (py < top + height + margin)
                )
            count = int(np.count_nonzero(keep))
            if not count:
                continue
            self._frags.resize(count)
            frags = self._frags.ndarray()
            frags[:, 0] = np.floor(px[keep] - (margin - 0.5)) + (margin - ox)
            frags[:, 1] = np.floor(py[keep] - (margin - 0.5)) + (margin - oy)
            frags[:, 2:6] = (0.0, 0.0, side, side)
            frags[:, 6:10] = (1.0, 1.0, 0.0, 1.0)
            # PySide6 >= 6.4.3: (pointer to the first fragment, count) [PL21]
            first, length = self._frags.drawargs()
            p.drawPixmapFragments(first, length, pixmap)

    def _paint_vector(self, p: QPainter) -> None:
        """Vector circles (SVG export): logical coordinates, one ``drawEllipse`` per point."""
        transform = p.transform()
        vr = self.viewRect()
        if vr is None:
            return
        lrect = transform.mapRect(vr)
        r = self._symbol_px / 2
        m11, m12, m21, m22 = (
            transform.m11(),
            transform.m12(),
            transform.m21(),
            transform.m22(),
        )
        dx, dy = transform.dx(), transform.dy()
        p.save()
        try:
            p.resetTransform()
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setPen(Qt.PenStyle.NoPen)
            for index in sorted(self._series):
                s = self._series[index]
                if not (s.visible and s.x.shape[0]):
                    continue
                with np.errstate(over="ignore", invalid="ignore"):
                    lx = m11 * s.x + m21 * s.y + dx
                    ly = m12 * s.x + m22 * s.y + dy
                    keep = (
                        (lx > lrect.left() - r)
                        & (lx < lrect.right() + r)
                        & (ly > lrect.top() - r)
                        & (ly < lrect.bottom() + r)
                    )
                p.setBrush(QBrush(self._colors[s.slot]))
                for x, y in zip(lx[keep].tolist(), ly[keep].tolist(), strict=True):
                    p.drawEllipse(QPointF(x, y), r, r)
        finally:
            p.restore()


# =============================================================================================
# density
# =============================================================================================
def density_colormap(theme: PlotTheme) -> Any:
    """viridis sliced to ``theme.density_range`` (lowest count first) as a ``pg.ColorMap`` of
    :data:`DENSITY_LUT_POINTS` stops: both ends keep 3:1 against the theme's plot background
    [CS5] (7 #14)."""
    lo, hi = theme.density_range
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError(f"density range {theme.density_range!r} is not inside [0, 1]")
    colors = _VIRIDIS.map(np.linspace(lo, hi, DENSITY_LUT_POINTS), mode=pg.ColorMap.BYTE)
    return pg.ColorMap(
        np.linspace(0.0, 1.0, DENSITY_LUT_POINTS),
        np.asarray(colors, dtype=np.uint8),
        name=f"{DENSITY_COLORMAP}[{lo:.2f}-{hi:.2f}]",
    )


def _count_text(count: int) -> str:
    return f"{count:,}"


class DensityImage:
    """A density grid and its colour bar in a ``PlotItem`` (4.4.4) [PL22]: an ``ImageItem``
    (row-major, so ``counts[iy, ix]`` is the bin at x index ``ix`` and y index ``iy``) placed
    on the snapshot's ranges, and a non-interactive ``ColorBarItem`` without its colour-map
    menu, titled :data:`DENSITY_TITLE`, whose ticks name counts (1, 10, 100, …) at their
    log10 positions (product decision).

    Additions to the contract: :meth:`remove`, :meth:`set_visible`, :meth:`levels`,
    :meth:`color_map`, :attr:`image` and :attr:`color_bar`."""

    def __init__(self, plot_item: Any, theme: PlotTheme) -> None:
        self._plot_item = weakref.ref(plot_item)
        self._levels = (0.0, 1.0)
        self._cmap = density_colormap(theme)
        self._image = pg.ImageItem(axisOrder="row-major")
        self._image.setZValue(DENSITY_Z)
        self._bar = pg.ColorBarItem(
            values=self._levels,
            colorMap=self._cmap,
            label=DENSITY_TITLE,
            interactive=False,
            colorMapMenu=False,
        )
        plot_item.addItem(self._image)
        self._bar.setImageItem(self._image, insert_in=plot_item)
        self._image.hide()
        self._set_bar_ticks()
        self.apply_theme(theme)

    @property
    def image(self) -> Any:
        """The ``pg.ImageItem``."""
        return self._image

    @property
    def color_bar(self) -> Any:
        """The ``pg.ColorBarItem``."""
        return self._bar

    def levels(self) -> tuple[float, float]:
        """The log10 count range the colours span: ``(0, log10(max count))``."""
        return self._levels

    def color_map(self) -> Any:
        """The sliced colour map in use (:func:`density_colormap`)."""
        return self._cmap

    def set_counts(self, snap: DensitySnapshot) -> None:
        """Show ``snap``: ``log10`` of the counts in float32, empty bins NaN (transparent),
        levels from 0 (a bin of one row, the colour map's bottom) to ``log10`` of the largest
        count, the image placed on ``x_range`` x ``y_range`` (plot coordinates: log10 units on
        a log axis). An empty grid, or ranges that are not finite and wide, hide the image."""
        counts = np.asarray(snap.counts)
        if counts.ndim != 2:
            raise ValueError(f"density counts must be 2-D, not of shape {counts.shape}")
        rect = _finite_rect(snap.x_range[0], snap.y_range[0], snap.x_range[1], snap.y_range[1])
        top = int(counts.max()) if counts.size else 0
        if rect is None or top <= 0:
            self._image.hide()
            return
        logs = np.full(counts.shape, np.nan, dtype=np.float32)
        np.log10(counts, out=logs, where=counts > 0)
        high = math.log10(top) if top > 1 else 1.0
        self._levels = (0.0, high)
        self._image.setImage(logs, autoLevels=False, levels=self._levels)
        self._image.setRect(rect)
        self._bar.setLevels(self._levels)
        self._set_bar_ticks()
        self._image.show()

    def set_visible(self, on: bool) -> None:
        """Show or hide the image and its colour bar."""
        self._image.setVisible(bool(on) and self._image.image is not None)
        self._bar.setVisible(bool(on))

    def apply_theme(self, theme: PlotTheme) -> None:
        """The theme's colour-map slice (the image and the bar), axis and text colours."""
        self._cmap = density_colormap(theme)
        self._bar.setColorMap(self._cmap)
        axis_pen = pg.mkPen(QColor(theme.axis), width=PEN_WIDTH_PX)
        text_pen = pg.mkPen(QColor(theme.tick_text), width=PEN_WIDTH_PX)
        for side in ("left", "right", "top", "bottom"):
            axis = self._bar.getAxis(side)
            axis.setPen(axis_pen)
            axis.setTextPen(text_pen)
        self._bar.getAxis("left").setLabel(DENSITY_TITLE, color=QColor(theme.label_text).name())

    def remove(self) -> None:
        """Take the image and the colour bar out of the plot (the view drops this object
        afterwards; nothing is left to the cyclic garbage collector [CR7]). Idempotent; a plot
        item already deleted is skipped."""
        plot_item = self._plot_item()
        if plot_item is None or not shiboken6.isValid(plot_item):
            return
        if shiboken6.isValid(self._image) and self._image.scene() is not None:
            plot_item.removeItem(self._image)
        if shiboken6.isValid(self._bar) and self._bar.scene() is not None:
            plot_item.layout.removeItem(self._bar)
            scene = self._bar.scene()
            if scene is not None:
                scene.removeItem(self._bar)

    def _set_bar_ticks(self) -> None:
        """Colour-bar ticks at the counts 1, 10, 100, … (log10 positions 0, 1, 2, …); with
        less than a decade, at 1, 2 and 5 too."""
        high = self._levels[1]
        majors = [(float(k), _count_text(10**k)) for k in range(math.floor(high) + 1)]
        minors: list[tuple[float, str]] = []
        if len(majors) < 2:
            minors = [(math.log10(c), _count_text(c)) for c in (2, 5) if math.log10(c) <= high]
        self._bar.axis.setTicks([majors, minors])


# =============================================================================================
# histogram
# =============================================================================================
class HistogramBars(pg.BarGraphItem):
    """The bars of one series' histogram (4.4.4) [PL23], filled in its slot's colour without
    outline. Additions to the contract: the constructor ``(slot, theme)``, :meth:`set_slot`,
    :meth:`apply_theme`, :attr:`slot` and :meth:`bars` (the drawn ``x0, x1, y0, y1``)."""

    def __init__(self, slot: int, theme: PlotTheme) -> None:
        empty = np.empty(0, dtype=np.float64)
        palette_slot = _slot(slot)
        super().__init__(
            x0=empty,
            x1=empty,
            y0=empty,
            y1=empty,
            pen=pg.mkPen(None),
            brush=QBrush(theme.series_color(palette_slot)),
        )
        self._slot = palette_slot
        self._drawn: tuple[FloatArray, FloatArray, FloatArray, FloatArray] = (
            empty,
            empty,
            empty,
            empty,
        )

    @property
    def slot(self) -> int:
        """The palette slot (0-7)."""
        return self._slot

    def bars(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """The drawn bars: ``(x0, x1, y0, y1)`` (empty bins left out)."""
        return self._drawn

    def set_bins(self, edges: FloatArray, counts: NDArray[np.int64], *, log_y: bool) -> None:
        """Bars for ``counts`` between ``edges`` (``len(edges) == len(counts) + 1``, plot
        coordinates). Linear Y: from 0 to the count. Log Y (the count axis, ``hist_log_y``):
        from :data:`LOG_FLOOR` to ``log10(count)``. Empty bins draw nothing [PL17]."""
        e = _float_array(edges, "edges")
        c = np.asarray(counts)
        if c.ndim != 1 or c.dtype.kind not in "iu":
            raise ValueError("counts must be a 1-D integer array")
        if e.shape[0] != c.shape[0] + 1:
            raise ValueError(f"{e.shape[0]:,} edges do not bound {c.shape[0]:,} bins")
        keep = c > 0
        x0 = np.ascontiguousarray(e[:-1][keep])
        x1 = np.ascontiguousarray(e[1:][keep])
        heights = c[keep].astype(np.float64)
        if log_y:
            y1 = np.log10(heights)
            y0 = np.full(y1.shape, LOG_FLOOR, dtype=np.float64)
        else:
            y1 = heights
            y0 = np.zeros(y1.shape, dtype=np.float64)
        self._drawn = (x0, x1, y0, y1)
        with np.errstate(over="ignore", invalid="ignore"):
            self.setOpts(x0=x0, x1=x1, y0=y0, y1=y1, x=None, y=None, width=None, height=None)

    def set_slot(self, slot: int, theme: PlotTheme) -> None:
        """Fill the bars with palette ``slot`` of ``theme``."""
        self._slot = _slot(slot)
        self.setOpts(brush=QBrush(theme.series_color(self._slot)))

    def apply_theme(self, theme: PlotTheme) -> None:
        """Re-apply the slot's colour from ``theme``."""
        self.set_slot(self._slot, theme)

    def boundingRect(self) -> QRectF:  # noqa: N802
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                return QRectF(super().boundingRect())
        except Exception:
            log_override_error(self, "boundingRect")
            return QRectF()


# =============================================================================================
# grid lines
# =============================================================================================
_SPANS: Final[dict[str, tuple[str, str, tuple[float, float], tuple[float, float]]]] = {
    # orientation: the two corners of the axis rect and their offsets (AxisItem's own span)
    "left": ("topRight", "bottomRight", (-1.0, -1.0), (-1.0, 1.0)),
    "right": ("topLeft", "bottomLeft", (1.0, -1.0), (1.0, 1.0)),
    "top": ("bottomLeft", "bottomRight", (-1.0, -1.0), (1.0, -1.0)),
    "bottom": ("topLeft", "topRight", (-1.0, 1.0), (1.0, 1.0)),
}


def axis_length_px(axis: Any) -> float:
    """The length in pixels pyqtgraph's ``AxisItem`` passes to its own ``tickValues``
    (``AxisItem.generateDrawSpecs``): its rect's edge next to the plot, one pixel longer at
    each end, mapped to the view; 0 when the axis is not shown."""
    corners = _SPANS.get(str(axis.orientation))
    if corners is None:
        return 0.0
    bounds = axis.mapRectFromParent(axis.geometry())
    a_name, b_name, a_off, b_off = corners
    a = getattr(bounds, a_name)() + QPointF(*a_off)
    b = getattr(bounds, b_name)() + QPointF(*b_off)
    pa, pb = axis.mapToDevice(a), axis.mapToDevice(b)
    if pa is None or pb is None:
        return 0.0
    return math.hypot(pb.x() - pa.x(), pb.y() - pa.y())


def major_ticks(axis: Any) -> list[float]:
    """The major tick values ``axis`` draws now: its ``tickValues`` with the range and length
    it uses itself (a ``PlotAxis`` answers from its cache)."""
    size = axis_length_px(axis)
    lo, hi = float(axis.range[0]), float(axis.range[1])
    if not (size > 0 and math.isfinite(lo) and math.isfinite(hi)):
        return []
    levels = axis.tickValues(lo, hi, size)
    if not levels:
        return []
    return [float(v) for v in levels[0][1]]


class GridLines(_ViewSized):
    """Lines at the major ticks of the bottom (vertical lines) and left (horizontal lines)
    axes, under the data, in one ``drawLines`` call with a cosmetic 1 px pen of the theme's
    grid colour [PL12]. The constructor takes the theme and, optionally, the axes; additions to
    the contract: :meth:`set_axes`, :meth:`apply_theme`, :meth:`lines`.

    The lines repaint with the view (every range or size change). An axis' spec or log mode
    changed on its own does not notify the item: call ``update()`` (or :meth:`set_axes`)
    after ``PlotAxis.set_spec`` / ``set_log`` when the ranges stay the same."""

    def __init__(
        self,
        theme: PlotTheme,
        *,
        x_axis: Any = None,
        y_axis: Any = None,
        parent: QGraphicsItem | None = None,
    ) -> None:
        super().__init__(parent)
        self._x_axis: weakref.ref[Any] | None = None
        self._y_axis: weakref.ref[Any] | None = None
        self._pen = item_pen(theme.grid)
        self.setZValue(GRID_Z)
        self.set_axes(x_axis, y_axis)

    def set_axes(self, x_axis: Any, y_axis: Any) -> None:
        """The axes whose major ticks give the lines (None: no lines in that direction). They
        are held by weak reference: an axis the view replaced or deleted draws no lines."""
        self._x_axis = None if x_axis is None else weakref.ref(x_axis)
        self._y_axis = None if y_axis is None else weakref.ref(y_axis)
        self.update()

    def apply_theme(self, theme: PlotTheme) -> None:
        """The theme's grid colour."""
        self._pen = item_pen(theme.grid)
        self.update()

    def lines(self) -> tuple[list[float], list[float]]:
        """The x values of the vertical lines and the y values of the horizontal ones."""
        return self._ticks(self._x_axis), self._ticks(self._y_axis)

    @staticmethod
    def _ticks(ref: weakref.ref[Any] | None) -> list[float]:
        axis = None if ref is None else ref()
        if axis is None or not shiboken6.isValid(axis):
            return []
        return major_ticks(axis)

    @guarded
    def paint(self, p: QPainter, *_args: object) -> None:
        vr = self.viewRect()
        if vr is None:
            return
        transform = p.transform()
        rect = transform.mapRect(vr)
        xs, ys = self.lines()
        segments: list[QLineF] = []
        sx, sy = transform.m11(), transform.m22()
        tx, ty = transform.dx(), transform.dy()
        for v in xs:
            x = sx * v + tx
            if rect.left() <= x <= rect.right():
                segments.append(QLineF(x, rect.top(), x, rect.bottom()))
        for v in ys:
            y = sy * v + ty
            if rect.top() <= y <= rect.bottom():
                segments.append(QLineF(rect.left(), y, rect.right(), y))
        if not segments:
            return
        p.save()
        try:
            p.resetTransform()
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            p.setPen(self._pen)
            p.drawLines(segments)
        finally:
            p.restore()


# =============================================================================================
# crosshair and row marker
# =============================================================================================
def _line(angle: Literal[0, 90], pen: QPen, z: float) -> Any:
    line = pg.InfiniteLine(angle=angle, movable=False, pen=pen)
    line.setZValue(z)
    line.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
    line.setAcceptHoverEvents(False)
    line.hide()
    return line


class Crosshair:
    """A vertical and a horizontal ``InfiniteLine`` in the theme's crosshair colour that follow
    the pointer [PL20][UX11]. A move to the position the lines already show changes nothing;
    the view moves it from pyqtgraph's mouse-move signal, which ``mouseRateLimit=60`` keeps to
    one per frame, and Qt coalesces the repaints. The lines never take a click or a hover.

    The constructor takes the view box the lines live in and the theme; additions to the
    contract: :meth:`apply_theme`, :meth:`remove`, :attr:`position`, :attr:`visible` and
    :meth:`lines`."""

    def __init__(self, view_box: Any, theme: PlotTheme) -> None:
        pen = item_pen(theme.crosshair)
        self._v = _line(90, pen, CROSSHAIR_Z)
        self._h = _line(0, pen, CROSSHAIR_Z)
        self._view_box = weakref.ref(view_box)
        view_box.addItem(self._v, ignoreBounds=True)
        view_box.addItem(self._h, ignoreBounds=True)
        self._pos: tuple[float, float] | None = None

    def lines(self) -> tuple[Any, Any]:
        """The vertical and the horizontal ``InfiniteLine``."""
        return self._v, self._h

    @property
    def position(self) -> tuple[float, float] | None:
        """Where the lines cross (None while hidden)."""
        return self._pos

    @property
    def visible(self) -> bool:
        return self._v.isVisible() or self._h.isVisible()

    def move(self, x: float, y: float) -> None:
        """Cross at ``(x, y)`` (plot coordinates). A non-finite coordinate hides its line
        (a histogram bar has an x but no point's y)."""
        x, y = float(x), float(y)
        if self._pos == (x, y) and self.visible:
            return
        self._pos = (x, y)
        for line, value in ((self._v, x), (self._h, y)):
            if math.isfinite(value):
                line.setPos(value)
                line.show()
            else:
                line.hide()

    def hide(self) -> None:
        """Hide both lines (the pointer left the plot)."""
        self._pos = None
        self._v.hide()
        self._h.hide()

    def apply_theme(self, theme: PlotTheme) -> None:
        pen = item_pen(theme.crosshair)
        self._v.setPen(pen)
        self._h.setPen(pen)

    def remove(self) -> None:
        """Take both lines out of the view box (nothing left to the cyclic garbage collector
        [CR7]). Idempotent; a view box already deleted is skipped."""
        view_box = self._view_box()
        if view_box is None or not shiboken6.isValid(view_box):
            return
        for line in (self._v, self._h):
            if shiboken6.isValid(line) and line.scene() is not None:
                view_box.removeItem(line)


class RowMarker(pg.InfiniteLine):
    """A vertical line at the data grid's current row when X is the row index (7 #5), in the
    theme's focus-ring (accent) colour so it is not taken for the crosshair (product decision).
    It never takes a click or a hover. The constructor takes the theme; additions to the
    contract: :meth:`set_row` and :meth:`apply_theme`."""

    def __init__(self, theme: PlotTheme) -> None:
        super().__init__(angle=90, movable=False, pen=item_pen(theme.focus_ring))
        self.setZValue(MARKER_Z)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setAcceptHoverEvents(False)
        self.hide()

    def set_row(self, x: float | None) -> None:
        """Mark plot x ``x`` (the row, or its log10 under Log X); None or a non-finite value
        hides the marker."""
        if x is None or not math.isfinite(float(x)):
            self.hide()
            return
        self.setPos(float(x))
        self.show()

    def apply_theme(self, theme: PlotTheme) -> None:
        self.setPen(item_pen(theme.focus_ring))

"""Helpers that drive and inspect the Image tab's canvas in tests (Milestone 5a contract 8.2,
M4 rule 34).

Input goes in as explicit events (``QApplication.sendEvent``), never ``QTest.mouse*`` on the
canvas' viewport [TS10]. Send mouse events inside :func:`plot_events` (pyqtgraph's
``mouseRateLimit`` 0 for the block), entered after the ``PlotRuntime`` is ready.

* Positions: :func:`pixel_pos` is the viewport position of the centre of data pixel
  ``(row, col)`` (computed from the view range, exact for rows near 10**10);
  :func:`device_pixel` the device pixel of ``canvas.grab()`` there.
* Input: :func:`send_wheel`, :func:`send_drag`, :func:`send_click`, :func:`send_double_click`,
  :func:`send_hover` (M4's ``plotdriver`` events on the canvas' viewport) and :func:`send_key`
  (a ``ShortcutOverride``, then the key press and release, all as explicit events);
  :func:`override_taken` sends only the ``ShortcutOverride`` of a key sequence.
* What is drawn: :func:`drawn_index` (the uint8 array the canvas' items draw for a layer,
  stitched from its pieces), :func:`drawn_items`, :func:`lit_color` (the colour of data pixel
  ``(row, col)`` in a grab), :func:`wait_layers`.

pyqtgraph is imported inside the helpers (through ``plotdriver``), so importing this module
costs nothing.

Thread: UI.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QKeyEvent, QKeySequence
from PySide6.QtWidgets import QApplication, QWidget

from tests.ui import plotdriver
from tests.ui.plotdriver import ensure_ready, offscreen_env, plot_events

__all__ = [
    "LAYER_WAIT_MS",
    "box_rect",
    "device_pixel",
    "drawn_index",
    "drawn_items",
    "ensure_ready",
    "grab_rgb",
    "lit_color",
    "lit_rgb",
    "offscreen_env",
    "override_taken",
    "pixel_pos",
    "plot_events",
    "send_click",
    "send_double_click",
    "send_drag",
    "send_hover",
    "send_key",
    "send_wheel",
    "wait_layers",
]

#: How long :func:`wait_layers` waits (an overview build or a worker region: 8: 10-30 s).
LAYER_WAIT_MS: Final = 30_000

type Which = Literal["overview", "detail"]
_NONE: Final = Qt.KeyboardModifier.NoModifier


# ---------------------------------------------------------------------------------------------
# positions
# ---------------------------------------------------------------------------------------------
def _view_box(canvas: Any) -> Any:
    return canvas.getPlotItem().getViewBox()


def box_rect(canvas: Any) -> QRectF:
    """The view box's area in scene coordinates: what its view range is mapped onto
    (``sceneBoundingRect()`` is half a pixel larger)."""
    vb = _view_box(canvas)
    return QRectF(vb.mapRectToScene(vb.rect()))


def pixel_pos(canvas: Any, row: float, col: float, *, centre: bool = True) -> QPointF:
    """The viewport position (logical) of data point ``(row, col)``: the centre of that data
    pixel by default. Computed from the view range and the view box's rectangle (row 0 at the
    top), so rows near 10**10 map exactly (no matrix inversion)."""
    vb = _view_box(canvas)
    (x0, x1), (y0, y1) = vb.viewRange()
    rect = vb.mapRectToScene(vb.rect())
    shift = 0.5 if centre else 0.0
    fx = (col + shift - float(x0)) / (float(x1) - float(x0))
    fy = (row + shift - float(y0)) / (float(y1) - float(y0))
    if not vb.state["yInverted"]:
        fy = 1.0 - fy
    scene = QPointF(rect.left() + rect.width() * fx, rect.top() + rect.height() * fy)
    return QPointF(canvas.viewportTransform().map(scene))


def device_pixel(canvas: Any, row: int, col: int) -> tuple[int, int]:
    """``(x, y)`` of the device pixel of ``canvas.grab()`` holding the centre of data pixel
    ``(row, col)``."""
    pos = pixel_pos(canvas, row, col)
    offset = canvas.viewport().pos()
    dpr = float(canvas.devicePixelRatioF())
    return math.floor((pos.x() + offset.x()) * dpr), math.floor((pos.y() + offset.y()) * dpr)


# ---------------------------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------------------------
def send_wheel(canvas: Any, pos: QPointF, delta: int = 120, **kwargs: Any) -> bool:
    """One wheel event at viewport position ``pos`` (120: one notch, zooming in)."""
    return plotdriver.send_wheel(canvas, pos, delta, **kwargs)


def send_drag(canvas: Any, start: QPointF, end: QPointF, **kwargs: Any) -> None:
    """Press at ``start``, moves to ``end``, release (``plotdriver.send_drag``)."""
    plotdriver.send_drag(canvas, start, end, **kwargs)


def send_click(canvas: Any, pos: QPointF, **kwargs: Any) -> None:
    """Press and release at ``pos``."""
    plotdriver.send_click(canvas, pos, **kwargs)


def send_double_click(canvas: Any, pos: QPointF, **kwargs: Any) -> None:
    """Press, release, double-click, release at ``pos`` [PL19]."""
    plotdriver.send_double_click(canvas, pos, **kwargs)


def send_hover(canvas: Any, points: Sequence[QPointF], **kwargs: Any) -> None:
    """Mouse moves without a button through ``points``."""
    plotdriver.send_hover(canvas, points, **kwargs)


def send_key(
    widget: QWidget,
    key: Qt.Key,
    modifiers: Qt.KeyboardModifier = _NONE,
    text: str = "",
) -> bool:
    """A key as Qt delivers one to the focus widget: its ``ShortcutOverride``, then the press
    and the release, as explicit events. Returns whether the widget took the override (window
    shortcuts with that sequence then stay quiet)."""
    override = QKeyEvent(QEvent.Type.ShortcutOverride, key, modifiers, text)
    override.ignore()
    QApplication.sendEvent(widget, override)
    QApplication.sendEvent(widget, QKeyEvent(QEvent.Type.KeyPress, key, modifiers, text))
    QApplication.sendEvent(widget, QKeyEvent(QEvent.Type.KeyRelease, key, modifiers, text))
    return override.isAccepted()


def override_taken(widget: QWidget, seq: str) -> bool:
    """Whether ``widget`` accepts the ``ShortcutOverride`` of key sequence ``seq``."""
    combo = cast(Any, QKeySequence(seq))[0]
    event = QKeyEvent(QEvent.Type.ShortcutOverride, combo.key(), combo.keyboardModifiers())
    event.ignore()
    QApplication.sendEvent(widget, event)
    return event.isAccepted()


# ---------------------------------------------------------------------------------------------
# what is drawn
# ---------------------------------------------------------------------------------------------
def drawn_items(canvas: Any, which: Which) -> list[tuple[Any, Any]]:
    """``(pg.ImageItem, data QRectF)`` of every piece drawing the overview or the detail."""
    return [(p.item, p.rect) for p in canvas.drawn_pieces(which)]


def drawn_index(canvas: Any, which: Which) -> NDArray[np.uint8] | None:
    """The uint8 array the canvas' items draw for the overview or the detail, stitched from its
    pieces into the layer's shape (texels no piece draws are 0, the transparent NaN slot), or
    None when nothing is drawn. RGB layers give their ``(rows, cols, channels)`` values."""
    pieces = canvas.drawn_pieces(which)
    layer = canvas.overview_layer() if which == "overview" else canvas.detail_layer()
    if not pieces or layer is None:
        return None
    shape = tuple(layer.values.shape) if layer.rgb else layer.shape
    out = np.zeros(shape, dtype=np.uint8)
    for p in pieces:
        out[p.i0 : p.i1, p.j0 : p.j1] = np.asarray(p.item.image)
    return out


def grab_rgb(canvas: Any) -> NDArray[np.int16]:
    """``canvas.grab()`` as an ``(height, width, 3)`` RGB array of device pixels."""
    img = canvas.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    w, h = img.width(), img.height()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8, count=img.bytesPerLine() * h)
    bgra = raw.reshape(h, img.bytesPerLine())[:, : w * 4].reshape(h, w, 4)
    return bgra[:, :, 2::-1].astype(np.int16)


def lit_color(canvas: Any, row: int, col: int, *, rgb: NDArray[np.int16] | None = None) -> QColor:
    """The colour drawn at the centre of data pixel ``(row, col)`` (a fresh grab, or ``rgb``
    of :func:`grab_rgb`)."""
    image = grab_rgb(canvas) if rgb is None else rgb
    x, y = device_pixel(canvas, row, col)
    r, g, b = (int(v) for v in image[y, x])
    return QColor(r, g, b)


def lit_rgb(
    canvas: Any, row: int, col: int, *, rgb: NDArray[np.int16] | None = None
) -> tuple[int, int, int]:
    """:func:`lit_color` as ``(red, green, blue)``."""
    color = lit_color(canvas, row, col, rgb=rgb)
    return color.red(), color.green(), color.blue()


def wait_layers(
    qtbot: Any,
    canvas: Any,
    *,
    overview: bool = True,
    detail: bool = False,
    timeout_ms: int = LAYER_WAIT_MS,
) -> None:
    """Wait until the canvas draws an overview (and a detail when ``detail``)."""

    def ready() -> bool:
        has_overview = bool(canvas.drawn_pieces("overview"))
        has_detail = bool(canvas.drawn_pieces("detail"))
        return (has_overview or not overview) and (has_detail or not detail)

    qtbot.waitUntil(ready, timeout=timeout_ms)

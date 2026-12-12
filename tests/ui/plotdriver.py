"""Helpers that drive and inspect pyqtgraph plots in tests (contract 8.2, rule 34).

Input goes in as explicit events, never ``QTest.mouse*`` on the plot's viewport: those log
"Mouse event ... not accepted", which fails a test under ``qt_log_level_fail`` [TS10].

* :func:`plot_events`: a context manager (not a fixture: a fixture would have to live in a
  conftest) that sets pyqtgraph's ``mouseRateLimit`` to 0 for its block and restores the value
  after. Outside it pyqtgraph drops mouse moves that come closer together than
  ``1000 / mouseRateLimit`` ms [TS10], so :func:`send_drag` and :func:`send_hover` then wait
  :func:`move_interval_ms` between moves (with ``qtbot``; never a sleep).
* :func:`ensure_ready`: a ``PlotRuntime`` made ready synchronously (pyqtgraph imported and
  configured with ``PG_CONFIG``). It sets ``mouseRateLimit`` back to 60, so enter
  :func:`plot_events` after it.
* :func:`send_wheel`, :func:`send_drag`, :func:`send_click`, :func:`send_double_click` (press,
  release, double-click, release, as Qt delivers a double-click [PL19]), :func:`send_hover`.
  Positions are viewport coordinates of the plot widget (``QPointF``); :func:`viewport_pos`
  maps a data point of the main view box there and :func:`axis_pos` gives an axis' centre.
* :func:`plot_curves`, :func:`curve_data` (``getData()``: what the curve draws [TS9]),
  :func:`view_range`, :func:`wait_refined`.
* :func:`lit_pixels` and :func:`render_full` for the rendered M4 check: the device pixels of
  the main view box that differ from the background, for what the view draws and for every
  point of the data drawn in its place [CS1]; :func:`differing_share` compares them.
* :func:`offscreen_env`: the environment of a child process at ``QT_SCALE_FACTOR`` 2 (DPR-2
  checks run in a subprocess, rule 18: the factor is read when the ``QApplication`` starts).

A "view" is a ``pg.PlotWidget`` (``PlotView`` is one) or anything with ``getPlotItem()``,
``viewport()``, ``grab()`` and ``devicePixelRatioF()``. pyqtgraph is imported inside the helpers,
so importing this module costs nothing.

Thread: UI.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

__all__ = [
    "DRAG_STEPS",
    "LIT_TOLERANCE",
    "MIN_MOVE_INTERVAL_MS",
    "REFINE_WAIT_MS",
    "REPO",
    "axis_pos",
    "curve_data",
    "device_rect",
    "differing_share",
    "ensure_ready",
    "lit_pixels",
    "main_view_box",
    "move_interval_ms",
    "offscreen_env",
    "plot_curves",
    "plot_events",
    "render_full",
    "send_click",
    "send_double_click",
    "send_drag",
    "send_hover",
    "send_wheel",
    "view_range",
    "viewport_pos",
    "wait_refined",
]

#: Mouse moves per drag in :func:`send_drag`.
DRAG_STEPS: Final = 10
#: Moves are at least this far apart while pyqtgraph's rate limit is on (contract 8.2).
MIN_MOVE_INTERVAL_MS: Final = 11
#: How long :func:`wait_refined` waits behind the I/O thread or the worker (8: 10-30 s).
REFINE_WAIT_MS: Final = 30_000
#: A pixel is lit when its R+G+B differ from the background's by more than this.
LIT_TOLERANCE: Final = 48
#: The repository root (child processes run there, :func:`offscreen_env`).
REPO: Final = Path(__file__).resolve().parents[2]

type Range = tuple[tuple[float, float], tuple[float, float]]


# ---------------------------------------------------------------------------------------------
# pyqtgraph's configuration and the runtime
# ---------------------------------------------------------------------------------------------
@contextlib.contextmanager
def plot_events() -> Iterator[None]:
    """pyqtgraph's ``mouseRateLimit`` is 0 inside the block (every synthetic move is
    delivered at once [TS10]); the previous value is restored after."""
    import pyqtgraph as pg

    previous = pg.getConfigOption("mouseRateLimit")
    pg.setConfigOptions(mouseRateLimit=0)
    try:
        yield
    finally:
        pg.setConfigOptions(mouseRateLimit=previous)


def ensure_ready(parent: QObject) -> Any:
    """A ``PlotRuntime`` parented to ``parent`` and made ready on this thread (pyqtgraph
    imported, ``PG_CONFIG`` applied, ``ready`` emitted)."""
    from tinyh5.ui.plot.runtime import PlotRuntime

    runtime = PlotRuntime(parent)
    runtime.ensure_ready()
    return runtime


def move_interval_ms() -> int:
    """How far apart synthetic mouse moves must be under pyqtgraph's current rate limit: 0
    when it is off, else ``ceil(1000 / limit) + 1`` and at least :data:`MIN_MOVE_INTERVAL_MS`."""
    import pyqtgraph as pg

    rate = float(pg.getConfigOption("mouseRateLimit"))
    if rate <= 0:
        return 0
    return max(MIN_MOVE_INTERVAL_MS, math.ceil(1000.0 / rate) + 1)


# ---------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------
def main_view_box(view: Any) -> Any:
    """The plot's main view box (``getPlotItem().getViewBox()``), or ``view`` itself when it
    is a view box."""
    plot_item = getattr(view, "getPlotItem", None)
    return plot_item().getViewBox() if plot_item is not None else view


def _scene_to_viewport(view: Any, scene: QPointF) -> QPointF:
    return QPointF(view.viewportTransform().map(QPointF(scene)))


def viewport_pos(view: Any, x: float, y: float) -> QPointF:
    """The viewport position of data point ``(x, y)`` of the main view box."""
    vb = main_view_box(view)
    return _scene_to_viewport(view, vb.mapViewToScene(QPointF(x, y)))


def axis_pos(view: Any, name: str) -> QPointF:
    """The viewport position of the centre of axis ``name`` ("left", "bottom", "right")."""
    axis = view.getPlotItem().getAxis(name)
    return _scene_to_viewport(view, axis.sceneBoundingRect().center())


def _global(view: Any, pos: QPointF) -> QPointF:
    return QPointF(view.viewport().mapToGlobal(pos.toPoint()))


# ---------------------------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------------------------
def send_wheel(
    view: Any,
    pos: QPointF,
    delta: int = 120,
    *,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> bool:
    """One wheel event of ``delta`` eighths of a degree (120: one notch away from the user,
    which zooms in) at viewport position ``pos``; True when someone accepted it."""
    vp = view.viewport()
    ev = QWheelEvent(
        QPointF(pos),
        _global(view, pos),
        QPoint(0, 0),
        QPoint(0, delta),
        Qt.MouseButton.NoButton,
        modifiers,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(vp, ev)
    return ev.isAccepted()


def _mouse(
    view: Any,
    kind: QEvent.Type,
    pos: QPointF,
    button: Qt.MouseButton,
    buttons: Qt.MouseButton,
    *,
    modifiers: Qt.KeyboardModifier,
) -> None:
    ev = QMouseEvent(kind, QPointF(pos), _global(view, pos), button, buttons, modifiers)
    QApplication.sendEvent(view.viewport(), ev)


def _pause(qtbot: Any) -> None:
    interval = move_interval_ms()
    if interval <= 0:
        return
    if qtbot is None:
        raise ValueError(
            "pyqtgraph drops mouse moves closer than its rate limit: pass qtbot (the helper "
            "then waits between moves) or send the events inside plot_events()"
        )
    qtbot.wait(interval)


def send_drag(
    view: Any,
    start: QPointF,
    end: QPointF,
    *,
    qtbot: Any = None,
    steps: int = DRAG_STEPS,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    before_release: Callable[[], object] | None = None,
) -> None:
    """Press at ``start``, ``steps`` moves along the line to ``end``, release at ``end``.

    Outside :func:`plot_events` the moves are :func:`move_interval_ms` apart (``qtbot``
    waits). ``before_release`` runs after the last move (e.g. to cancel a box drag)."""
    if steps < 1:
        raise ValueError("a drag needs at least one move")
    _mouse(view, QEvent.Type.MouseButtonPress, start, button, button, modifiers=modifiers)
    for k in range(1, steps + 1):
        _pause(qtbot)
        t = k / steps
        pos = QPointF(start.x() + (end.x() - start.x()) * t, start.y() + (end.y() - start.y()) * t)
        _mouse(
            view, QEvent.Type.MouseMove, pos, Qt.MouseButton.NoButton, button, modifiers=modifiers
        )
    if before_release is not None:
        before_release()
    _mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        end,
        button,
        Qt.MouseButton.NoButton,
        modifiers=modifiers,
    )


def send_hover(view: Any, points: Sequence[QPointF], *, qtbot: Any = None) -> None:
    """Mouse moves without a button through ``points`` (crosshair and readout)."""
    for k, pos in enumerate(points):
        if k:
            _pause(qtbot)
        _mouse(
            view,
            QEvent.Type.MouseMove,
            pos,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            modifiers=Qt.KeyboardModifier.NoModifier,
        )


def send_click(
    view: Any,
    pos: QPointF,
    *,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    """Press and release at ``pos`` (pyqtgraph reports the click on release)."""
    _mouse(view, QEvent.Type.MouseButtonPress, pos, button, button, modifiers=modifiers)
    _mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        pos,
        button,
        Qt.MouseButton.NoButton,
        modifiers=modifiers,
    )


def send_double_click(
    view: Any,
    pos: QPointF,
    *,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    """A double-click as Qt delivers one: press, release, double-click, release [PL19].
    pyqtgraph reports the first press/release as a click and the double-click separately,
    through ``sigMouseClicked`` with ``double()`` True."""
    send_click(view, pos, button=button, modifiers=modifiers)
    _mouse(view, QEvent.Type.MouseButtonDblClick, pos, button, button, modifiers=modifiers)
    _mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        pos,
        button,
        Qt.MouseButton.NoButton,
        modifiers=modifiers,
    )


# ---------------------------------------------------------------------------------------------
# what is drawn
# ---------------------------------------------------------------------------------------------
def _view_boxes(view: Any) -> list[Any]:
    """The main view box first, then the plot's other view boxes in scene order."""
    import pyqtgraph as pg

    main = main_view_box(view)
    scene = main.scene()
    others = [] if scene is None else [i for i in scene.items() if isinstance(i, pg.ViewBox)]
    return [main, *[b for b in reversed(others) if b is not main]]


def plot_curves(view: Any) -> list[Any]:
    """The ``PlotCurveItem``s added to the plot's view boxes (main view box first), in the
    order they were added; children of curves (preview joins) are not listed."""
    import pyqtgraph as pg

    return [
        item
        for box in _view_boxes(view)
        for item in box.addedItems
        if isinstance(item, pg.PlotCurveItem)
    ]


def curve_data(view: Any, i: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Copies of what curve ``i`` draws (``getData()``, after any pyqtgraph processing [TS9]):
    ``view.curve(i)`` when the view provides it, else the ``i``-th of :func:`plot_curves`."""
    getter = getattr(view, "curve", None)
    curve = getter(i) if callable(getter) else plot_curves(view)[i]
    x, y = curve.getData()
    if x is None or y is None:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    return np.array(x, dtype=np.float64), np.array(y, dtype=np.float64)


def view_range(view: Any) -> Range:
    """``((x0, x1), (y0, y1))`` of the main view box: ``view.view_range()`` when the view
    provides it (``PlotView``), else the view box's range."""
    own = getattr(view, "view_range", None)
    if callable(own):
        (x0, x1), (y0, y1) = own()
    else:
        (x0, x1), (y0, y1) = main_view_box(view).viewRange()
    return (float(x0), float(x1)), (float(y0), float(y1))


def wait_refined(
    qtbot: Any,
    controller: Any,
    *,
    until: Callable[[], bool] | None = None,
    timeout_ms: int = REFINE_WAIT_MS,
) -> None:
    """Wait until ``controller.phase`` is ``"ready"`` (the overview is complete, or came from
    the cache or arithmetic) and ``until()`` holds, if given."""

    def done() -> bool:
        return getattr(controller, "phase", None) == "ready" and (until is None or until())

    qtbot.waitUntil(done, timeout=timeout_ms)


# ---------------------------------------------------------------------------------------------
# lit pixels (the rendered M4 check)
# ---------------------------------------------------------------------------------------------
def device_rect(view: Any) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)``: the main view box in device pixels of ``view.grab()``, one device
    pixel inside its border on every side (the border pixels mix the box and its frame)."""
    vb = main_view_box(view)
    dpr = float(view.devicePixelRatioF())
    rect = view.viewportTransform().mapRect(vb.sceneBoundingRect())
    offset = view.viewport().pos()
    left, top = rect.left() + offset.x(), rect.top() + offset.y()
    return (
        math.ceil(left * dpr) + 1,
        math.ceil(top * dpr) + 1,
        math.floor((left + rect.width()) * dpr) - 1,
        math.floor((top + rect.height()) * dpr) - 1,
    )


def _rgb(image: QImage) -> NDArray[np.int16]:
    img = image.convertToFormat(QImage.Format.Format_RGB32)
    w, h = img.width(), img.height()
    raw = np.frombuffer(img.constBits(), dtype=np.uint8, count=img.bytesPerLine() * h)
    bgra = raw.reshape(h, img.bytesPerLine())[:, : w * 4].reshape(h, w, 4)
    return bgra[:, :, 2::-1].astype(np.int16)  # B, G, R, A in memory -> R, G, B


def lit_pixels(view: Any, *, background: QColor | str | None = None) -> NDArray[np.bool_]:
    """The device pixels of the main view box (:func:`device_rect`) whose colour differs from
    the background (``view.backgroundBrush()``'s colour unless given) by more than
    :data:`LIT_TOLERANCE` (sum over R, G, B): a 2-D bool array, rows top to bottom."""
    bg = QColor(background) if background is not None else view.backgroundBrush().color()
    rgb = _rgb(view.grab().toImage())
    x0, y0, x1, y1 = device_rect(view)
    sub = rgb[y0:y1, x0:x1]
    ref = np.array([bg.red(), bg.green(), bg.blue()], dtype=np.int16)
    return np.asarray(np.abs(sub - ref).sum(axis=2) > LIT_TOLERANCE)


def render_full(
    view: Any,
    x: NDArray[Any],
    y: NDArray[Any],
    *,
    color: QColor | str | None = None,
    background: QColor | str | None = None,
) -> NDArray[np.bool_]:
    """:func:`lit_pixels` of every point of ``(x, y)`` drawn as one 1 px cosmetic,
    non-antialiased polyline (``connect="finite"``) in the main view box at its current range,
    in place of everything the plot's view boxes draw (hidden for the grab, shown again
    after). The colour defaults to the first visible curve's pen colour."""
    import pyqtgraph as pg

    curves = [c for c in plot_curves(view) if c.isVisible()]
    if color is None:
        color = curves[0].opts["pen"].color() if curves else QColor("black")
    pen = pg.mkPen(QColor(color), width=1)
    pen.setCosmetic(True)
    hidden = [  # everything in the view boxes, also items added with ignoreBounds=True
        item
        for box in _view_boxes(view)
        for item in box.childGroup.childItems()
        if item.isVisible()
    ]
    full = pg.PlotCurveItem(
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.float64),
        pen=pen,
        connect="finite",
        antialias=False,
    )
    vb = main_view_box(view)
    try:
        for item in hidden:
            item.setVisible(False)
        vb.addItem(full, ignoreBounds=True)
        return lit_pixels(view, background=background)
    finally:
        vb.removeItem(full)
        for item in hidden:
            item.setVisible(True)


def differing_share(drawn: NDArray[np.bool_], full: NDArray[np.bool_]) -> float:
    """The share of ``full``'s lit pixels that ``drawn`` lights differently: the symmetric
    difference over the lit pixels of the full rendering (0 when nothing is lit) [CS1]."""
    if drawn.shape != full.shape:
        raise ValueError(f"shapes differ: {drawn.shape} and {full.shape}")
    lit = int(np.count_nonzero(full))
    return float(np.count_nonzero(drawn ^ full)) / lit if lit else 0.0


# ---------------------------------------------------------------------------------------------
# child processes at DPR 2
# ---------------------------------------------------------------------------------------------
def offscreen_env(
    tmp: Path, *, scale: int = 2, base: dict[str, str] | None = None
) -> dict[str, str]:
    """Environment of a child process on an offscreen screen of 2600 x 1500 logical pixels at
    ``QT_SCALE_FACTOR=scale`` (the screen config's own ``dpr`` key reaches only ``QScreen``
    [M3:GR14]). ``base`` defaults to this process's environment. Run the child with
    ``cwd=REPO``: the screen config is named relative to it."""
    config = tmp / f"plot_screen_{scale}.json"
    config.write_text(
        json.dumps(
            {
                "screens": [
                    {
                        "name": f"plot{scale}",
                        "x": 0,
                        "y": 0,
                        "width": 2600 * scale,
                        "height": 1500 * scale,
                        "logicalDpi": 96,
                        "logicalBaseDpi": 96,
                        "dpr": 1,
                    }
                ]
            }
        )
    )
    env = dict(os.environ if base is None else base)
    env["QT_QPA_PLATFORM"] = offscreen_platform(config)
    env["QT_SCALE_FACTOR"] = str(scale)
    return env


def offscreen_platform(config: Path) -> str:
    """``QT_QPA_PLATFORM`` for an offscreen screen config, for a child run with ``cwd=REPO``.
    Qt splits the platform's arguments at colons, so the config is named relative to the
    repository: a Windows drive letter would end the path at its colon (the child then died
    at start with 0xC0000409 and no output). Hence pytest's temporary files on the
    checkout's drive (ci.yml sets TEMP on Windows)."""
    try:
        where = os.path.relpath(config, REPO)
    except ValueError:
        raise RuntimeError(
            f"the screen config {config} is not on the drive of {REPO}: put pytest's "
            "temporary files there (TEMP, or --basetemp)"
        ) from None
    return f"offscreen:configfile={where}"

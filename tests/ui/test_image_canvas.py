"""``ImageCanvas``: drawing, square and stretched display, input, the colour bar, hit tests,
lifetime, exports and frames (Milestone 5a contract 4.4.2, 6.4, 8.2, 8.4) [IM1][IM2][IM5].

* **Rule 49 by spy:** every ``ImageItem.setImage`` with an array gets ``uint8`` indices with a
  ``(256, 4)`` lookup table or ``uint8`` RGB/RGBA, always ``levels=None``; no item is ever
  downsampled by pyqtgraph (layers above 32,767 texels a side are split); the colour bar is
  its own 256 × 1 ramp (no ``ColorBarItem``) and every item keeps ``levels=None`` through
  colormap and level-text changes.
* **Placement:** the overview covers ``(0, 0, cols, rows)``; the detail its region, above it;
  a layer's partial last row and column of blocks are clipped to the image. Deep zooms (the
  last 64 rows of a 10**10-row image) draw the right colours with every piece's device
  rectangle bounded (Qt drew nothing there with whole-layer items, see ``canvas.py``).
* **Square and stretched:** the aspect is locked 1:1 after construction and stays locked
  through an axis wheel and a Shift+box zoom; ``/grid_1e10x1e6``'s size and a 10**6 × 128 size
  fill the view box stretched, both axes shown; ``set_square`` toggles; row 0 is at the top and
  ticks are exact integers up to 10**10.
* **Input (6.4):** wheel 0.743× about the pointer, drag, Shift+box, double-click fit; every key
  of 6.4 (Shift+arrow with no selection selects the centre pixel) and their ``ShortcutOverride``
  taken while window actions with the same sequences are bound (other actions still fire);
  zoom limits (64 device pixels per pixel, the fitted size / 4).
* **Hit tests:** hover and click give Python-int pixels, row 9,999,999,999 of a 10**10-row
  image included; ``device_target`` is the view box times the DPR (DPR 2 in a child process).
* **Lifetime and exports:** no QObject left to the cyclic garbage collector after showing and
  deleting a canvas; paint-trace entries; ``render_png`` at 2×.
* **Frames (8.4):** 32 frames at 1200 × 800, DPR 1 here and DPR 2 in a child, and 32 colormap
  changes to their painted frame at DPR 2: medians asserted (``ui_limit``; strict 16 ms with
  ``TINYH5_STRICT_TIMING=1``), maxima reported (strict 25 ms, rule 44); 2560 × 1440 at DPR 2
  reported only (11.2).

The DPR-2 parts run as ``python -m tests.ui.test_image_canvas --child CASE``.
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
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
import pytest
import shiboken6
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QEventLoop, QObject, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget

from tests.timing import ui_limit
from tests.ui import imagedriver, plotdriver
from tests.ui.imagedriver import (
    drawn_index,
    lit_rgb,
    override_taken,
    pixel_pos,
    plot_events,
    send_click,
    send_double_click,
    send_drag,
    send_hover,
    send_key,
    send_wheel,
)
from tinyh5.ui.grid.controller import PaintTrace
from tinyh5.ui.image import colormaps
from tinyh5.ui.image.canvas import (
    DRAW_LIMIT_PX,
    ITEM_MAX_SIDE,
    KEY_PAN_FRACTION,
    KEY_ZOOM_FACTOR,
    MARKER_MIN_PX,
    MAX_DEVICE_PX_PER_PIXEL,
    MIN_FIT_FRACTION,
    TRACE_EXPORT,
    TRACE_PART,
    ImageCanvas,
    render_png,
)
from tinyh5.ui.image.model import ImageLayer, ViewRect
from tinyh5.ui.plot.theme import PlotTheme
from tinyh5.ui.theme.tokens import DARK, LIGHT

pytestmark = pytest.mark.gui

LIGHT_THEME = PlotTheme.from_tokens(LIGHT, dark=False)
DARK_THEME = PlotTheme.from_tokens(DARK, dark=True)
VIEW_SIZE = (1200, 800)
NOTCH = 1.02**-15  # one 120-unit wheel notch [TS9]
GRID = (10**10, 10**6)  # /grid_1e10x1e6
GRID_FACTORS = (2**23, 2**10)  # its stretched overview: 1,193 × 977
FRAMES = 32
_SHIFT = Qt.KeyboardModifier.ShiftModifier
_CTRL = Qt.KeyboardModifier.ControlModifier

type Wait = Callable[[Callable[[], bool]], None]


# =============================================================================================
# rigs and layers
# =============================================================================================
@dataclass
class Rig:
    host: QWidget
    canvas: ImageCanvas
    trace: PaintTrace
    wait: Wait

    @property
    def vb(self) -> Any:
        return self.canvas.getPlotItem().getViewBox()

    def pos(self, row: float, col: float) -> QPointF:
        return pixel_pos(self.canvas, row, col)

    def ranges(self) -> tuple[tuple[float, float], tuple[float, float]]:
        (x0, x1), (y0, y1) = self.vb.viewRange()
        return (float(x0), float(x1)), (float(y0), float(y1))

    def spans(self) -> tuple[float, float]:
        (x0, x1), (y0, y1) = self.ranges()
        return x1 - x0, y1 - y0

    def scales(self) -> tuple[float, float]:
        """Logical pixels per data pixel along x and y."""
        rect = imagedriver.box_rect(self.canvas)
        sx, sy = self.spans()
        return rect.width() / sx, rect.height() / sy

    def device_size(self) -> tuple[float, float]:
        rect = imagedriver.box_rect(self.canvas)
        dpr = float(self.canvas.devicePixelRatioF())
        return rect.width() * dpr, rect.height() * dpr


def build_rig(
    wait: Wait, *, theme: PlotTheme = LIGHT_THEME, size: tuple[int, int] = VIEW_SIZE
) -> Rig:
    host = QWidget()
    plotdriver.ensure_ready(host)
    trace = PaintTrace()
    canvas = ImageCanvas(theme, host)
    canvas.set_paint_trace(trace)
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(canvas)
    host.resize(*size)
    return Rig(host, canvas, trace, wait)


def settle(rig: Rig) -> None:
    """Shown and laid out: the view box no longer moves (axes size to their tick texts)."""
    last: list[Any] = [None]

    def settled() -> bool:
        rig.canvas.grab()
        rect = imagedriver.box_rect(rig.canvas)
        same = rect == last[0]
        last[0] = rect
        return same and rect.width() > 100

    rig.wait(settled)


@pytest.fixture
def make_rig(qtbot: Any) -> Iterator[Callable[..., Rig]]:
    import contextlib

    with contextlib.ExitStack() as stack:

        def make(
            *, image: tuple[int, int] = (2048, 2048), square: bool = True, **kwargs: Any
        ) -> Rig:
            rig = build_rig(lambda c: qtbot.waitUntil(c, timeout=10_000), **kwargs)
            stack.enter_context(plot_events())  # after the runtime applied mouseRateLimit 60
            qtbot.addWidget(rig.host)  # the host, never the PlotWidget [PL27]
            rig.host.show()
            qtbot.waitExposed(rig.host)
            rig.canvas.set_square(square)
            rig.canvas.set_image_size(*image)
            settle(rig)
            rig.canvas.fit()
            settle(rig)
            return rig

        yield make


@pytest.fixture
def rig(make_rig: Callable[..., Rig]) -> Rig:
    return make_rig()


def random_index(shape: tuple[int, int], seed: int = 0) -> NDArray[np.uint8]:
    return np.random.default_rng(seed).integers(1, 256, shape, dtype=np.uint8)


def gray_layer(
    shape: tuple[int, int], *, r0: int = 0, c0: int = 0, kr: int = 1, kc: int = 1, seed: int = 0
) -> ImageLayer:
    values = np.zeros(shape, dtype=np.float32)
    return ImageLayer(values, random_index(shape, seed), r0, c0, kr, kc, 0, False)


def overview_of(rows: int, cols: int, fr: int, fc: int, seed: int = 0) -> ImageLayer:
    return gray_layer((-(-rows // fr), -(-cols // fc)), kr=fr, kc=fc, seed=seed)


def latest(values: list[Any]) -> Any:
    """``values[-1]`` read now (a call: the type checker does not narrow it between asserts)."""
    return values[-1]


def recorder(signal: Any) -> list[Any]:
    out: list[Any] = []
    signal.connect(lambda *args: out.append(args[0] if args else None))
    return out


def show_rect(rig: Rig, r0: float, r1: float, c0: float, c1: float) -> None:
    rig.canvas.set_view_rect(ViewRect(r0, r1, c0, c1))
    settle(rig)
    rig.canvas.set_view_rect(ViewRect(r0, r1, c0, c1))


def expected_color(
    lut: NDArray[np.uint8], layer: ImageLayer, row: int, col: int
) -> tuple[int, int, int]:
    assert layer.index is not None
    i, j = (row - layer.r0) // layer.kr, (col - layer.c0) // layer.kc
    r, g, b = (int(v) for v in lut[int(layer.index[i, j])][:3])
    return r, g, b


@pytest.fixture
def set_image_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, dict[str, Any]]]:
    """Every ``ImageItem.setImage`` call that passes an array: ``(array, keywords)``."""
    calls: list[tuple[Any, dict[str, Any]]] = []
    real = pg.ImageItem.setImage

    def spy(self: Any, image: Any = None, *args: Any, **kwargs: Any) -> Any:
        if image is not None:
            calls.append((image, dict(kwargs)))
        return real(self, image, *args, **kwargs)

    monkeypatch.setattr(pg.ImageItem, "setImage", spy)
    return calls


def image_items(canvas: ImageCanvas) -> list[Any]:
    return [i for i in canvas.scene().items() if isinstance(i, pg.ImageItem)]


# =============================================================================================
# rule 49: what the items are fed
# =============================================================================================
def test_items_receive_only_uint8_with_a_256_entry_lut_or_uint8_rgb(
    make_rig: Callable[..., Rig], set_image_calls: list[tuple[Any, dict[str, Any]]]
) -> None:
    rig = make_rig(image=(512, 640))
    canvas = rig.canvas
    canvas.set_lut(colormaps.lut("viridis"))
    canvas.set_overview(gray_layer((256, 320), kr=2, kc=2))
    canvas.set_detail(gray_layer((64, 80), r0=100, c0=200))
    canvas.set_colorbar(True, ("0", "255"))
    canvas.set_lut(colormaps.lut("magma"))
    rgb = ImageLayer(np.zeros((512, 640, 3), np.uint8), None, 0, 0, 1, 1, 0, True)
    canvas.set_overview(rgb)
    rgba = ImageLayer(np.zeros((32, 32, 4), np.uint8), None, 0, 0, 1, 1, 0, True)
    canvas.set_detail(rgba)
    canvas.zoom(8.0)  # cuts and pieces go through the same path
    canvas.grab()
    assert len(set_image_calls) >= 4
    for image, kwargs in set_image_calls:
        assert isinstance(image, np.ndarray)
        assert image.dtype == np.uint8
        assert "levels" in kwargs
        assert kwargs["levels"] is None
        assert kwargs.get("autoLevels") is False
        lut = kwargs.get("lut")
        if image.ndim == 2:
            assert lut is not None
            assert lut.dtype == np.uint8
            assert lut.shape == (256, 4)
        else:
            assert image.shape[2] in (3, 4)
            assert lut is None
        assert max(image.shape[:2]) <= ITEM_MAX_SIDE
    for item in image_items(canvas):
        assert item.levels is None
        assert item.autoDownsample is False
        assert item.axisOrder == "row-major"


def test_layers_above_32767_texels_a_side_are_split_never_downsampled(
    make_rig: Callable[..., Rig], monkeypatch: pytest.MonkeyPatch
) -> None:
    downsampled: list[object] = []
    monkeypatch.setattr(pg.ImageItem, "setAutoDownsample", lambda *a, **_k: downsampled.append(a))
    rig = make_rig(image=(40_000, 64), square=False)
    layer = gray_layer((40_000, 64))
    rig.canvas.set_overview(layer)
    rig.canvas.grab()
    pieces = rig.canvas.drawn_pieces("overview")
    assert [(p.i0, p.i1) for p in pieces] == [(0, ITEM_MAX_SIDE), (ITEM_MAX_SIDE, 40_000)]
    assert downsampled == []
    assert all(not p.item.autoDownsample for p in pieces)
    drawn = drawn_index(rig.canvas, "overview")
    assert drawn is not None
    assert layer.index is not None
    assert np.array_equal(drawn, layer.index)


# =============================================================================================
# placement
# =============================================================================================
def test_the_overview_covers_the_image_and_the_detail_its_region(rig: Rig) -> None:
    canvas = rig.canvas
    overview = gray_layer((1024, 1024), kr=2, kc=2)
    canvas.set_overview(overview)
    (piece,) = canvas.drawn_pieces("overview")
    assert piece.rect == QRectF(0, 0, 2048, 2048)
    assert piece.item.mapRectToView(piece.item.boundingRect()) == QRectF(0, 0, 2048, 2048)
    drawn = drawn_index(canvas, "overview")
    assert drawn is not None
    assert overview.index is not None
    assert np.array_equal(drawn, overview.index)
    detail = gray_layer((300, 200), r0=600, c0=1000, kr=1, kc=2, seed=3)
    canvas.set_detail(detail)
    (dpiece,) = canvas.drawn_pieces("detail")
    assert dpiece.rect == QRectF(1000, 600, 400, 300)
    assert dpiece.item.zValue() > piece.item.zValue()
    assert canvas.detail_layer() is detail
    assert canvas.overview_layer() is overview
    canvas.set_detail(None)
    assert canvas.drawn_pieces("detail") == ()
    assert len(image_items(canvas)) == 2  # the overview and the colour bar's ramp


def test_a_partial_last_block_is_clipped_to_the_image(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig(image=(999, 1001))
    canvas = rig.canvas
    canvas.set_lut(colormaps.lut("viridis"))
    layer = gray_layer((143, 334), kr=7, kc=3)  # 143 * 7 = 1,001 rows, 334 * 3 = 1,002 cols
    canvas.set_overview(layer)
    rects = [p.rect for p in canvas.drawn_pieces("overview")]
    assert rects == [
        QRectF(0, 0, 999, 994),
        QRectF(999, 0, 2, 994),
        QRectF(0, 994, 999, 5),
        QRectF(999, 994, 2, 5),
    ]
    union = rects[0].united(rects[1]).united(rects[2]).united(rects[3])
    assert union == QRectF(0, 0, 1001, 999)
    show_rect(rig, 960, 999, 960, 1001)
    rgb = imagedriver.grab_rgb(canvas)
    lut = canvas.lut()
    for row, col in ((998, 1000), (994, 999), (993, 998), (996, 970), (970, 1000)):
        color = lit_rgb(canvas, row, col, rgb=rgb)
        assert color == expected_color(lut, layer, row, col), (row, col)


def test_deep_zoom_draws_the_right_texels_with_bounded_pieces(make_rig: Callable[..., Rig]) -> None:
    """The last 64 rows of a 10**10 × 10**6 image: Qt drew nothing there when the overview was
    one item of about 10**11 device pixels; the canvas draws a bounded cut instead."""
    rig = make_rig(image=GRID, square=False)
    canvas = rig.canvas
    canvas.set_lut(colormaps.lut("viridis"))
    layer = overview_of(*GRID, *GRID_FACTORS)
    assert layer.shape == (1193, 977)
    canvas.set_overview(layer)
    lut = canvas.lut()
    cases = [
        (GRID[0] - 64, GRID[0], 0, 8_192),
        (GRID[0] - 64, GRID[0], GRID[1] - 64, GRID[1]),
        (GRID[0] / 2, GRID[0] / 2 + 20, GRID[1] / 2, GRID[1] / 2 + 30),
        (3e9, 3.5e9, 1_000, 2_000),
    ]
    fr, fc = GRID_FACTORS
    for r0, r1, c0, c1 in cases:
        show_rect(rig, r0, r1, c0, c1)
        rgb = imagedriver.grab_rgb(canvas)
        (x0, x1), (y0, y1) = rig.ranges()
        dev_w, dev_h = rig.device_size()
        for p in canvas.drawn_pieces("overview"):  # every piece stays near the view
            left = (p.rect.left() - x0) / (x1 - x0) * dev_w
            right = (p.rect.right() - x0) / (x1 - x0) * dev_w
            top = (p.rect.top() - y0) / (y1 - y0) * dev_h
            bottom = (p.rect.bottom() - y0) / (y1 - y0) * dev_h
            assert left >= -DRAW_LIMIT_PX - 1, (r0, p)
            assert top >= -DRAW_LIMIT_PX - 1, (r0, p)
            assert right <= dev_w + DRAW_LIMIT_PX + 1
            assert bottom <= dev_h + DRAW_LIMIT_PX + 1
        checked = 0
        for fy in (0.17, 0.5, 0.83):
            for fx in (0.15, 0.5, 0.85):
                # the centre of the texel under this point of the view, where it is visible
                tr = math.floor((y0 + (y1 - y0) * fy) / fr)
                tc = math.floor((x0 + (x1 - x0) * fx) / fc)
                top, low = max(tr * fr, y0, 0.0), min((tr + 1) * fr, y1, float(GRID[0]))
                left, right = max(tc * fc, x0, 0.0), min((tc + 1) * fc, x1, float(GRID[1]))
                row, col = math.floor(top / 2 + low / 2), math.floor(left / 2 + right / 2)
                if (low - top) * dev_h / (y1 - y0) < 6 or (right - left) * dev_w / (x1 - x0) < 6:
                    continue  # a texel of a few device pixels: sampling at its edge is ambiguous
                color = lit_rgb(canvas, row, col, rgb=rgb)
                assert color == expected_color(lut, layer, row, col), (r0, row, col)
                checked += 1
        assert checked >= 4, (r0, checked)


def test_a_cut_layer_is_kept_while_pans_stay_inside_it(
    make_rig: Callable[..., Rig], set_image_calls: list[tuple[Any, dict[str, Any]]]
) -> None:
    rig = make_rig(image=GRID, square=False)
    rig.canvas.set_overview(overview_of(*GRID, *GRID_FACTORS))
    show_rect(rig, 3e9, 3.2e9, 0, 2_000)
    before = [(p.i0, p.i1, p.j0, p.j1, p.item) for p in rig.canvas.drawn_pieces("overview")]
    calls = len(set_image_calls)
    for k in range(5):  # small pans: the same cut, no new arrays
        rig.canvas.set_view_rect(ViewRect(3e9 + k * 1e6, 3.2e9 + k * 1e6, 0, 2_000))
    after = [(p.i0, p.i1, p.j0, p.j1, p.item) for p in rig.canvas.drawn_pieces("overview")]
    assert after == before
    assert len(set_image_calls) == calls


# =============================================================================================
# square and stretched
# =============================================================================================
def test_square_pixels_are_locked_after_construction_and_kept_by_axis_wheels_and_boxes(
    rig: Rig,
) -> None:
    vb = rig.vb
    assert vb.state["aspectLocked"] == 1.0
    assert vb.state["yInverted"] is True
    assert rig.canvas.square is True
    sx, sy = rig.scales()
    assert sx == pytest.approx(sy, rel=1e-9)
    for name in ("left", "bottom"):
        assert send_wheel(rig.canvas, plotdriver.axis_pos(rig.canvas, name), 240)
        sx, sy = rig.scales()
        assert sx == pytest.approx(sy, rel=1e-6), name
    rig.canvas.fit()
    # QGraphicsView gives the scene whole viewport pixels (``position().toPoint()``): the drag
    # runs from the whole pixel at or before one centre to the one at or after the other, so
    # the box spans both centres whatever fractions the layout gives them (Linux CI: the
    # second centre's x rounded 0.1 px short).
    first, second = rig.pos(300, 300), rig.pos(500, 900)
    start = QPointF(math.floor(first.x()), math.floor(first.y()))
    end = QPointF(math.ceil(second.x()), math.ceil(second.y()))
    send_drag(rig.canvas, start, end, modifiers=_SHIFT)
    sx, sy = rig.scales()
    assert sx == pytest.approx(sy, rel=1e-6)
    (x0, x1), (y0, y1) = rig.ranges()  # the box ran between the two pixels' centres
    assert x0 <= 300.5
    assert x1 >= 900.5
    assert y0 <= 300.5
    assert y1 >= 500.5
    assert x1 - x0 < 2048 / 2


@pytest.mark.parametrize("image", [GRID, (10**6, 128)])
def test_stretched_images_fill_the_view_box_and_toggle(
    make_rig: Callable[..., Rig], image: tuple[int, int]
) -> None:
    rig = make_rig(image=image, square=False)
    canvas = rig.canvas
    assert canvas.square is False
    assert rig.vb.state["aspectLocked"] is False
    assert rig.ranges() == ((0.0, float(image[1])), (0.0, float(image[0])))
    plot_item = canvas.getPlotItem()
    assert plot_item.getAxis("left").isVisible()
    assert plot_item.getAxis("bottom").isVisible()
    assert canvas.view_rect() == ViewRect(0, image[0], 0, image[1])
    canvas.set_square(True)
    settle(rig)
    assert rig.vb.state["aspectLocked"] == 1.0
    sx, sy = rig.scales()
    assert sx == pytest.approx(sy, rel=1e-6)
    (x0, x1), (y0, y1) = rig.ranges()
    assert y0 <= 0
    assert y1 >= image[0]
    assert x0 <= 0
    assert x1 >= image[1]
    canvas.set_square(False)
    settle(rig)
    assert rig.ranges() == ((0.0, float(image[1])), (0.0, float(image[0])))


def test_toggling_square_keeps_a_zoomed_view_centre(rig: Rig) -> None:
    show_rect(rig, 100, 300, 500, 700)
    (x0, x1), (y0, y1) = rig.ranges()
    rig.canvas.set_square(False)
    (a0, a1), (b0, b1) = rig.ranges()
    assert (a0 + a1) / 2 == pytest.approx((x0 + x1) / 2)
    assert (b0 + b1) / 2 == pytest.approx((y0 + y1) / 2)


def test_row_0_is_at_the_top_and_ticks_are_exact_integers_to_1e10(
    make_rig: Callable[..., Rig],
) -> None:
    rig = make_rig(image=GRID, square=False)
    rect = imagedriver.box_rect(rig.canvas)
    top_left = rig.vb.mapViewToScene(QPointF(0.0, 0.0))
    assert top_left.x() == pytest.approx(rect.left())
    assert top_left.y() == pytest.approx(rect.top())
    bottom = rig.vb.mapViewToScene(QPointF(0.0, float(GRID[0])))
    assert bottom.y() == pytest.approx(rect.bottom())
    left = rig.canvas.getPlotItem().getAxis("left")
    levels = left.tickValues(0.0, float(GRID[0]), rect.height())
    values = [v for _, vs in levels for v in vs]
    assert values
    assert all(float(v).is_integer() for v in values)
    assert 1e10 in values
    spacing = levels[0][0]
    assert left.tickStrings([1e10, 9_999_999_999.0], 1.0, spacing)[0] == "10,000,000,000"
    assert left.labelText == "Row"
    assert rig.canvas.getPlotItem().getAxis("bottom").labelText == "Column"


# =============================================================================================
# mouse
# =============================================================================================
def test_one_wheel_notch_scales_both_spans_by_0743_about_the_pointer(rig: Rig) -> None:
    from tinyh5.ui.plot.viewbox import scene_to_view

    changes = recorder(rig.canvas.rangeChanged)
    sx, sy = rig.spans()
    at = rig.pos(700, 500)
    pointer = QPointF(round(at.x()), round(at.y()))  # Qt maps wheel positions to whole pixels
    scene = rig.canvas.mapToScene(pointer.toPoint())
    before = scene_to_view(rig.vb, scene)
    assert send_wheel(rig.canvas, pointer, 120)
    nx, ny = rig.spans()
    assert nx / sx == pytest.approx(NOTCH, rel=1e-9)
    assert ny / sy == pytest.approx(NOTCH, rel=1e-9)
    after = scene_to_view(rig.vb, scene)  # the data under the pointer stays there
    assert after == pytest.approx(before, abs=1e-6)
    assert len(changes) == 1
    assert isinstance(changes[0], ViewRect)
    assert changes[0] == rig.canvas.view_rect()


def test_a_drag_pans_and_reports_each_move(rig: Rig) -> None:
    rig.canvas.zoom(4.0)
    changes = recorder(rig.canvas.rangeChanged)
    (x0, _x1), (y0, _y1) = rig.ranges()
    sx, _sy = rig.scales()
    start = rig.pos(1000, 1000)
    end = QPointF(start.x() - 100, start.y() - 50)
    send_drag(rig.canvas, start, end)
    (a0, _a1), (b0, _b1) = rig.ranges()
    assert a0 - x0 == pytest.approx(100 / sx, rel=1e-6)
    assert b0 - y0 == pytest.approx(50 / sx, rel=1e-6)
    assert len(changes) == plotdriver.DRAG_STEPS


def test_a_double_click_fits_and_keeps_the_selection_held_before(rig: Rig) -> None:
    resets = recorder(rig.canvas.resetRequested)
    clicks = recorder(rig.canvas.pixelClicked)
    show_rect(rig, 0, 64, 0, 64)  # about 12 pixels per data pixel: clicks hit one pixel
    send_click(rig.canvas, rig.pos(10, 20))
    assert clicks == [(10, 20)]
    send_double_click(rig.canvas, rig.pos(30, 40))
    assert resets == [None]
    assert clicks == [(10, 20), (30, 40), (10, 20)]
    assert rig.canvas.selected() == (10, 20)
    sx, sy = rig.spans()
    assert min(sx, sy) == pytest.approx(2048)


def test_click_hover_and_leave_give_python_int_pixels_up_to_row_9_999_999_999(
    make_rig: Callable[..., Rig],
) -> None:
    rig = make_rig(image=GRID, square=False)
    canvas = rig.canvas
    hovered = recorder(canvas.pixelHovered)
    clicked = recorder(canvas.pixelClicked)
    show_rect(rig, GRID[0] - 64, GRID[0], GRID[1] - 100, GRID[1])
    last = (GRID[0] - 1, GRID[1] - 1)
    send_hover(canvas, [rig.pos(*last)])
    send_click(canvas, rig.pos(*last))
    assert latest(hovered) == last
    assert latest(clicked) == last
    assert all(type(v) is int for v in (*latest(hovered), *latest(clicked)))
    assert canvas.selected() == last
    assert canvas.hovered() == last
    send_hover(canvas, [rig.pos(GRID[0] - 30, GRID[1] - 51)])
    assert latest(hovered) == (9_999_999_970, 999_949)
    show_rect(rig, GRID[0] - 32, GRID[0] + 32, GRID[1] - 50, GRID[1] + 50)
    send_hover(canvas, [rig.pos(GRID[0] + 5, GRID[1] + 5)])  # beyond the image
    assert latest(hovered) is None
    send_click(canvas, rig.pos(GRID[0] + 5, GRID[1] + 5))
    assert latest(clicked) is None
    assert canvas.selected() is None
    send_hover(canvas, [rig.pos(GRID[0] - 2, GRID[1] - 2)])
    assert latest(hovered) == (GRID[0] - 2, GRID[1] - 2)
    QApplication.sendEvent(canvas, QEvent(QEvent.Type.Leave))
    assert latest(hovered) is None


def test_right_click_asks_for_the_menu(rig: Rig) -> None:
    menus = recorder(rig.canvas.contextMenuRequested)
    send_click(rig.canvas, rig.pos(50, 50), button=Qt.MouseButton.RightButton)
    assert len(menus) == 1


# =============================================================================================
# keys (6.4)
# =============================================================================================
def focus(rig: Rig, qtbot: Any) -> None:
    rig.host.activateWindow()
    rig.canvas.setFocus()
    qtbot.waitUntil(rig.canvas.hasFocus, timeout=5_000)


def test_the_image_keys(rig: Rig, qtbot: Any) -> None:
    canvas = rig.canvas
    focus(rig, qtbot)
    resets = recorder(canvas.resetRequested)
    actual = recorder(canvas.actualPixelsRequested)
    steps = recorder(canvas.sliceStepRequested)
    shows = recorder(canvas.showInDataRequested)
    menus = recorder(canvas.contextMenuRequested)
    clicks = recorder(canvas.pixelClicked)
    changes = recorder(canvas.rangeChanged)

    assert send_key(canvas, Qt.Key.Key_1)
    assert actual == [None]
    dev_w, dev_h = rig.device_size()
    sx, sy = rig.spans()
    assert sx == pytest.approx(dev_w)
    assert sy == pytest.approx(dev_h)

    for key in (Qt.Key.Key_R, Qt.Key.Key_Home):
        canvas.zoom(2.0)
        assert send_key(canvas, key)
        assert min(rig.spans()) == pytest.approx(2048)
    assert resets == [None, None]

    sx, sy = rig.spans()
    for key, mods, factor in (
        (Qt.Key.Key_Plus, Qt.KeyboardModifier.NoModifier, KEY_ZOOM_FACTOR),
        (Qt.Key.Key_Plus, _SHIFT, KEY_ZOOM_FACTOR),
        (Qt.Key.Key_Equal, Qt.KeyboardModifier.NoModifier, KEY_ZOOM_FACTOR),
        (Qt.Key.Key_Minus, Qt.KeyboardModifier.NoModifier, 1 / KEY_ZOOM_FACTOR),
    ):
        (x0, x1), (y0, y1) = rig.ranges()
        assert send_key(canvas, key, mods)
        nx, ny = rig.spans()
        assert sx / nx == pytest.approx(factor, rel=1e-9)
        (a0, a1), (b0, b1) = rig.ranges()
        assert (a0 + a1) / 2 == pytest.approx((x0 + x1) / 2)  # about the centre
        assert (b0 + b1) / 2 == pytest.approx((y0 + y1) / 2)
        sx, sy = nx, ny

    for key, dx, dy in (
        (Qt.Key.Key_Left, -1, 0),
        (Qt.Key.Key_Right, 1, 0),
        (Qt.Key.Key_Up, 0, -1),  # towards row 0, the top of the image
        (Qt.Key.Key_Down, 0, 1),
    ):
        (x0, x1), (y0, y1) = rig.ranges()
        assert send_key(canvas, key)
        (a0, _a1), (b0, _b1) = rig.ranges()
        assert a0 - x0 == pytest.approx(dx * (x1 - x0) * KEY_PAN_FRACTION, abs=1e-9)
        assert b0 - y0 == pytest.approx(dy * (y1 - y0) * KEY_PAN_FRACTION, abs=1e-9)

    canvas.fit()
    (x0, x1), (y0, y1) = rig.ranges()
    centre = (math.floor((y0 + y1) / 2), math.floor((x0 + x1) / 2))
    assert send_key(canvas, Qt.Key.Key_Right, _SHIFT)  # no selection: the centre pixel
    assert clicks[-1] == centre == canvas.selected() == (1024, 1024)
    for key, expected in (
        (Qt.Key.Key_Right, (1024, 1025)),
        (Qt.Key.Key_Down, (1025, 1025)),
        (Qt.Key.Key_Left, (1025, 1024)),
        (Qt.Key.Key_Up, (1024, 1024)),
    ):
        assert send_key(canvas, key, _SHIFT)
        assert clicks[-1] == expected == canvas.selected()
    canvas.set_selected((0, 0))
    assert send_key(canvas, Qt.Key.Key_Up, _SHIFT)  # clamped at the image
    assert clicks[-1] == (0, 0)

    assert send_key(canvas, Qt.Key.Key_PageUp)
    assert send_key(canvas, Qt.Key.Key_PageDown)
    assert steps == [-1, 1]
    assert send_key(canvas, Qt.Key.Key_Return)
    assert send_key(canvas, Qt.Key.Key_Enter)
    assert shows == [None, None]
    assert send_key(canvas, Qt.Key.Key_Menu)
    assert send_key(canvas, Qt.Key.Key_F10, _SHIFT)
    assert len(menus) == 2
    assert send_key(canvas, Qt.Key.Key_Escape)  # clears the selection
    assert clicks[-1] is None
    assert canvas.selected() is None
    assert not send_key(canvas, Qt.Key.Key_Return)  # nothing selected: not taken
    assert not send_key(canvas, Qt.Key.Key_Escape)
    assert shows == [None, None]
    assert changes
    assert all(isinstance(c, ViewRect) for c in changes)


def test_shift_arrow_pans_to_keep_the_selected_pixel_in_view(rig: Rig, qtbot: Any) -> None:
    focus(rig, qtbot)
    show_rect(rig, 100, 200, 100, 200)
    (_x0, x1), (y0, _y1) = rig.ranges()
    edge = (math.floor(y0 + 1), math.floor(x1) - 1)
    rig.canvas.set_selected(edge)
    for _ in range(5):
        send_key(rig.canvas, Qt.Key.Key_Right, _SHIFT)
    _row, col = rig.canvas.selected() or (0, 0)
    (a0, a1), _ = rig.ranges()
    assert col == edge[1] + 5
    assert a0 <= col
    assert col + 1 <= a1 + 1e-9


def test_escape_ends_a_zoom_box_without_zooming(rig: Rig, qtbot: Any) -> None:
    focus(rig, qtbot)
    before = rig.ranges()
    send_drag(
        rig.canvas,
        rig.pos(200, 200),
        rig.pos(600, 900),
        modifiers=_SHIFT,
        before_release=lambda: send_key(rig.canvas, Qt.Key.Key_Escape),
    )
    assert rig.ranges() == before


def test_tab_leaves_the_canvas(rig: Rig, qtbot: Any) -> None:
    button = QPushButton("next", rig.host)
    layout = rig.host.layout()
    assert layout is not None
    layout.addWidget(button)
    qtbot.waitUntil(button.isVisible, timeout=5_000)
    focus(rig, qtbot)
    qtbot.keyClick(rig.canvas, Qt.Key.Key_Tab)
    qtbot.waitUntil(button.hasFocus, timeout=5_000)


IMAGE_KEYS = (
    "R", "Home", "1", "+", "=", "-", "Left", "Right", "Up", "Down",
    "Shift+Left", "Shift+Right", "Shift+Up", "Shift+Down", "PgUp", "PgDown", "Menu", "Shift+F10",
)  # fmt: skip
NOT_IMAGE_KEYS = (
    "Ctrl+1", "Ctrl+2", "Alt+3", "Ctrl+=", "Ctrl+-", "Ctrl+0", "Ctrl+C", "Ctrl+Left",
    "Alt+Left", "End", "A", "Ctrl+PgDown", "Shift+PgUp", "F6",
)  # fmt: skip


def test_shortcut_override_is_taken_for_the_image_keys_only(rig: Rig) -> None:
    for seq in IMAGE_KEYS:
        assert override_taken(rig.canvas, seq), seq
    for seq in NOT_IMAGE_KEYS:
        assert not override_taken(rig.canvas, seq), seq
    assert not override_taken(rig.canvas, "Return")
    assert not override_taken(rig.canvas, "Escape")
    rig.canvas.set_selected((5, 5))
    assert override_taken(rig.canvas, "Return")
    assert override_taken(rig.canvas, "Enter")
    assert override_taken(rig.canvas, "Escape")


def test_image_keys_win_over_window_shortcuts_while_other_actions_still_fire(
    rig: Rig, qtbot: Any
) -> None:
    """Window actions bound to image keys never fire while the canvas has the focus; the
    shared zoom actions and pane shortcuts (Ctrl+…) still do [M3:L4][SH1]."""
    bound = {
        "plot.reset_zoom": ("Ctrl+0",),
        "plot.zoom_in": ("Ctrl+=",),
        "view.pane_1": ("Ctrl+1",),
        "taken.r": ("R",),
        "taken.one": ("1",),
        "taken.left": ("Left",),
        "taken.shift_left": ("Shift+Left",),
        "taken.pgdown": ("PgDown",),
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
    focus(rig, qtbot)
    resets = recorder(rig.canvas.resetRequested)
    steps = recorder(rig.canvas.sliceStepRequested)
    clicks = recorder(rig.canvas.pixelClicked)
    for key, mods in (
        (Qt.Key.Key_R, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_1, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_Left, _SHIFT),
        (Qt.Key.Key_PageDown, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_Home, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_0, _CTRL),
        (Qt.Key.Key_Equal, _CTRL),
        (Qt.Key.Key_1, _CTRL),
    ):
        qtbot.keyClick(rig.canvas, key, mods)
    assert len(resets) == 2
    assert steps == [1]
    assert len(clicks) == 1
    assert fired == {
        "plot.reset_zoom": 1,
        "plot.zoom_in": 1,
        "view.pane_1": 1,
        "taken.r": 0,
        "taken.one": 0,
        "taken.left": 0,
        "taken.shift_left": 0,
        "taken.pgdown": 0,
        "taken.home": 0,
    }


# =============================================================================================
# zoom limits and actual pixels
# =============================================================================================
def test_zoom_stops_at_64_device_pixels_per_pixel_and_a_quarter_of_the_fit(rig: Rig) -> None:
    dev_w, dev_h = rig.device_size()
    for _ in range(40):
        rig.canvas.zoom(2.0)
    sx, sy = rig.spans()
    assert dev_w / sx == pytest.approx(MAX_DEVICE_PX_PER_PIXEL, rel=1e-6)
    assert dev_h / sy == pytest.approx(MAX_DEVICE_PX_PER_PIXEL, rel=1e-6)
    for _ in range(80):
        send_wheel(rig.canvas, rig.pos(1024, 1024), 120)
    assert rig.spans()[0] >= dev_w / MAX_DEVICE_PX_PER_PIXEL * (1 - 1e-6)
    rig.canvas.fit()
    fit_x, fit_y = rig.spans()
    for _ in range(40):
        rig.canvas.zoom(0.5)
    sx, sy = rig.spans()
    assert sx == pytest.approx(MIN_FIT_FRACTION * fit_x, rel=1e-6)
    assert sy == pytest.approx(MIN_FIT_FRACTION * fit_y, rel=1e-6)
    for _ in range(80):
        send_wheel(rig.canvas, rig.pos(1024, 1024), -120)
    assert rig.spans()[1] <= MIN_FIT_FRACTION * fit_y * (1 + 1e-6)
    with pytest.raises(ValueError, match="zoom factor"):
        rig.canvas.zoom(0.0)


def test_actual_pixels_is_reachable_on_a_small_image(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig(image=(64, 64))
    rig.canvas.actual_pixels()
    dev_w, dev_h = rig.device_size()
    sx, sy = rig.spans()
    assert sx == pytest.approx(dev_w)
    assert sy == pytest.approx(dev_h)
    rig.canvas.fit()
    sx, sy = rig.spans()  # 64 rows on about 760 pixels: below 64 device pixels per pixel
    assert dev_h / sy <= MAX_DEVICE_PX_PER_PIXEL + 1e-6


def test_device_target_is_the_view_box_times_the_dpr(rig: Rig) -> None:
    rows, cols = rig.canvas.device_target()
    rect = imagedriver.box_rect(rig.canvas)
    assert rig.canvas.devicePixelRatioF() == 1.0
    assert (rows, cols) == (round(rect.height()), round(rect.width()))
    assert type(rows) is int
    assert type(cols) is int


# =============================================================================================
# colour bar, selection marker, backdrop, theme, accessibility
# =============================================================================================
def test_the_color_bar_is_its_own_strip_with_the_image_lut(rig: Rig) -> None:
    canvas = rig.canvas
    canvas.set_overview(gray_layer((1024, 1024), kr=2, kc=2))
    scene_items = canvas.scene().items()
    assert not any(type(i).__name__ in ("ColorBarItem", "HistogramLUTItem") for i in scene_items)
    ramp = canvas._bar.ramp
    assert ramp.image.dtype == np.uint8
    assert ramp.image.shape == (256, 1)
    assert np.array_equal(ramp.image[:, 0], np.arange(256))
    assert canvas.colorbar_visible()
    for k, name in enumerate(("viridis", "magma", "diverging", "gray")):
        canvas.set_lut(colormaps.lut(name))
        canvas.set_overview(gray_layer((1024, 1024), kr=2, kc=2, seed=k))  # new contrast
        canvas.set_colorbar(True, (f"low {name}", f"high {name}"))
        for item in image_items(canvas):
            assert item.levels is None
            assert item.lut is colormaps.lut(name)
    assert canvas.colorbar_texts() == ("low gray", "high gray")
    ticks = canvas._bar.axis._tickLevels
    assert ticks == [[(1.0, "low gray"), (256.0, "high gray")]]
    assert canvas._bar.box.viewRange()[1] == [1.0, 256.0]  # the NaN slot is never shown
    layout = canvas.getPlotItem().layout
    count = layout.count()
    width = imagedriver.box_rect(rig.canvas).width()
    canvas.set_colorbar(False, ("a", "b"))
    settle(rig)
    assert not canvas.colorbar_visible()
    assert not canvas._bar.box.isVisible()
    assert layout.count() == count - 2
    hidden = imagedriver.box_rect(rig.canvas).width()
    assert hidden > width + 16  # the image takes the bar's room
    canvas.set_colorbar(True, ("a", "b"))
    settle(rig)
    assert canvas._bar.box.isVisible()
    assert layout.count() == count
    assert imagedriver.box_rect(rig.canvas).width() < hidden - 16
    with pytest.raises(ValueError, match="lookup table"):
        canvas.set_lut(np.zeros((255, 4), np.uint8))


def test_nan_pixels_show_the_background_or_the_backdrop_and_rgb_is_drawn_as_stored(
    make_rig: Callable[..., Rig],
) -> None:
    rig = make_rig(image=(64, 64))
    canvas = rig.canvas
    canvas.set_lut(colormaps.lut("viridis"))
    layer = gray_layer((64, 64))
    assert layer.index is not None
    layer.index[10, 20] = 0  # NAN_INDEX
    canvas.set_overview(layer)
    settle(rig)
    bg = canvas.backgroundBrush().color()
    background = (bg.red(), bg.green(), bg.blue())
    assert lit_rgb(canvas, 10, 20) == background
    assert lit_rgb(canvas, 10, 21) == expected_color(canvas.lut(), layer, 10, 21)
    skeleton = QColor(LIGHT.skeleton)
    canvas.set_backdrop(skeleton)
    assert lit_rgb(canvas, 10, 20) == (skeleton.red(), skeleton.green(), skeleton.blue())
    canvas.set_backdrop(None)
    values = np.random.default_rng(4).integers(0, 256, (64, 64, 4), dtype=np.uint8)
    values[..., 3] = 255
    values[5, 6, 3] = 0  # a transparent RGBA pixel
    canvas.set_overview(ImageLayer(values, None, 0, 0, 1, 1, 0, True))
    rgb = imagedriver.grab_rgb(canvas)
    for row, col in ((0, 0), (63, 63), (31, 17), (5, 7)):
        expected = tuple(int(v) for v in values[row, col, :3])
        assert lit_rgb(canvas, row, col, rgb=rgb) == expected, (row, col)
    assert lit_rgb(canvas, 5, 6, rgb=rgb) == background
    canvas.set_lut(colormaps.lut("magma"))  # an RGB layer ignores the lookup table
    assert lit_rgb(canvas, 0, 0) == tuple(int(v) for v in values[0, 0, :3])


def test_the_selected_pixel_is_outlined(rig: Rig) -> None:
    canvas = rig.canvas
    marker = canvas._marker
    assert not marker.isVisible()
    canvas.set_selected((np.int64(100), 200))  # type: ignore[arg-type]
    selected = canvas.selected()
    assert selected == (100, 200)
    assert type(selected[0]) is int
    assert marker.isVisible()
    assert marker.pos() == QPointF(200.5, 100.5)
    assert marker.boundingRect().width() >= MARKER_MIN_PX
    show_rect(rig, 90, 110, 190, 210)  # 20 rows: about 38 pixels per data pixel
    sx, sy = rig.scales()
    assert marker.isVisible()
    assert marker._hw == pytest.approx(sx / 2)
    assert marker._hh == pytest.approx(sy / 2)
    show_rect(rig, 1500, 1600, 1500, 1600)  # the pixel is out of view
    assert not marker.isVisible()
    canvas.set_selected(None)
    canvas.fit()
    assert not marker.isVisible()
    canvas.set_selected((10, 10))
    canvas.set_image_size(5, 5)  # outside the new image: cleared
    assert canvas.selected() is None


def test_the_backdrop_fills_only_the_image_near_the_view(make_rig: Callable[..., Rig]) -> None:
    rig = make_rig(image=GRID, square=False)
    canvas = rig.canvas
    backdrop = canvas._backdrop
    assert not backdrop.isVisible()
    canvas.set_backdrop(QColor(LIGHT.skeleton))
    assert backdrop.isVisible()
    assert backdrop.brush().color() == QColor(LIGHT.skeleton)
    assert backdrop.rect() == QRectF(0, 0, GRID[1], GRID[0])
    show_rect(rig, GRID[0] - 64, GRID[0], 0, 100)
    rect = backdrop.rect()
    assert rect.bottom() == GRID[0]
    assert rect.height() <= 2 * 64 + 1e-6
    canvas.set_backdrop(None)
    assert not backdrop.isVisible()


def test_a_theme_switch_reapplies_every_colour(rig: Rig) -> None:
    canvas = rig.canvas
    canvas.set_selected((5, 5))
    canvas.apply_theme(DARK_THEME)
    assert canvas.backgroundBrush().color() == DARK_THEME.background
    left = canvas.getPlotItem().getAxis("left")
    assert left.pen().color() == DARK_THEME.axis
    assert canvas._bar.axis.textPen().color() == DARK_THEME.tick_text
    assert canvas._marker._color == DARK_THEME.focus_ring
    assert canvas._marker._halo == DARK_THEME.background
    canvas.grab()


def test_accessible_names_and_description(rig: Rig) -> None:
    canvas = rig.canvas
    assert canvas.objectName() == "imageCanvas"
    canvas.set_dataset("gray")
    assert canvas.accessibleName() == "Image of gray"
    canvas.set_description("512 × 512 pixels; Gray; contrast 0 to 255; complete")
    assert canvas.accessibleDescription().startswith("512 × 512 pixels")
    canvas.set_dataset("")
    assert canvas.accessibleName() == "Image"
    assert canvas.focusPolicy() == Qt.FocusPolicy.StrongFocus


# =============================================================================================
# lifetime, paint trace, export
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


def everything(rig: Rig) -> None:
    canvas = rig.canvas
    canvas.set_lut(colormaps.lut("magma"))
    canvas.set_overview(gray_layer((1024, 1024), kr=2, kc=2))
    canvas.set_detail(gray_layer((100, 100), r0=10, c0=10))
    canvas.set_colorbar(True, ("0", "1"))
    canvas.set_backdrop(QColor("gray"))
    canvas.set_selected((5, 5))
    canvas.grab()
    send_hover(canvas, [rig.pos(50, 50)])
    send_wheel(canvas, rig.pos(50, 50), 240)
    canvas.set_colorbar(False, ("0", "1"))
    canvas.set_detail(None)
    canvas.set_overview(ImageLayer(np.zeros((64, 64, 3), np.uint8), None, 0, 0, 32, 32, 0, True))
    canvas.grab()
    render_png(canvas)


def test_close_and_deleting_the_host_leave_no_qobject_in_cycles(qtbot: Any) -> None:
    rig = build_rig(lambda c: qtbot.waitUntil(c, timeout=10_000))
    with plot_events():
        rig.host.show()
        qtbot.waitExposed(rig.host)
        rig.canvas.set_image_size(2048, 2048)
        settle(rig)
        everything(rig)
        gc.collect()
        assert rig.canvas.close() is True
        assert live_garbage_qobjects() == []
        rig.host.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        del rig
        assert live_garbage_qobjects() == []


def test_frames_are_traced_and_render_png_is_twice_the_size(rig: Rig, qtbot: Any) -> None:
    canvas = rig.canvas
    canvas.set_overview(gray_layer((1024, 1024), kr=2, kc=2))
    canvas.set_selected((5, 5))
    focus(rig, qtbot)
    before = time.perf_counter_ns()
    canvas.viewport().update()
    qtbot.waitUntil(
        lambda: any(p == TRACE_PART and s > before for p, s, _ in rig.trace.entries()),
        timeout=5_000,
    )
    image = render_png(canvas)
    vp = canvas.viewport()
    assert (image.width(), image.height()) == (2 * vp.width(), 2 * vp.height())
    assert image.devicePixelRatio() == 2.0
    assert any(p == TRACE_EXPORT for p, _, _ in rig.trace.entries())
    assert canvas._marker.isVisible()  # restored after the export
    canvas.set_paint_trace(None)
    assert canvas.paint_trace is None


# =============================================================================================
# frames (8.4): medians asserted (ui_limit), maxima reported
# =============================================================================================
def frame_rig_layers(rig: Rig) -> None:
    """An overview of 2**21 pixels and a 1:1 detail covering the view at device resolution."""
    canvas = rig.canvas
    canvas.set_lut(colormaps.lut("viridis"))
    canvas.set_image_size(2896, 2896)
    settle(rig)
    canvas.set_overview(gray_layer((1448, 1448), kr=2, kc=2))
    canvas.actual_pixels()
    settle(rig)
    (x0, x1), (y0, y1) = rig.ranges()
    r0, c0 = max(0, math.floor(y0)), max(0, math.floor(x0))
    r1, c1 = min(2896, math.ceil(y1)), min(2896, math.ceil(x1))
    canvas.set_detail(gray_layer((r1 - r0, c1 - c0), r0=r0, c0=c0, seed=5))


def next_frame(rig: Rig, after_ns: int) -> float:
    found: list[float] = []

    def painted() -> bool:
        for part, started, ms in rig.trace.entries():
            if part == TRACE_PART and started > after_ns:
                found.append(ms)
                return True
        return False

    rig.wait(painted)
    return found[0]


def frame_times(rig: Rig, count: int = FRAMES) -> list[float]:
    rig.canvas.viewport().update()
    next_frame(rig, 0)
    out = []
    for _ in range(count):
        before = time.perf_counter_ns()
        rig.canvas.viewport().update()
        out.append(next_frame(rig, before))
    return out


def colormap_changes(rig: Rig, count: int = FRAMES) -> list[float]:
    """``set_lut`` of the next colormap until its frame is painted, in ms."""
    names = ("viridis", "magma", "gray", "diverging")
    out = []
    for k in range(count):
        table = colormaps.lut(names[k % 4])
        before = time.perf_counter_ns()
        rig.canvas.set_lut(table)
        rig.canvas.viewport().update()
        ms = next_frame(rig, before)
        last = rig.trace.entries()[-1]
        out.append((last[1] - before) / 1e6 + ms)
    return out


def report(record: Callable[[str, object], None] | None, name: str, values: list[float]) -> str:
    text = f"{name}: median {statistics.median(values):.2f} ms, max {max(values):.2f} ms"
    if record is not None:
        record(name, text)
    sys.stderr.write(text + "\n")
    return text


class gc_frozen:  # noqa: N801  (a context manager used like a function)
    def __enter__(self) -> None:
        gc.collect()
        gc.freeze()

    def __exit__(self, *_exc: object) -> None:
        gc.unfreeze()


def test_canvas_frames_at_dpr1(make_rig: Callable[..., Rig], record_property: Any) -> None:
    rig = make_rig()
    frame_rig_layers(rig)
    with gc_frozen():
        frames = frame_times(rig)
        changes = colormap_changes(rig)
    report(record_property, "image canvas frame 1200 × 800, DPR 1", frames)
    report(record_property, "colormap change → painted 1200 × 800, DPR 1", changes)
    assert statistics.median(frames) <= ui_limit(16)
    assert statistics.median(changes) <= ui_limit(16)


@pytest.fixture(scope="module")
def dpr2(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return run_child("dpr2", tmp_path_factory.mktemp("image_dpr2"))


def run_child(case: str, tmp: Path) -> dict[str, Any]:
    done = subprocess.run(
        [sys.executable, "-m", "tests.ui.test_image_canvas", "--child", case],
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


def test_device_target_at_dpr2(dpr2: dict[str, Any]) -> None:
    assert dpr2["dpr"] == 2.0
    w, h = dpr2["view_box"]
    assert dpr2["target"] == [round(2 * h), round(2 * w)]
    assert dpr2["actual_spans"] == pytest.approx([2 * w, 2 * h])


def test_canvas_frames_at_dpr2(dpr2: dict[str, Any], record_property: Any) -> None:
    frames, changes, large = dpr2["frames"], dpr2["changes"], dpr2["frames_large"]
    report(record_property, "image canvas frame 1200 × 800, DPR 2", frames)
    report(record_property, "colormap change → painted 1200 × 800, DPR 2", changes)
    report(record_property, "image canvas frame 2560 × 1440, DPR 2 (reported)", large)
    assert statistics.median(frames) <= ui_limit(16)
    assert statistics.median(changes) <= ui_limit(16)


# =============================================================================================
# child processes (DPR 2, rule 18)
# =============================================================================================
def loop_wait(owner: QObject, condition: Callable[[], bool], timeout_ms: int = 20_000) -> None:
    """Run the event loop until ``condition()`` (a child process has no qtbot)."""
    loop = QEventLoop()
    timer = QTimer(owner)
    timer.setInterval(1)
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
    if not condition():
        loop.exec()
    timer.stop()
    stop.stop()
    timer.deleteLater()
    stop.deleteLater()
    if not condition():
        raise TimeoutError("the canvas did not paint in time")


def child_rig(size: tuple[int, int]) -> Rig:
    holder: list[Rig] = []
    rig = build_rig(lambda c: loop_wait(holder[0].host, c), size=size)
    holder.append(rig)
    pg.setConfigOptions(mouseRateLimit=0)
    rig.host.show()
    rig.canvas.set_image_size(2048, 2048)
    settle(rig)
    return rig


def free(rig: Rig) -> None:
    rig.host.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def dpr2_child() -> dict[str, Any]:
    out: dict[str, Any] = {}
    rig = child_rig(VIEW_SIZE)
    rect = imagedriver.box_rect(rig.canvas)
    out["dpr"] = float(rig.canvas.devicePixelRatioF())
    out["view_box"] = [rect.width(), rect.height()]
    out["target"] = list(rig.canvas.device_target())
    rig.canvas.actual_pixels()
    out["actual_spans"] = list(rig.spans())
    frame_rig_layers(rig)
    with gc_frozen():
        out["frames"] = frame_times(rig)
        out["changes"] = colormap_changes(rig)
    free(rig)
    large = child_rig((2560, 1440))
    frame_rig_layers(large)
    with gc_frozen():
        out["frames_large"] = frame_times(large)
    free(large)
    return out


CHILD_CASES: dict[str, Callable[[], dict[str, Any]]] = {"dpr2": dpr2_child}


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

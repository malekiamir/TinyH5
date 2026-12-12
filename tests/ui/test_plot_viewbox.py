"""``TinyViewBox`` on a bare ``PlotWidget``, and the ``plotdriver`` helpers (contract 4.4.5,
6.3, 8.2) [PL14][PL18][TS9][TS10].

* Wheel: one notch scales both spans by ``1.02 ** -15`` = 0.743 about the pointer; over an axis
  it zooms that axis only; the right-axis view's Y follows the plot-area wheel.
* Drag pans (the data under the pointer follows it); Shift+drag zooms to the box exactly; a
  tiny box, a cancelled box and a right-button drag change nothing; no item is left behind.
* No menu, no name, no keys, explicit ranges.
* ``rangeChangedByUser`` once per wheel event, pan move and box zoom.
* The driver: explicit events (with and without pyqtgraph's mouse rate limit), the PL19
  double-click sequence, ``curve_data``, ``view_range``, ``wait_refined``, and the lit-pixel
  helpers of the rendered M4 check, at DPR 1 here and at DPR 2 in a child process
  (``QT_SCALE_FACTOR=2``, rule 18): pixel-aligned M4 on device-pixel edges against drawing
  every point, with a half-column-offset grid and (DPR 2) logical-pixel buckets as negative
  controls [CS1].

The DPR-2 cases run as ``python -m tests.ui.test_plot_viewbox --child raster`` (or
``interaction``: one wheel notch and a box zoom at DPR 2) in a child process.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
import pytest
import shiboken6
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from tests.core import oracles
from tests.ui import plotdriver
from tests.ui.plotdriver import (
    axis_pos,
    curve_data,
    differing_share,
    lit_pixels,
    plot_events,
    render_full,
    send_click,
    send_double_click,
    send_drag,
    send_wheel,
    view_range,
)
from tinyh5.ui.plot.runtime import PG_CONFIG
from tinyh5.ui.plot.viewbox import (
    BOX_FILL_ALPHA,
    MIN_BOX_PX,
    MIN_SPAN_ABS,
    MIN_SPAN_ULPS,
    TinyViewBox,
    min_span,
    scene_to_view,
)

pytestmark = pytest.mark.gui

NOTCH = 1.02**-15  # one 120-unit wheel notch [TS9]
X_RANGE = (0.0, 1000.0)
Y_RANGE = (-10.0, 10.0)
RIGHT_Y = (0.0, 1.0e6)
REL = 1e-12


@dataclass
class Plot:
    host: QWidget
    pw: Any  # pg.PlotWidget
    vb: TinyViewBox
    right: TinyViewBox | None
    emitted: list[Any]

    def scene_of(self, pos: QPointF) -> QPointF:
        """The scene position Qt gives a mouse or wheel event at viewport ``pos``."""
        return QPointF(self.pw.mapToScene(pos.toPoint()))

    def data_at(self, pos: QPointF, box: Any = None) -> QPointF:
        return QPointF((box or self.vb).mapSceneToView(self.scene_of(pos)))

    def centre(self) -> QPointF:
        return plotdriver.viewport_pos(self.pw, 400.0, 2.5)


def build_plot(*, with_right: bool = False, size: tuple[int, int] = (800, 600)) -> Plot:
    """A host widget holding a ``PlotWidget`` whose view box is a ``TinyViewBox`` (and, with
    ``with_right``, a right-axis ``TinyViewBox`` set up as ``PlotView`` will: in the scene,
    linked to the right axis, its geometry following every geometry change of the main view
    box, a move without a resize too)."""
    host = QWidget()
    plotdriver.ensure_ready(host)
    vb = TinyViewBox()
    pw = pg.PlotWidget(viewBox=vb, enableMenu=False, background="w")
    QVBoxLayout(host).addWidget(pw)
    pi = pw.getPlotItem()
    pi.hideButtons()
    right = None
    if with_right:
        right = TinyViewBox()
        pi.showAxis("right")
        pi.scene().addItem(right)
        pi.getAxis("right").linkToView(right)

        def sync() -> None:
            if shiboken6.isValid(right):  # a test may delete it
                right.setGeometry(vb.sceneBoundingRect())

        vb.geometryChanged.connect(sync)
        sync()
        vb.link_right(right)
    host.resize(*size)
    emitted: list[Any] = []
    vb.rangeChangedByUser.connect(emitted.append)
    return Plot(host, pw, vb, right, emitted)


def set_ranges(plot: Plot) -> None:
    plot.vb.setRange(xRange=X_RANGE, yRange=Y_RANGE, padding=0)
    if plot.right is not None:
        plot.right.setRange(yRange=RIGHT_Y, padding=0)


@pytest.fixture
def make_plot(qtbot: Any) -> Iterator[Any]:
    """``make_plot(with_right=False)``: a shown plot, its ranges set, inside ``plot_events()``
    (entered after the runtime applied ``PG_CONFIG``)."""
    with contextlib.ExitStack() as stack:

        def make(**kwargs: Any) -> Plot:
            plot = build_plot(**kwargs)
            qtbot.addWidget(plot.host)  # the host, never the PlotWidget [PL27]
            stack.enter_context(plot_events())
            plot.host.show()
            qtbot.waitExposed(plot.host)
            set_ranges(plot)
            last: list[Any] = [None]

            def settled() -> bool:
                """Painted, and the view box no longer moves: axes size themselves to their
                tick labels after the first paints, which would shift the mapping mid-test."""
                plot.pw.grab()
                rect = plot.vb.sceneBoundingRect()
                same = rect == last[0]
                last[0] = rect
                return same and rect.width() > 100

            qtbot.waitUntil(settled, timeout=5_000)
            set_ranges(plot)
            plot.emitted.clear()
            return plot

        yield make


@pytest.fixture
def plot(make_plot: Any) -> Plot:
    return make_plot()


@pytest.fixture
def plot2(make_plot: Any) -> Plot:
    return make_plot(with_right=True)


def right_of(plot: Plot) -> TinyViewBox:
    """The plot's right-axis view (``make_plot(with_right=True)``)."""
    assert plot.right is not None
    return plot.right


def spans(box: Any) -> tuple[float, float]:
    (x0, x1), (y0, y1) = box.viewRange()
    return x1 - x0, y1 - y0


# ============================================================================== basics
def test_no_menu_no_name_and_ranges_only_set_explicitly(plot: Plot) -> None:
    vb = plot.vb
    assert vb.menu is None
    assert not vb.menuEnabled()
    assert vb.getContextMenus(None) == []
    assert vb.name is None
    assert vb not in pg.ViewBox.NamedViews.values()
    assert vb.autoRangeEnabled() == [False, False]
    far = pg.PlotCurveItem(x=np.array([-1e9, 1e9]), y=np.array([-1e12, 1e12]))
    vb.addItem(far)
    assert view_range(plot.pw) == (X_RANGE, Y_RANGE)
    vb.removeItem(far)


def test_keys_are_left_to_the_plot_view(plot: Plot) -> None:
    """pyqtgraph's view box zooms through its history on -, +, = and Backspace and accepts
    every key; TinyViewBox ignores them all (the view's key map, 6.2)."""
    for key, text in (
        (Qt.Key.Key_Minus, "-"),
        (Qt.Key.Key_Plus, "+"),
        (Qt.Key.Key_Equal, "="),
        (Qt.Key.Key_Backspace, "\b"),
        (Qt.Key.Key_R, "r"),
    ):
        ev = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text)
        ev.accept()
        plot.vb.keyPressEvent(ev)
        assert not ev.isAccepted(), text
    assert view_range(plot.pw) == (X_RANGE, Y_RANGE)


def test_box_colour_follows_a_token(plot: Plot) -> None:
    token = QColor("#2f6bdb")
    plot.vb.set_box_color(token)
    box = plot.vb.rbScaleBox
    assert box.pen().color() == token
    assert box.pen().isCosmetic()
    assert box.pen().width() == 1
    assert box.brush().color().rgb() == token.rgb()
    assert box.brush().color().alpha() == BOX_FILL_ALPHA


# ============================================================================== wheel
@pytest.mark.parametrize("pointer", [(400.0, 2.5), (100.0, -8.0), (950.0, 9.0)])
def test_one_notch_scales_both_spans_by_0743_about_the_pointer(
    plot: Plot, pointer: tuple[float, float]
) -> None:
    pos = QPointF(plotdriver.viewport_pos(plot.pw, *pointer).toPoint())
    under = plot.data_at(pos)
    sx, sy = spans(plot.vb)
    assert send_wheel(plot.pw, pos, 120)
    nx, ny = spans(plot.vb)
    assert nx / sx == pytest.approx(NOTCH, rel=REL)
    assert ny / sy == pytest.approx(NOTCH, rel=REL)
    after = plot.data_at(pos)
    assert after.x() == pytest.approx(under.x(), abs=1e-9 * sx)
    assert after.y() == pytest.approx(under.y(), abs=1e-9 * sy)
    assert plot.emitted == [view_range(plot.pw)]
    send_wheel(plot.pw, pos, -120)  # one notch back
    bx, by = spans(plot.vb)
    assert bx == pytest.approx(sx, rel=REL)
    assert by == pytest.approx(sy, rel=REL)
    assert len(plot.emitted) == 2


def test_ten_notches_zoom_about_twenty_times(plot: Plot) -> None:
    """The memory session's "zoom 20×": 0.743 ** 10 = 1 / 19.6 [TS9]."""
    pos = plot.centre()
    sx, _ = spans(plot.vb)
    for _ in range(10):
        send_wheel(plot.pw, pos, 120)
    nx, _ = spans(plot.vb)
    assert sx / nx == pytest.approx(1.02**150, rel=1e-9)
    assert 19.0 < sx / nx < 20.0
    assert len(plot.emitted) == 10


@pytest.mark.parametrize(("axis", "zoomed"), [("left", 1), ("bottom", 0)])
def test_wheel_over_an_axis_zooms_that_axis_only(plot: Plot, axis: str, zoomed: int) -> None:
    before = plot.vb.viewRange()
    sx, sy = spans(plot.vb)
    send_wheel(plot.pw, axis_pos(plot.pw, axis), 120)
    after = plot.vb.viewRange()
    nx, ny = spans(plot.vb)
    other = 1 - zoomed
    assert after[other] == before[other]
    assert (nx / sx, ny / sy)[zoomed] == pytest.approx(NOTCH, rel=REL)
    assert len(plot.emitted) == 1


def test_a_zero_wheel_changes_nothing(plot: Plot) -> None:
    send_wheel(plot.pw, plot.centre(), 0)
    assert view_range(plot.pw) == (X_RANGE, Y_RANGE)
    assert plot.emitted == []


def test_wheel_with_the_mouse_disabled_is_left_alone(plot: Plot) -> None:
    plot.vb.setMouseEnabled(x=False, y=False)
    send_wheel(plot.pw, plot.centre(), 120)
    assert view_range(plot.pw) == (X_RANGE, Y_RANGE)
    assert plot.emitted == []


# ============================================================================== drag
def test_drag_pans_and_reports_every_move(plot: Plot) -> None:
    a = QPointF(plot.centre().toPoint())
    b = a + QPointF(100.0, 60.0)
    under = plot.data_at(a)
    send_drag(plot.pw, a, b, steps=10)
    after = plot.data_at(b)  # the data that was under the pointer followed it
    sx, sy = spans(plot.vb)
    assert after.x() == pytest.approx(under.x(), abs=1e-9 * sx)
    assert after.y() == pytest.approx(under.y(), abs=1e-9 * sy)
    assert (sx, sy) == pytest.approx((X_RANGE[1] - X_RANGE[0], Y_RANGE[1] - Y_RANGE[0]))
    assert len(plot.emitted) == 10  # each move panned; the release adds no movement
    assert plot.emitted[-1] == view_range(plot.pw)


def test_drag_with_pyqtgraphs_rate_limit_waits_between_moves(plot: Plot, qtbot: Any) -> None:
    """Outside ``plot_events()`` pyqtgraph drops moves closer than 1000/60 ms [TS10]: the
    driver waits ``move_interval_ms()`` (18 ms at PG_CONFIG's 60) with qtbot."""
    pg.setConfigOptions(mouseRateLimit=PG_CONFIG["mouseRateLimit"])
    assert plotdriver.move_interval_ms() == 18
    a = QPointF(plot.centre().toPoint())
    b = a + QPointF(80.0, 0.0)
    under = plot.data_at(a)
    with pytest.raises(ValueError, match="rate limit"):
        send_drag(plot.pw, a, b, steps=4)
    send_click(plot.pw, a)  # ends the press the refused drag left
    send_drag(plot.pw, a, b, steps=4, qtbot=qtbot)
    assert plot.data_at(b).x() == pytest.approx(under.x(), abs=1e-9 * spans(plot.vb)[0])


def test_move_interval_follows_the_rate_limit() -> None:
    with plot_events():
        assert plotdriver.move_interval_ms() == 0
        pg.setConfigOptions(mouseRateLimit=100)
        assert plotdriver.move_interval_ms() == plotdriver.MIN_MOVE_INTERVAL_MS
        pg.setConfigOptions(mouseRateLimit=60)
        assert plotdriver.move_interval_ms() == 18


def test_shift_drag_zooms_to_the_box_exactly(plot: Plot) -> None:
    group = plot.vb.childGroup
    children = len(group.childItems())
    for k in range(3):
        a = QPointF(plot.centre().toPoint()) - QPointF(120.0 - 10 * k, 90.0)
        b = a + QPointF(200.0, 150.0)
        p, q = plot.data_at(a), plot.data_at(b)
        seen: list[bool] = []
        drawn: list[Any] = []
        plot.emitted.clear()

        def record(seen: list[bool] = seen, drawn: list[Any] = drawn) -> None:
            seen.append(plot.vb.box_dragging)
            box = plot.vb.rbScaleBox
            drawn.append(box.isVisible())
            drawn.append(box.mapRectToScene(box.rect()))

        send_drag(plot.pw, a, b, modifiers=Qt.KeyboardModifier.ShiftModifier, before_release=record)
        assert seen == [True]
        assert drawn[0] is True  # the box is drawn over the dragged rectangle
        want = QRectF(plot.scene_of(a), plot.scene_of(b)).normalized()
        got = drawn[1]
        for side in ("left", "right", "top", "bottom"):
            assert getattr(got, side)() == pytest.approx(getattr(want, side)(), abs=1e-6), side
        assert not plot.vb.box_dragging
        assert not plot.vb.rbScaleBox.isVisible()
        (x0, x1), (y0, y1) = view_range(plot.pw)
        assert (x0, x1) == pytest.approx(sorted((p.x(), q.x())), rel=REL)
        assert (y0, y1) == pytest.approx(sorted((p.y(), q.y())), rel=REL)
        assert len(plot.emitted) == 1
    assert len(group.childItems()) == children + 1  # pyqtgraph's one scale-box item, reused
    assert plot.vb.axHistory == []


def test_a_tiny_box_zooms_nothing(plot: Plot) -> None:
    a = QPointF(plot.centre().toPoint())
    b = a + QPointF(200.0, MIN_BOX_PX - 1.0)
    send_drag(plot.pw, a, b, modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert view_range(plot.pw) == (X_RANGE, Y_RANGE)
    assert plot.emitted == []


def test_escape_ends_a_box_drag_without_zooming(plot: Plot) -> None:
    assert not plot.vb.cancel_box_drag()  # nothing to cancel
    a = QPointF(plot.centre().toPoint())
    b = a + QPointF(150.0, 120.0)
    cancelled: list[bool] = []
    send_drag(
        plot.pw,
        a,
        b,
        modifiers=Qt.KeyboardModifier.ShiftModifier,
        before_release=lambda: cancelled.append(plot.vb.cancel_box_drag()),
    )
    assert cancelled == [True]
    assert not plot.vb.rbScaleBox.isVisible()
    assert view_range(plot.pw) == (X_RANGE, Y_RANGE)
    assert plot.emitted == []
    send_drag(plot.pw, a, b)  # the next drag pans again
    assert len(plot.emitted) == 10


def test_right_button_drag_changes_nothing(plot: Plot) -> None:
    a = QPointF(plot.centre().toPoint())
    send_drag(plot.pw, a, a + QPointF(120.0, -80.0), button=Qt.MouseButton.RightButton)
    assert view_range(plot.pw) == (X_RANGE, Y_RANGE)
    assert plot.emitted == []


def test_axis_drag_pans_that_axis_only(plot: Plot) -> None:
    a = axis_pos(plot.pw, "left")
    send_drag(plot.pw, a, a + QPointF(0.0, 80.0))
    (x0, x1), (y0, y1) = view_range(plot.pw)
    assert (x0, x1) == X_RANGE
    assert (y0, y1) != Y_RANGE
    assert y1 - y0 == pytest.approx(Y_RANGE[1] - Y_RANGE[0], rel=REL)


# ============================================================================== right axis
def test_right_view_follows_x_and_the_plot_area_wheel(plot2: Plot) -> None:
    right = right_of(plot2)
    assert right.left_view() is plot2.vb
    assert id(plot2.vb.right_view()) == id(right)
    pos = QPointF(plot2.centre().toPoint())
    under_right = plot2.data_at(pos, right)
    _, rsy = spans(right)
    send_wheel(plot2.pw, pos, 120)
    assert right.viewRange()[0] == pytest.approx(plot2.vb.viewRange()[0], rel=REL)  # linked
    assert spans(right)[1] / rsy == pytest.approx(NOTCH, rel=REL)
    assert plot2.data_at(pos, right).y() == pytest.approx(under_right.y(), abs=1e-9 * rsy)
    assert len(plot2.emitted) == 1


def test_the_plot_views_right_view_follows_a_move_of_the_main_view(qtbot: Any) -> None:
    """``PlotView``: when the left axis narrows by what the right axis widens, the main view
    box moves without a resize, and the right view moves with it, so X stays linked: pyqtgraph
    lines linked views up by their left edges on screen, and a right view left 12 px behind
    shifted its X by 12 px (Windows' tick-label widths did that in CI)."""
    from tinyh5.services.plot_axes import ROW_AXIS, AxisSpec
    from tinyh5.ui.grid.controller import PaintTrace
    from tinyh5.ui.plot.model import SeriesStyle
    from tinyh5.ui.plot.theme import PlotTheme
    from tinyh5.ui.plot.view import PlotView
    from tinyh5.ui.theme.tokens import LIGHT

    host = QWidget()
    plotdriver.ensure_ready(host)
    view = PlotView(PlotTheme.from_tokens(LIGHT, dark=False), PaintTrace(), host)
    QVBoxLayout(host).addWidget(view)
    host.resize(800, 600)
    qtbot.addWidget(host)  # the host, never the PlotWidget [PL27]
    view.set_series(
        [SeriesStyle("left", 0, True, False, "line"), SeriesStyle("right", 1, True, True, "line")]
    )
    view.set_axes(ROW_AXIS, AxisSpec("number", ""), AxisSpec("number", ""))
    host.show()
    qtbot.waitExposed(host)
    vb = view.getPlotItem().getViewBox()
    right = view._right_vb
    assert right is not None
    left_axis, right_axis = view.getPlotItem().getAxis("left"), view.getPlotItem().getAxis("right")
    last: list[Any] = [None]

    def settled() -> bool:
        view.grab()
        rect = vb.sceneBoundingRect()
        same = rect == last[0]
        last[0] = rect
        return same and rect.width() > 100

    qtbot.waitUntil(settled, timeout=5_000)
    before = QRectF(vb.geometry())
    left_axis.setWidth(left_axis.width() - 12)
    right_axis.setWidth(right_axis.width() + 12)

    def moved() -> bool:
        view.grab()
        return vb.geometry() != before

    qtbot.waitUntil(moved, timeout=5_000)
    after = vb.geometry()
    assert (after.x(), after.size()) == (before.x() - 12, before.size())  # moved, not resized
    # where PlotView puts its right view: the main view's box (its geometry in the scene, not
    # its bounding rect, half a pixel larger)
    assert right.sceneBoundingRect() == vb.sceneBoundingRect()
    view.set_ranges(X_RANGE, Y_RANGE, RIGHT_Y)
    assert right.viewRange()[0][0] == vb.viewRange()[0][0] == X_RANGE[0]
    send_wheel(view, QPointF(plotdriver.viewport_pos(view, 400.0, 2.5).toPoint()), 120)
    assert spans(vb)[0] == pytest.approx((X_RANGE[1] - X_RANGE[0]) * NOTCH, rel=REL)
    assert right.viewRange()[0][0] == pytest.approx(vb.viewRange()[0][0], rel=REL)  # linked


def test_right_axis_wheel_zooms_the_right_view_only(plot2: Plot) -> None:
    right = right_of(plot2)
    main_before = plot2.vb.viewRange()
    _, rsy = spans(right)
    send_wheel(plot2.pw, axis_pos(plot2.pw, "right"), 120)
    assert plot2.vb.viewRange() == main_before
    assert spans(right)[1] / rsy == pytest.approx(NOTCH, rel=REL)
    assert plot2.emitted == []


def test_right_view_pans_and_box_zooms_with_the_main_view(plot2: Plot) -> None:
    right = right_of(plot2)
    a = QPointF(plot2.centre().toPoint())
    b = a + QPointF(-90.0, 70.0)
    under = plot2.data_at(a, right)
    send_drag(plot2.pw, a, b)
    assert plot2.data_at(b, right).y() == pytest.approx(under.y(), abs=1e-9 * spans(right)[1])
    c = a - QPointF(100.0, 60.0)
    d = c + QPointF(180.0, 140.0)
    rc, rd = plot2.data_at(c, right), plot2.data_at(d, right)
    send_drag(plot2.pw, c, d, modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert tuple(right.viewRange()[1]) == pytest.approx(sorted((rc.y(), rd.y())), rel=REL)
    assert right.viewRange()[0] == pytest.approx(plot2.vb.viewRange()[0], rel=REL)  # linked


def test_plot_area_events_reaching_the_right_view_act_on_both(plot2: Plot) -> None:
    """A right view stacked above the main one hands plot-area wheels and drags over."""
    right = right_of(plot2)
    right.setZValue(1e6)
    pos = QPointF(plot2.centre().toPoint())
    sx, sy = spans(plot2.vb)
    _, rsy = spans(right)
    send_wheel(plot2.pw, pos, 120)
    assert spans(plot2.vb) == pytest.approx((sx * NOTCH, sy * NOTCH), rel=REL)
    assert spans(right)[1] == pytest.approx(rsy * NOTCH, rel=REL)
    assert len(plot2.emitted) == 1
    under = plot2.data_at(pos)
    send_drag(plot2.pw, pos, pos + QPointF(50.0, 50.0))
    assert plot2.data_at(pos + QPointF(50.0, 50.0)).x() == pytest.approx(under.x(), rel=1e-9)


def test_a_box_drawn_over_the_right_view_is_cancelled_through_either_view(plot2: Plot) -> None:
    right = right_of(plot2)
    right.setZValue(1e6)  # plot-area events reach the right view first
    a = QPointF(plot2.centre().toPoint())
    b = a + QPointF(150.0, 100.0)
    states: list[tuple[bool, bool, bool]] = []

    def cancel() -> None:
        states.append((plot2.vb.box_dragging, right.box_dragging, right.cancel_box_drag()))

    send_drag(plot2.pw, a, b, modifiers=Qt.KeyboardModifier.ShiftModifier, before_release=cancel)
    assert states == [(True, True, True)]
    assert not plot2.vb.box_dragging
    assert view_range(plot2.pw) == (X_RANGE, Y_RANGE)
    assert tuple(right.viewRange()[1]) == RIGHT_Y


def test_unlinking_and_relinking_the_right_view(plot2: Plot, qtbot: Any) -> None:
    right = right_of(plot2)
    with pytest.raises(ValueError, match="own right-axis view"):
        plot2.vb.link_right(plot2.vb)
    plot2.vb.link_right(None)
    assert plot2.vb.right_view() is None
    assert right.left_view() is None
    before = right.viewRange()
    send_wheel(plot2.pw, plot2.centre(), 120)
    assert right.viewRange() == before  # neither X nor Y follows any more
    other = TinyViewBox()
    plot2.pw.getPlotItem().scene().addItem(other)  # the scene owns it (deleted with the host)
    plot2.vb.link_right(right)
    plot2.vb.link_right(other)  # replaces the first: it is unlinked
    assert right.left_view() is None
    assert other.left_view() is plot2.vb
    plot2.vb.link_right(None)
    assert other.left_view() is None


def test_a_deleted_right_view_is_forgotten(plot2: Plot) -> None:
    """A right view the plot deleted (its last right-axis series removed) no longer takes
    part: the wheel zooms the main view alone and nothing is logged."""
    right = right_of(plot2)
    plot2.pw.getPlotItem().scene().removeItem(right)
    shiboken6.delete(right)
    assert plot2.vb.right_view() is None
    sx, sy = spans(plot2.vb)
    send_wheel(plot2.pw, plot2.centre(), 120)
    assert spans(plot2.vb) == pytest.approx((sx * NOTCH, sy * NOTCH), rel=REL)
    a = QPointF(plot2.centre().toPoint())
    send_drag(plot2.pw, a, a + QPointF(40.0, 30.0))
    send_drag(plot2.pw, a, a + QPointF(90.0, 60.0), modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert len(plot2.emitted) == 1 + 10 + 1
    plot2.vb.link_right(None)  # unlinking a deleted view is a no-op


# ============================================================================== extremes
def test_zooming_out_of_huge_ranges_stays_finite(plot: Plot) -> None:
    """Data at ±1e300: zooming out stops at pyqtgraph's ±1e307 limits, never at an
    infinite or NaN span (setRange gives NaN at ±1e308 [TS11]); zooming back works."""
    plot.vb.setRange(xRange=(-1e300, 1e300), yRange=(-1e300, 1e300), padding=0)
    pos = plot.centre()
    for _ in range(80):
        send_wheel(plot.pw, pos, -120)
    assert plot.emitted
    for (x0, x1), (y0, y1) in [*plot.emitted, view_range(plot.pw)]:
        assert all(math.isfinite(v) for v in (x0, x1, y0, y1, x1 - x0, y1 - y0))
        assert -1e307 <= x0 < x1 <= 1e307
        assert -1e307 <= y0 < y1 <= 1e307
    before = spans(plot.vb)
    send_wheel(plot.pw, pos, 120)
    assert spans(plot.vb)[0] == pytest.approx(before[0] * NOTCH, rel=1e-9)


@pytest.mark.parametrize("n", [10**9, 26_843_545_600])
def test_zooming_into_64_rows_of_a_huge_column_keeps_every_row(plot: Plot, n: int) -> None:
    """A 64-row view at the end of 10^9 and 2.68 x 10^10 rows: wheels in and out keep finite
    ranges, and the view maps every row back to itself (error far below a row [CR9])."""
    plot.vb.setRange(xRange=(n - 64.0, float(n)), yRange=Y_RANGE, padding=0)
    pos = plotdriver.viewport_pos(plot.pw, n - 32.0, 0.0)
    for delta in (120, 120, -120, -120, -120):
        send_wheel(plot.pw, pos, delta)
    (x0, x1), _ = view_range(plot.pw)
    assert math.isfinite(x0)
    assert math.isfinite(x1)
    assert x0 < n - 32.0 < x1
    for row in range(n - 64, n, 7):
        scene = plot.vb.mapViewToScene(QPointF(float(row), 0.0))
        back = plot.vb.mapSceneToView(scene).x()
        assert abs(back - row) < 1e-3
        assert round(back) == row


@pytest.mark.parametrize("centre", [(0.25, -0.25), (-0.5, 0.75), (-0.75, -0.6)])
def test_zooming_far_in_stops_at_the_floor(plot: Plot, centre: tuple[float, float]) -> None:
    """400 notches in (a span of 1e-52 asked) stop at ``min_span`` on each axis, also about a
    negative centre, where pyqtgraph's own floor does nothing; the view zooms out again and
    no zoom emits a range that did not change."""
    plot.vb.setRange(xRange=(-1.0, 1.0), yRange=(-1.0, 1.0), padding=0)
    pos = QPointF(plotdriver.viewport_pos(plot.pw, *centre).toPoint())
    for _ in range(400):
        send_wheel(plot.pw, pos, 120)
    (x0, x1), (y0, y1) = view_range(plot.pw)
    assert all(math.isfinite(v) for v in (x0, x1, y0, y1))
    for lo, hi in ((x0, x1), (y0, y1)):
        assert min_span(lo, hi) <= hi - lo < min_span(lo, hi) / NOTCH * (1 + 1e-6)
    assert len(plot.emitted) < 400  # the notches at the floor changed nothing
    assert len(set(plot.emitted)) == len(plot.emitted)
    before = spans(plot.vb)
    for _ in range(5):
        send_wheel(plot.pw, pos, -120)
    after = spans(plot.vb)
    assert after[0] > before[0]
    assert after[1] > before[1]


def test_min_span() -> None:
    assert min_span(-1.0, 1.0) == MIN_SPAN_ULPS * math.ulp(1.0)
    assert min_span(0.0, 0.0) == MIN_SPAN_ABS
    assert min_span(-1e-300, 1e-300) == MIN_SPAN_ABS
    n = 26_843_545_600.0
    assert min_span(n - 64, n) == MIN_SPAN_ULPS * math.ulp(n)
    assert min_span(n - 64, n) < 1e-3  # a 64-row view is far above the floor [CR9]


@pytest.mark.parametrize(
    ("x_range", "y_range"),
    [
        ((0.0, 1000.0), (-10.0, 10.0)),
        ((-1e307, 1e307), (-1e307, 1e307)),
        ((5e9, 5e9 + 64), (0.0, 1.0)),
        ((1.0, 1.0 + 1e-13), (-1e-200, 1e-200)),
    ],
)
@pytest.mark.parametrize("inverted", [False, True])
def test_scene_to_view_inverts_the_views_mapping(
    plot: Plot, x_range: tuple[float, float], y_range: tuple[float, float], inverted: bool
) -> None:
    """``scene_to_view`` agrees with pyqtgraph's forward mapping (``mapViewToScene``) at the
    corners and inside, for ordinary, huge (±1e307: pyqtgraph's own inverse underflows its
    determinant), huge-offset and tiny ranges (its determinant overflows), with inverted axes
    too."""
    plot.vb.invertX(inverted)
    plot.vb.invertY(inverted)
    plot.vb.setRange(xRange=x_range, yRange=y_range, padding=0)
    sx = x_range[1] - x_range[0]
    sy = y_range[1] - y_range[0]
    for fx, fy in ((0.0, 0.0), (1.0, 1.0), (0.25, 0.8), (0.5, 0.5)):
        x = x_range[0] + fx * sx
        y = y_range[0] + fy * sy
        scene = plot.vb.mapViewToScene(QPointF(x, y))
        gx, gy = scene_to_view(plot.vb, scene)
        # 1e-9 of the span, but at least two float steps of the value: around 1.0 + 1e-13 and
        # 5e9 + 64 that fraction of the span is finer than the floats there, and the forward
        # mapping itself (QTransform's multiply-add, fused or not by the platform's compiler)
        # rounds by one step (Linux CI: 0.9999999999999999 for 1.0, exact on arm64 macOS).
        assert gx == pytest.approx(x, abs=max(1e-9 * sx, 2 * math.ulp(x)))
        assert gy == pytest.approx(y, abs=max(1e-9 * sy, 2 * math.ulp(y)))
    plot.vb.invertX(False)
    plot.vb.invertY(False)


# ============================================================================== the driver
def test_plot_events_restore_the_rate_limit() -> None:
    previous = pg.getConfigOption("mouseRateLimit")
    with plot_events():
        assert pg.getConfigOption("mouseRateLimit") == 0
    assert pg.getConfigOption("mouseRateLimit") == previous


def test_click_and_double_click_sequence(plot: Plot) -> None:
    """press, release, double-click, release: pyqtgraph reports the click, then the
    double-click (``double()`` True) [PL19]; neither moves the view."""
    clicks: list[bool] = []
    plot.pw.scene().sigMouseClicked.connect(lambda ev: clicks.append(bool(ev.double())))
    pos = plot.centre()
    send_click(plot.pw, pos)
    assert clicks == [False]
    send_double_click(plot.pw, pos)
    assert clicks[1:] == [False, True]
    assert view_range(plot.pw) == (X_RANGE, Y_RANGE)


def test_curve_data_and_view_range(plot: Plot) -> None:
    x = np.arange(4_000, dtype=np.float64)
    y = np.cumsum(np.random.default_rng(3).standard_normal(4_000))
    plot.vb.addItem(pg.PlotCurveItem(x=x, y=y, connect="finite"))
    joins = pg.PlotCurveItem(x=np.array([0.0, 1.0]), y=np.array([0.0, 1.0]))
    joins.setParentItem(plotdriver.plot_curves(plot.pw)[0])  # a child: not listed
    assert len(plotdriver.plot_curves(plot.pw)) == 1
    gx, gy = curve_data(plot.pw, 0)
    assert np.array_equal(gx, x)
    assert np.array_equal(gy, y)
    assert view_range(plot.pw) == (X_RANGE, Y_RANGE)
    assert all(isinstance(v, float) for pair in view_range(plot.pw) for v in pair)


def test_curve_data_uses_the_views_own_accessor() -> None:
    class Stub:
        def curve(self, i: int) -> Any:
            return pg.PlotCurveItem(x=np.array([float(i), 2.0]), y=np.array([3.0, 4.0]))

    x, y = curve_data(Stub(), 7)
    assert x.tolist() == [7.0, 2.0]
    assert y.tolist() == [3.0, 4.0]


def test_wait_refined_waits_for_ready(qtbot: Any) -> None:
    class Controller:
        phase = "scanning"

    controller = Controller()
    holder = QWidget()
    qtbot.addWidget(holder)

    def finish() -> None:
        controller.phase = "ready"

    QTimer.singleShot(30, holder, finish)
    plotdriver.wait_refined(qtbot, controller, timeout_ms=5_000)
    assert controller.phase == "ready"
    flags: list[bool] = []
    QTimer.singleShot(30, holder, lambda: flags.append(True))
    plotdriver.wait_refined(qtbot, controller, until=lambda: bool(flags), timeout_ms=5_000)


def test_lit_pixels_of_an_empty_and_a_flat_plot(plot: Plot, qtbot: Any) -> None:
    """pyqtgraph draws tick marks 5 px into the view box (``tickLength=-5``): they would be lit
    pixels of an empty plot, so this plot hides its axes."""
    pi = plot.pw.getPlotItem()
    pi.hideAxis("left")
    pi.hideAxis("bottom")
    qtbot.waitUntil(lambda: plot.vb.sceneBoundingRect().left() < 5, timeout=5_000)
    empty = lit_pixels(plot.pw)
    x0, y0, x1, y1 = plotdriver.device_rect(plot.pw)
    assert empty.shape == (y1 - y0, x1 - x0)
    assert not empty.any()
    curve = pg.PlotCurveItem(
        x=np.array([X_RANGE[0], X_RANGE[1]]), y=np.zeros(2), pen=pg.mkPen("k", width=1)
    )
    plot.vb.addItem(curve)
    drawn = lit_pixels(plot.pw)
    rows = np.flatnonzero(drawn.any(axis=1))
    assert 1 <= rows.size <= 2  # one device row (two when the line straddles a pixel edge)
    assert drawn[rows].any(axis=0).all()  # across the whole box
    full = render_full(plot.pw, np.array([0.0, 1000.0]), np.zeros(2))
    assert differing_share(drawn, full) == 0.0
    assert curve.isVisible()  # shown again after render_full
    shifted = render_full(plot.pw, np.array([0.0, 1000.0]), np.full(2, 5.0))
    assert differing_share(drawn, shifted) == pytest.approx(2.0)


# ============================================================================== raster check
def m4_rows(y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """first, earlier extreme, later extreme, last of every bucket (brute force) [DC10]."""
    rec = oracles.brute_m4(y, 0, edges)
    lo = np.minimum(rec.imin, rec.imax)
    hi = np.maximum(rec.imin, rec.imax)
    return np.stack([rec.start, lo, hi, rec.stop - 1], axis=1).reshape(-1)


def raster_case() -> dict[str, Any]:
    """Draw pixel-aligned M4 of 2**18 rows of a sine with noise in a 1200 x 800 plot with
    axes, on edges from the view's real mapping (``mapViewToScene`` x DPR), and compare its
    lit device pixels with every point drawn; negative controls: a grid offset by half a
    device column, and (DPR 2) one bucket per logical pixel [CS1]."""
    host = QWidget()
    plotdriver.ensure_ready(host)
    vb = TinyViewBox()
    pw = pg.PlotWidget(viewBox=vb, enableMenu=False, background="w")
    QVBoxLayout(host).addWidget(pw)
    pi = pw.getPlotItem()
    pi.hideButtons()
    pi.getAxis("left").setWidth(57)
    pi.getAxis("bottom").setHeight(31)
    host.resize(1200, 800)
    host.show()
    n = 1 << 18
    rng = np.random.default_rng(11)
    t = np.arange(n, dtype=np.float64)
    y = np.sin(t / 5_000.0) * 10.0 + rng.standard_normal(n) * 0.5
    x0, x1 = 0.0, float(n - 1)
    pad = (float(y.max()) - float(y.min())) * 0.02
    curve = pg.PlotCurveItem(pen=pg.mkPen("k", width=1), connect="all", skipFiniteCheck=True)
    vb.addItem(curve)
    loop_wait(host, lambda: vb.sceneBoundingRect().width() > 1000)
    vb.setRange(xRange=(x0, x1), yRange=(float(y.min()) - pad, float(y.max()) + pad), padding=0)
    dpr = float(pw.devicePixelRatioF())
    left = vb.mapViewToScene(QPointF(x0, 0.0)).x()
    right = vb.mapViewToScene(QPointF(x1, 0.0)).x()
    left_dev, width_dev = left * dpr, (right - left) * dpr
    full = render_full(pw, t, y)
    out: dict[str, Any] = {"dpr": dpr, "left_dev": left_dev, "width_dev": width_dev}
    variants = {
        "device": (left_dev, 1),
        "half_offset": (left_dev + 0.5, 1),
        "logical": (left_dev, round(dpr)),
    }
    for name, (origin, stride) in variants.items():
        if name == "logical" and dpr == 1.0:
            continue
        edges = oracles.brute_pixel_edges(x0, x1, origin, width_dev, n, stride=stride)
        rows = m4_rows(y, edges)
        curve.setData(x=rows.astype(np.float64), y=y[rows])
        drawn = lit_pixels(pw)
        out[name] = {
            "points": int(rows.size),
            "lit": int(np.count_nonzero(full)),
            "share": differing_share(drawn, full),
        }
    host.deleteLater()
    return out


def loop_wait(owner: QWidget, condition: Any, timeout_ms: int = 5_000) -> None:
    """Run the event loop until ``condition()`` (child process: no qtbot)."""
    from PySide6.QtCore import QEventLoop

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
        raise TimeoutError("the plot did not lay out")
    owner.grab()  # one paint, so the layout settles before mapping


def check_raster(result: dict[str, Any]) -> None:
    device = result["device"]
    assert device["lit"] > 50_000
    assert device["share"] <= 0.001, result  # measured 0.00-0.01 % [CS1]
    assert result["half_offset"]["share"] >= 0.01, result  # measured 8.4-18.2 % [CS1]
    if "logical" in result:
        assert result["logical"]["share"] >= 0.15, result  # measured 18.9-31.6 % [CS1]


def test_lit_pixels_confirm_device_pixel_m4_at_dpr1(qtbot: Any) -> None:
    with plot_events():
        result = raster_case()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert result["dpr"] == 1.0
    check_raster(result)


def run_dpr2_child(tmp: Path, case: str) -> dict[str, Any]:
    done = subprocess.run(
        [sys.executable, "-m", "tests.ui.test_plot_viewbox", "--child", case],
        cwd=plotdriver.REPO,
        env=plotdriver.offscreen_env(tmp, scale=2),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["dpr"] == 2.0
    return result


def test_lit_pixels_confirm_device_pixel_m4_at_dpr2(tmp_path: Path) -> None:
    check_raster(run_dpr2_child(tmp_path, "raster"))


def interaction_case() -> dict[str, Any]:
    """One wheel notch at the centre and a Shift+drag box on a shown plot: the span ratios and
    the box's error against its corners' data positions (relative to the spans)."""
    plot = build_plot(with_right=True)
    plot.host.show()
    loop_wait(plot.host, lambda: plot.vb.sceneBoundingRect().width() > 400)
    set_ranges(plot)
    with plot_events():
        pos = QPointF(plot.centre().toPoint())
        sx, sy = spans(plot.vb)
        _, rsy = spans(right_of(plot))
        send_wheel(plot.pw, pos, 120)
        nx, ny = spans(plot.vb)
        _, rny = spans(right_of(plot))
        a = pos - QPointF(100.0, 80.0)
        b = pos + QPointF(90.0, 70.0)
        p, q = plot.data_at(a), plot.data_at(b)
        send_drag(plot.pw, a, b, modifiers=Qt.KeyboardModifier.ShiftModifier)
        (x0, x1), (y0, y1) = view_range(plot.pw)
    box_error = max(
        abs(x0 - min(p.x(), q.x())) / (x1 - x0),
        abs(x1 - max(p.x(), q.x())) / (x1 - x0),
        abs(y0 - min(p.y(), q.y())) / (y1 - y0),
        abs(y1 - max(p.y(), q.y())) / (y1 - y0),
    )
    result = {
        "dpr": float(plot.pw.devicePixelRatioF()),
        "x_ratio": nx / sx,
        "y_ratio": ny / sy,
        "right_y_ratio": rny / rsy,
        "box_error": box_error,
        "emitted": len(plot.emitted),
    }
    plot.host.deleteLater()
    return result


def test_wheel_and_box_zoom_at_dpr2(tmp_path: Path) -> None:
    r = run_dpr2_child(tmp_path, "interaction")
    for key in ("x_ratio", "y_ratio", "right_y_ratio"):
        assert r[key] == pytest.approx(NOTCH, rel=REL), key
    assert r["box_error"] <= 1e-12
    assert r["emitted"] == 2  # the wheel and the box


CHILD_CASES: dict[str, Any] = {"raster": raster_case, "interaction": interaction_case}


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

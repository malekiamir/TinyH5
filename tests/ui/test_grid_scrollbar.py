"""``LogicalScrollBar``: the 64-bit painted scroll bar (M3 contract 4.4.1, 8.2) [GR2][TS2].

The thumb is dragged with ``qtbot`` press / move / release as a user would (offscreen, exact to
the pixel [TS2]): to the bottom (the last row fully visible), the middle (the proportional row
within one row) and the top (row 0), at 10**10 rows and at 2**63 - 1 rows, where a ``QScrollBar``
range or a ``Signal(int)`` would wrap [GR1][TS1].
"""

from __future__ import annotations

from typing import Any

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QAccessible, QColor, QWheelEvent
from PySide6.QtWidgets import QApplication, QWidget

from tinyh5.core.scrollmap import (
    MIN_THUMB_PX,
    Axis,
    drag_to,
    thumb_length,
    thumb_travel,
)
from tinyh5.ui.grid.scrollbar import SCROLLBAR_PX, LogicalScrollBar
from tinyh5.ui.theme.tokens import DARK, LIGHT

pytestmark = pytest.mark.gui

ROW = 24
GROOVE = 776  #: a groove whose travel is 752 px (contract 8.3's example)
VIEW = 752


class Host(QWidget):
    """The bar's parent (the grid): records the wheel events the bar hands on."""

    def __init__(self) -> None:
        super().__init__()
        self.wheels: list[QPoint] = []

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        self.wheels.append(event.angleDelta())
        event.accept()


@pytest.fixture
def make_bar(qtbot: Any, icons_theme: Any) -> Any:
    def make(
        axis: Axis, orientation: Qt.Orientation = Qt.Orientation.Vertical
    ) -> tuple[LogicalScrollBar, Host, list[object]]:
        host = Host()
        qtbot.addWidget(host)
        bar = LogicalScrollBar(axis, orientation, icons_theme.theme, host)
        if orientation == Qt.Orientation.Vertical:
            host.resize(SCROLLBAR_PX + 40, GROOVE)
            bar.setGeometry(0, 0, SCROLLBAR_PX, GROOVE)
        else:
            host.resize(GROOVE, SCROLLBAR_PX + 40)
            bar.setGeometry(0, 0, GROOVE, SCROLLBAR_PX)
        moved: list[object] = []
        bar.moved.connect(moved.append)
        host.show()
        qtbot.waitExposed(host)
        return bar, host, moved

    return make


def thumb_span(bar: LogicalScrollBar) -> tuple[float, float]:
    r = bar.thumb_rect()
    return r.top(), r.top() + r.height()


def drag(qtbot: Any, bar: LogicalScrollBar, to_y: int) -> None:
    """Press on the thumb's middle, move to ``to_y`` (where the press point goes), release."""
    top, bottom = thumb_span(bar)
    at = QPoint(SCROLLBAR_PX // 2, int((top + bottom) / 2))
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=at)
    assert bar.pressed
    qtbot.mouseMove(bar, QPoint(SCROLLBAR_PX // 2, to_y))
    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, to_y))
    assert not bar.pressed


@pytest.mark.parametrize("count", [10**10, 2**63 - 1], ids=["1e10", "2^63-1"])
def test_thumb_drag_reaches_bottom_middle_and_top(qtbot: Any, make_bar: Any, count: int) -> None:
    axis = Axis(count, ROW, VIEW)
    bar, _host, moved = make_bar(axis)
    travel = thumb_travel(GROOVE, axis)
    assert travel == GROOVE - MIN_THUMB_PX == 752
    grab = MIN_THUMB_PX // 2  # the drag presses the thumb's middle
    # bottom: past the end of the track shows the last row fully, at the bottom
    drag(qtbot, bar, GROOVE - 1)
    assert axis.offset == axis.max_offset
    assert axis.item_at(VIEW - 1) == count - 1
    assert axis.visible_range()[1] == count
    assert moved[-1] == axis.max_offset
    assert type(moved[-1]) is int  # a Python int, never wrapped by a Qt int API [Q6]
    # middle: the proportional row, within one row
    drag(qtbot, bar, travel // 2 + grab)
    centre = axis.item_at(VIEW // 2)
    assert centre is not None
    assert abs(centre - (count - 1) // 2) <= 1
    probe = Axis(count, ROW, VIEW)
    assert axis.offset == drag_to(travel // 2, travel, probe)  # exactly the scroll mapping
    assert axis.offset % ROW == 0  # snapped to a row start
    # top: past the start of the track is row 0
    drag(qtbot, bar, 0)
    assert axis.offset == 0
    assert axis.item_at(0) == 0
    assert moved[-1] == 0


def test_press_without_motion_keeps_the_offset(qtbot: Any, make_bar: Any) -> None:
    axis = Axis(10**10, ROW, VIEW)
    axis.set_offset(123_456_789 * ROW + 7)  # a sub-row shift too
    bar, _host, moved = make_bar(axis)
    before = axis.offset
    top, bottom = thumb_span(bar)
    at = QPoint(SCROLLBAR_PX // 2, int(top + (bottom - top) / 3))
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=at)
    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=at)
    assert axis.offset == before
    assert moved == []
    # a motion back to the press point moves to the row under the thumb's own position only
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=at)
    qtbot.mouseMove(bar, at)
    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=at)
    assert abs(axis.offset - before) < ROW * 10**10 // thumb_travel(GROOVE, axis)


def test_groove_click_pages_towards_the_click(qtbot: Any, make_bar: Any) -> None:
    axis = Axis(10**10, ROW, VIEW)
    axis.set_offset(5 * ROW + 3)
    bar, _host, moved = make_bar(axis)
    page = axis.page_items * ROW
    start = axis.offset
    qtbot.mouseClick(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, GROOVE - 10))
    assert axis.offset == start + page  # one page down, sub-row shift kept
    assert moved == [start + page]
    top, _bottom = thumb_span(bar)
    assert top < 10  # 10^10 rows: one page moves the thumb by less than a pixel
    qtbot.mouseClick(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, GROOVE - 10))
    assert axis.offset == start + 2 * page
    # above the thumb: one page up; at the top a page click stops at row 0
    axis.set_offset(page // 2)
    bar.sync()
    _top, bottom = thumb_span(bar)
    moved.clear()
    qtbot.mouseClick(
        bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, int(bottom) + 400)
    )
    assert axis.offset == page // 2 + page
    axis.set_offset(page * 3)
    bar.sync()
    top, _bottom = thumb_span(bar)
    if top >= 1:
        qtbot.mouseClick(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, 0))
        assert axis.offset == page * 2


def test_held_groove_press_repeats_until_the_thumb_reaches_the_pointer(
    qtbot: Any, make_bar: Any
) -> None:
    axis = Axis(2_000, ROW, VIEW)  # 2,000 rows: a 291 px thumb, pages move it 284 px
    bar, _host, moved = make_bar(axis)
    target = 700
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, target))
    assert len(moved) == 1  # the first page at once
    qtbot.waitUntil(lambda: thumb_span(bar)[1] > target, timeout=10_000)
    qtbot.waitUntil(lambda: not bar._repeat.isActive(), timeout=10_000)
    pages = len(moved)
    assert pages >= 2  # repeated while held
    top, bottom = thumb_span(bar)
    assert top <= target < bottom or top > target - (bottom - top)
    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, target))
    assert len(moved) == pages  # it stopped at the pointer


def test_minimum_thumb_and_proportional_thumb(qtbot: Any, make_bar: Any) -> None:
    axis = Axis(10**10, ROW, VIEW)
    bar, _host, _moved = make_bar(axis)
    assert bar.thumb_rect().height() == MIN_THUMB_PX == 24
    assert thumb_length(GROOVE, axis) == 24
    image = bar.grab().toImage()
    assert image.pixelColor(SCROLLBAR_PX // 2, 12).name() == LIGHT.control_border
    assert image.pixelColor(SCROLLBAR_PX // 2, 30).name() == LIGHT.window
    assert image.pixelColor(0, 12).name() == LIGHT.window  # inset from the long edges
    # a proportional thumb when the content is short
    short = Axis(64, ROW, VIEW)  # 1,536 px of content, half visible
    bar.set_axis(short)
    assert bar.axis is short
    assert bar.thumb_rect().height() == GROOVE * VIEW // (64 * ROW)
    # nothing to scroll: no thumb at all, a press does nothing
    bar.set_axis(Axis(10, ROW, VIEW))
    assert bar.thumb_rect().isEmpty()
    image = bar.grab().toImage()
    assert image.pixelColor(SCROLLBAR_PX // 2, 12).name() == LIGHT.window


def test_thumb_is_accent_while_dragged_and_follows_the_theme(
    qtbot: Any, make_bar: Any, icons_theme: Any
) -> None:
    axis = Axis(10**10, ROW, VIEW)
    bar, _host, _moved = make_bar(axis)
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, 12))
    assert bar.grab().toImage().pixelColor(SCROLLBAR_PX // 2, 12).name() == LIGHT.accent
    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, 12))
    assert bar.grab().toImage().pixelColor(SCROLLBAR_PX // 2, 12).name() == LIGHT.control_border
    icons_theme.theme.set_preference("dark")
    image = bar.grab().toImage()
    assert image.pixelColor(SCROLLBAR_PX // 2, 12).name() == DARK.control_border
    assert image.pixelColor(SCROLLBAR_PX // 2, 300).name() == DARK.window
    # both meet 3:1 against the groove [H7]
    from tests.ui.test_grid_paint import contrast

    for tokens in (LIGHT, DARK):
        assert contrast(QColor(tokens.control_border), QColor(tokens.window)) >= 3.0
        assert contrast(QColor(tokens.accent), QColor(tokens.window)) >= 3.0


def test_accessible_names_description_and_focus(qtbot: Any, make_bar: Any) -> None:
    rows, _host, _moved = make_bar(Axis(10**10, ROW, VIEW))
    columns, _host2, _moved2 = make_bar(Axis(10**6 * 96, 1, 800), Qt.Orientation.Horizontal)
    assert rows.objectName() == "gridVBar"
    assert columns.objectName() == "gridHBar"
    assert rows.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert columns.focusPolicy() == Qt.FocusPolicy.NoFocus
    n = 10**10
    text = f"Row {1_234:,} of 0–{n - 1:,}"
    assert text == "Row 1,234 of 0–9,999,999,999"
    rows.set_position_text(text)
    iface = QAccessible.queryAccessibleInterface(rows)
    assert iface.text(QAccessible.Text.Name) == "Rows"
    assert iface.text(QAccessible.Text.Description) == text
    assert QAccessible.queryAccessibleInterface(columns).text(QAccessible.Text.Name) == "Columns"
    assert rows.width() == SCROLLBAR_PX
    assert columns.height() == SCROLLBAR_PX


def test_horizontal_bar_drags_content_pixels(qtbot: Any, make_bar: Any) -> None:
    total = 10**6 * 96  # 10^6 columns of 96 px as content pixels
    axis = Axis(total, 1, 800)
    bar, _host, moved = make_bar(axis, Qt.Orientation.Horizontal)
    left = bar.thumb_rect().left()
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=QPoint(int(left) + 12, SCROLLBAR_PX // 2))
    qtbot.mouseMove(bar, QPoint(GROOVE - 1, SCROLLBAR_PX // 2))
    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=QPoint(GROOVE - 1, SCROLLBAR_PX // 2))
    assert axis.offset == axis.max_offset == total - 800
    assert moved[-1] == total - 800


def test_wheel_events_go_to_the_grid(qtbot: Any, make_bar: Any) -> None:
    axis = Axis(10**10, ROW, VIEW)
    bar, host, moved = make_bar(axis)
    ev = QWheelEvent(
        QPointF(5, 100),
        QPointF(bar.mapToGlobal(QPoint(5, 100))),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(bar, ev)
    assert host.wheels == [QPoint(0, -120)]
    assert axis.offset == 0  # the bar itself did not scroll
    assert moved == []


def test_an_empty_axis_has_no_thumb_and_ignores_presses(qtbot: Any, make_bar: Any) -> None:
    axis = Axis(0, ROW, VIEW)  # a zero-size dataset
    bar, _host, moved = make_bar(axis)
    assert bar.thumb_rect().isEmpty()
    qtbot.mouseClick(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, 300))
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, 5))
    qtbot.mouseMove(bar, QPoint(SCROLLBAR_PX // 2, 600))
    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, 600))
    assert axis.offset == 0
    assert moved == []
    assert not bar.pressed
    # a groove shorter than the minimum thumb: no travel, nothing moves
    tiny = Axis(10**10, ROW, VIEW)
    bar.set_axis(tiny)
    bar.setGeometry(0, 0, SCROLLBAR_PX, 20)
    assert thumb_travel(bar.groove_px(), tiny) == 0
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, 5))
    qtbot.mouseMove(bar, QPoint(SCROLLBAR_PX // 2, 19))
    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=QPoint(SCROLLBAR_PX // 2, 19))
    assert tiny.offset == 0
    assert moved == []


def test_sync_repaints_after_the_offset_changed_elsewhere(qtbot: Any, make_bar: Any) -> None:
    axis = Axis(10**10, ROW, VIEW)
    bar, _host, moved = make_bar(axis)
    axis.set_offset(axis.max_offset)  # End key in the grid
    bar.sync()
    qtbot.waitUntil(
        lambda: (
            bar.grab().toImage().pixelColor(SCROLLBAR_PX // 2, GROOVE - 12).name()
            == LIGHT.control_border
        ),
        timeout=10_000,
    )
    top, bottom = thumb_span(bar)
    assert bottom == GROOVE
    assert top == GROOVE - MIN_THUMB_PX
    assert moved == []  # sync never emits

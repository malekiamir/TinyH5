# The tests change node state through Qt calls between assertions, which mypy's narrowing of
# attributes cannot see.
# mypy: disable-error-code="unreachable, comparison-overlap"
"""FlatTreeView and TreeDelegate (contract 4.6, 8.2 "test_tree_view.py"): keys, mouse, scroll
anchoring, indentation clamp, fixed skeleton geometry, context-menu requests, type-ahead,
zebra and the match span in a selected row."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QCursor,
    QFontMetrics,
    QGuiApplication,
    QImage,
    QPainter,
)
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionViewItem
from pytestqt.qtbot import QtBot

from tests.fakes.browse import SDataset, SGroup, SHard, SLink, SWide
from tests.ui.test_gauge import contrast
from tests.ui.test_tree_model import WAIT_MS, Rig, demo_spec
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.types import Kind
from tinyh5.ui.theme.fonts import ui_font
from tinyh5.ui.theme.tokens import LIGHT, Space
from tinyh5.ui.tree.delegate import (
    BADGE_SKELETON_WIDTH,
    MIN_NAME_PX,
    arrow_rect,
    depth_label_rect,
    icon_rect,
    indent_levels,
    text_left,
)
from tinyh5.ui.tree.model import (
    BADGE_ROLE,
    KIND_ROLE,
    LEVEL_ROLE,
    MATCH_ROLE,
    MAX_INDENT_LEVELS,
    STATE_ROLE,
    RowRef,
    RowState,
)
from tinyh5.ui.widgets.skeleton import bar_rect

pytestmark = pytest.mark.gui


@pytest.fixture
def rig(qtbot: QtBot, icons_theme: Any) -> Iterator[Rig]:
    r = Rig(qtbot, theme=icons_theme, height=480)
    yield r
    r.close()


@pytest.fixture
def input_interval() -> Iterator[Callable[[int], None]]:
    old = QApplication.keyboardInputInterval()

    def set_interval(ms: int) -> None:
        QApplication.setKeyboardInputInterval(ms)

    yield set_interval
    QApplication.setKeyboardInputInterval(old)


def view_of(rig: Rig) -> Any:
    assert rig.view is not None
    return rig.view


def open_demo(rig: Rig) -> int:
    rig.fake.add_synthetic("/virtual/d.h5", demo_spec())
    return rig.open("/virtual/d.h5")


def current_path(rig: Rig) -> str | None:
    ref = view_of(rig).current_ref()
    return ref.path if ref is not None else None


def grab(rig: Rig) -> QImage:
    return view_of(rig).viewport().grab().toImage()


def _close(a: QColor, b: QColor, tolerance: int = 24) -> bool:
    return (
        abs(a.red() - b.red()) + abs(a.green() - b.green()) + abs(a.blue() - b.blue()) <= tolerance
    )


def paint_cell(
    view: Any, flat: int, col: int, width: int, *, selected: bool = False, ground: str = "#ffffff"
) -> QImage:
    """Row ``flat``'s cell of column ``col`` painted by the view's delegate into a
    ``width`` x 24 px image (at the origin, on ``ground``)."""
    option = QStyleOptionViewItem()
    view.initViewItemOption(option)
    option.rect = QRect(0, 0, width, Space.ROW)  # type: ignore[attr-defined]
    if selected:
        option.state |= QStyle.StateFlag.State_Selected  # type: ignore[attr-defined]
    image = QImage(width, Space.ROW, QImage.Format.Format_ARGB32)
    image.fill(QColor(ground))
    painter = QPainter(image)
    try:
        view.itemDelegate().paint(painter, option, view.model().index(flat, col))
    finally:
        painter.end()
    return image


def pixels(image: QImage, rect: QRect) -> list[QColor]:
    return [
        image.pixelColor(x, y)
        for x in range(max(0, rect.left()), min(image.width(), rect.right() + 1))
        for y in range(max(0, rect.top()), min(image.height(), rect.bottom() + 1))
    ]


def _chain_spec(depth: int) -> SGroup:
    chain: dict[str, Any] = {"leaf": SDataset()}
    for i in reversed(range(depth)):
        chain = {f"l{i}": chain}
    return SGroup(chain)


def _chain_path(level: int) -> str:
    """Path of the chain's group row at ``level`` (``/l0`` is level 1)."""
    return "".join(f"/l{i}" for i in range(level))


# ---------------------------------------------------------------------------- keys
def test_right_left_keys(rig: Rig, qtbot: QtBot) -> None:
    fid = open_demo(rig)
    view = view_of(rig)
    m = rig.model
    view.select_flat(rig.flat(fid, "/nested"))
    qtbot.keyClick(view, Qt.Key.Key_Right)  # expand
    nested = rig.node(fid, "/nested")
    rig.wait_loaded(nested)
    assert nested.expanded
    assert current_path(rig) == "/nested"
    qtbot.keyClick(view, Qt.Key.Key_Right)  # to the first child
    assert current_path(rig) == "/nested/inner"
    qtbot.keyClick(view, Qt.Key.Key_Left)  # back to the parent
    assert current_path(rig) == "/nested"
    qtbot.keyClick(view, Qt.Key.Key_Left)  # collapse
    assert not nested.expanded
    assert m.index(rig.flat(fid, "/nested"), 0).data(STATE_ROLE) == RowState.COLLAPSED
    qtbot.keyClick(view, Qt.Key.Key_Left)  # to the file row
    assert current_path(rig) == "/"
    assert view.current_ref().kind == Kind.FILE
    qtbot.keyClick(view, Qt.Key.Key_Left)  # collapse the file row
    assert m.rowCount() == 1
    qtbot.keyClick(view, Qt.Key.Key_Right)
    assert m.rowCount() == 10


def test_enter_space_and_copy(rig: Rig, qtbot: QtBot) -> None:
    fid = open_demo(rig)
    view = view_of(rig)
    activated: list[RowRef] = []
    view.activatedRef.connect(activated.append)
    view.select_flat(rig.flat(fid, "/wide"))
    qtbot.keyClick(view, Qt.Key.Key_Space)  # tree.toggle
    wide = rig.node(fid, "/wide")
    rig.wait_loaded(wide)
    assert wide.expanded
    qtbot.keyClick(view, Qt.Key.Key_Return)  # tree.activate on a group toggles
    assert not wide.expanded
    view.select_flat(rig.flat(fid, "/link"))
    qtbot.keyClick(view, Qt.Key.Key_Enter)  # a link navigates (the controller handles it)
    assert [r.path for r in activated] == ["/link"]
    qtbot.keyClick(view, Qt.Key.Key_Space)  # Space does nothing on a link
    assert activated[-1].kind in (Kind.SOFT, Kind.BROKEN)
    assert len(activated) == 1
    view.select_flat(rig.flat(fid, "/data"))
    qtbot.keyClick(view, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert QGuiApplication.clipboard().text() == "/data"
    view.select_flat(0)
    view.copy_path()
    assert QGuiApplication.clipboard().text() == rig.model.file_path(fid)


def test_enter_on_more_and_error_rows(
    rig: Rig, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tinyh5.ui.tree import model as model_mod

    monkeypatch.setattr(model_mod, "NODE_ROW_CAP", 1_000)
    fid = open_demo(rig)
    view = view_of(rig)
    wide = rig.expand(fid, "/wide")
    more = rig.flat(fid, "/wide") + 1_001
    assert rig.model.index(more, 0).data(KIND_ROLE) == Kind.MORE_AFTER
    view.select_flat(more)
    qtbot.keyClick(view, Qt.Key.Key_Return)
    rig.wait_loaded(wide)
    assert wide.base == 1_000
    rig.fake.fail("request_page", path="/empty")
    empty = rig.expand(fid, "/empty")
    assert empty.error is not None
    view.select_flat(rig.flat(fid, "/empty"))
    qtbot.keyClick(view, Qt.Key.Key_Return)  # retry
    rig.wait_loaded(empty)
    assert empty.error is None
    assert empty.exhausted


# ---------------------------------------------------------------------------- mouse
def _cell_center(view: Any, flat: int, col: int) -> QPoint:
    return view.visualRect(view.model().index(flat, col)).center()


def test_arrow_click_and_double_click(rig: Rig, qtbot: QtBot) -> None:
    fid = open_demo(rig)
    view = view_of(rig)
    m = rig.model
    flat = rig.flat(fid, "/nested")
    cell = view.visualRect(m.index(flat, 0))
    level = m.index(flat, 0).data(LEVEL_ROLE)
    arrow = arrow_rect(cell, level)
    qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=arrow.center())
    nested = rig.node(fid, "/nested")
    rig.wait_loaded(nested)
    assert nested.expanded
    qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=arrow.center())
    assert not nested.expanded
    # a click on the name selects without toggling
    qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=_cell_center(view, flat, 0))
    assert current_path(rig) == "/nested"
    assert not nested.expanded
    qtbot.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=_cell_center(view, flat, 0))
    assert nested.expanded
    activated: list[RowRef] = []
    view.activatedRef.connect(activated.append)
    data = rig.flat(fid, "/data")
    qtbot.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=_cell_center(view, data, 1))
    assert [r.path for r in activated] == ["/data"]


def test_current_ref_reasons(rig: Rig, qtbot: QtBot) -> None:
    fid = open_demo(rig)
    view = view_of(rig)
    seen: list[tuple[RowRef | None, str]] = []
    view.currentRefChanged.connect(seen.append)
    view.select_flat(rig.flat(fid, "/data"))
    qtbot.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_cell_center(view, rig.flat(fid, "/wide"), 0),
    )
    qtbot.keyClick(view, Qt.Key.Key_Down)
    assert [(r.path if r else None, reason) for r, reason in seen] == [
        ("/data", "program"),
        ("/wide", "mouse"),
        ("/empty", "keyboard"),
    ]


def test_collapse_moves_selection_to_the_group(rig: Rig) -> None:
    fid = open_demo(rig)
    view = view_of(rig)
    rig.expand(fid, "/nested")
    view.select_flat(rig.flat(fid, "/nested/inner"))
    rig.model.collapse_row(rig.flat(fid, "/nested"))
    assert current_path(rig) == "/nested"


# ---------------------------------------------------------------------------- scrolling
def test_scroll_anchoring_keeps_the_top_object(rig: Rig) -> None:
    """50 rows inserted above the top row: the same object stays at the top [T19]."""
    rig.fake.add_synthetic("/virtual/a.h5", SGroup({"a": SWide(50), "wide": SWide(1_000)}))
    fid = rig.open("/virtual/a.h5")
    view = view_of(rig)
    rig.expand(fid, "/wide")
    target = rig.flat(fid, "/wide/c0000500")

    def at_top() -> bool:  # the scroll range follows a delayed layout: retry until it fits
        view.scrollTo(rig.model.index(target, 0), view.ScrollHint.PositionAtTop)
        return bool(view.rowAt(0) == target)

    rig.qtbot.waitUntil(at_top, timeout=WAIT_MS)
    top = rig.model.ref_at(view.rowAt(0))
    assert top is not None
    assert top.path == "/wide/c0000500"
    a = rig.expand(fid, "/a")  # 50 rows above the viewport
    assert len(a.names) == 50
    after = rig.model.ref_at(view.rowAt(0))
    assert after is not None
    assert after.path == "/wide/c0000500"
    rig.model.collapse_row(rig.flat(fid, "/a"))  # and removed above it
    again = rig.model.ref_at(view.rowAt(0))
    assert again is not None
    assert again.path == "/wide/c0000500"


def test_paint_reports_the_viewport(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    fid = open_demo(rig)
    view = view_of(rig)
    painted: list[tuple[int, int]] = []
    original = rig.model.rows_painted

    def recording(first: int, last: int) -> None:
        painted.append((first, last))
        original(first, last)

    monkeypatch.setattr(rig.model, "rows_painted", recording)
    view.viewport().update()
    rig.qtbot.waitUntil(lambda: bool(painted), timeout=WAIT_MS)
    assert painted[-1] == (0, rig.model.rowCount() - 1)
    rig.expand(fid, "/wide")
    painted.clear()
    view.viewport().update()
    rig.qtbot.waitUntil(lambda: bool(painted), timeout=WAIT_MS)
    first, last = painted[-1]
    assert first == 0
    assert last == view.rowAt(view.viewport().height() - 1)


# ---------------------------------------------------------------------------- painting
def test_indent_clamp_and_depth_label(qtbot: QtBot, icons_theme: Any) -> None:
    """Rows deeper than 24 levels stop indenting and draw their depth number [T12] (in a Name
    column wide enough for 24 levels: narrower ones clamp earlier, see the next test)."""
    r = Rig(qtbot, theme=icons_theme, height=900, delay_ms=None)
    try:
        r.fake.add_synthetic("/virtual/deep.h5", _chain_spec(30))
        fid = r.open("/virtual/deep.h5")
        for level in range(1, 31):
            r.expand(fid, _chain_path(level))
        m = r.model
        view = view_of(r)
        view.resize(900, 900)  # the Name column stretches: wider than 24 levels need
        r.qtbot.waitUntil(lambda: view.horizontalHeader().sectionSize(0) >= 600, timeout=WAIT_MS)
        cell = QRect(0, 0, 600, 24)
        assert arrow_rect(cell, 30).left() == arrow_rect(cell, MAX_INDENT_LEVELS).left()
        assert arrow_rect(cell, MAX_INDENT_LEVELS).left() == Space.HALF + 24 * Space.S2
        assert arrow_rect(cell, 3).left() == Space.HALF + 3 * Space.S2
        deep = r.flat(fid, _chain_path(30) + "/leaf")  # level 31
        shallow = r.flat(fid, _chain_path(24))
        assert m.index(deep, 0).data(LEVEL_ROLE) == 31
        assert m.index(shallow, 0).data(LEVEL_ROLE) == MAX_INDENT_LEVELS
        view.scrollTo(m.index(deep, 0))
        r.qtbot.wait(50)
        image = grab(r)

        def inked(flat: int) -> int:
            rect = view.visualRect(m.index(flat, 0))
            assert indent_levels(rect, MAX_INDENT_LEVELS) == MAX_INDENT_LEVELS
            label = depth_label_rect(rect, m.index(flat, 0).data(LEVEL_ROLE))
            base = image.pixelColor(label.left() + 2, rect.top() + 2)
            area = QRect(label.left(), rect.top() + 2, label.width(), rect.height() - 4)
            return sum(1 for c in pixels(image, area) if c != base)

        assert view.visualRect(m.index(shallow, 0)).isValid()
        assert inked(deep) > 10  # "31" drawn in the indentation
        assert inked(shallow) == 0  # level 24: plain indentation
    finally:
        r.close()


def test_deep_rows_keep_name_and_depth_in_a_narrow_name_column(
    qtbot: QtBot, icons_theme: Any
) -> None:
    """At the window's first-start layout the Name column is 142 px (a 280 px pane less Type 76
    and Size 60 px). Indentation stops where the arrow, the icon and MIN_NAME_PX of name still
    fit, and a row indented less than its level draws its depth number inside the cell (review
    spec-05 / ui-11: from level 6 no name was drawn, from level 9 the arrow left the cell, and
    the depth number of rows deeper than 24 needed a Name column of about 400 px)."""
    r = Rig(qtbot, theme=icons_theme, height=900, delay_ms=None)
    try:
        r.fake.add_synthetic("/virtual/deep.h5", _chain_spec(30))
        fid = r.open("/virtual/deep.h5")
        for level in range(1, 31):
            r.expand(fid, _chain_path(level))
        view = view_of(r)
        view.clearFocus()
        m = r.model
        width = 142
        cell = QRect(0, 0, width, Space.ROW)
        for level in (0, 1, 3, 8, 30, 1_024, 12_345):
            assert cell.contains(arrow_rect(cell, level)), level
            assert cell.contains(icon_rect(cell, level)), level
            assert cell.right() - Space.HALF - text_left(cell, level) + 1 >= MIN_NAME_PX, level
        assert indent_levels(cell, 3) == 3  # shallow rows keep their indentation
        assert indent_levels(cell, 8) == indent_levels(cell, 30) < 8
        for level in (8, 30):
            flat = r.flat(fid, _chain_path(level))
            assert m.index(flat, 0).data(LEVEL_ROLE) == level
            image = paint_cell(view, flat, 0, width, ground=LIGHT.base)
            label = depth_label_rect(cell, level)
            assert cell.contains(label)
            depth = pixels(image, label)
            assert any(_close(c, QColor(LIGHT.secondary_text), 60) for c in depth), level
            assert sum(c != QColor(LIGHT.base) for c in depth) > 10, level
            left = text_left(cell, level)
            name = QRect(left, 0, cell.right() - Space.HALF - left + 1, Space.ROW)
            ink = [c for c in pixels(image, name) if c != QColor(LIGHT.base)]
            assert len(ink) > 10, level  # "l7" / "l29" is drawn
            assert any(_close(c, QColor(LIGHT.text), 60) for c in ink), level
    finally:
        r.close()


def test_a_narrow_name_column_paints_only_inside_its_cell(rig: Rig) -> None:
    """Indent, arrow, icon and text of column 0 are clipped to the cell, so a Name column
    dragged narrow never paints over the Type column (lead fix, wave 3)."""
    fid = open_demo(rig)
    rig.expand(fid, "/nested")
    rig.expand(fid, "/nested/inner")
    view = view_of(rig)
    m = rig.model
    index = m.index(rig.flat(fid, "/nested/inner/leaf"), 0)
    assert index.data(LEVEL_ROLE) == 3
    width = 20  # narrower than the indent of a level-3 row
    assert arrow_rect(QRect(0, 0, width, Space.ROW), 3).left() > width
    option = QStyleOptionViewItem()
    view.initViewItemOption(option)
    option.rect = QRect(0, 0, width, Space.ROW)  # type: ignore[attr-defined]
    sentinel = QColor(255, 0, 255)
    image = QImage(4 * width, Space.ROW, QImage.Format.Format_ARGB32)
    image.fill(sentinel)
    painter = QPainter(image)
    try:
        view.itemDelegate().paint(painter, option, index)
    finally:
        painter.end()
    outside = [
        (x, y)
        for x in range(width, image.width())
        for y in range(image.height())
        if image.pixelColor(x, y) != sentinel
    ]
    assert outside == []


def test_skeleton_geometry_is_fixed(qtbot: QtBot, icons_theme: Any) -> None:
    """Skeleton bars have the geometry of the cells they stand for; nothing moves when the
    badges arrive [T13]."""
    r = Rig(qtbot, theme=icons_theme, height=480)
    try:
        r.fake.add_synthetic("/virtual/d.h5", demo_spec())
        r.fake.op_delays["request_badges"] = 400
        fid = r.open("/virtual/d.h5")
        view = view_of(r)
        m = r.model
        flat = r.flat(fid, "/data")
        assert m.index(flat, 1).data(BADGE_ROLE) is None
        before = [view.visualRect(m.index(flat, c)) for c in range(3)]
        widths = [view.horizontalHeader().sectionSize(c) for c in range(3)]
        r.qtbot.wait(50)
        image = grab(r)
        bar = bar_rect(before[1], BADGE_SKELETON_WIDTH)
        assert image.pixelColor(bar.center()) == QColor(LIGHT.skeleton)
        r.qtbot.waitUntil(lambda: m.index(flat, 1).data(BADGE_ROLE) is not None, timeout=WAIT_MS)
        assert [view.visualRect(m.index(flat, c)) for c in range(3)] == before
        assert [view.horizontalHeader().sectionSize(c) for c in range(3)] == widths
        assert view.rowHeight(flat) == Space.ROW
    finally:
        r.close()


def test_zebra_stripes(rig: Rig) -> None:
    open_demo(rig)
    view = view_of(rig)
    view.selectionModel().clear()
    view.clearFocus()
    rig.qtbot.wait(50)
    image = grab(rig)
    x = view.horizontalHeader().sectionSize(0) - 6
    even = view.visualRect(rig.model.index(2, 0)).center().y()
    odd = view.visualRect(rig.model.index(3, 0)).center().y()
    assert image.pixelColor(x, odd) == QColor(LIGHT.alternate_base)
    assert image.pixelColor(x, even) == QColor(LIGHT.base)


def test_match_span_visible_in_selected_row(rig: Rig) -> None:
    """In a selected row the match keeps its weight and underline [C8]."""
    rig.fake.add_synthetic(
        "/virtual/m.h5", SGroup({"abcmatchxyz": SDataset(), "other": SDataset()})
    )
    fid = rig.open("/virtual/m.h5")
    view = view_of(rig)
    m = rig.model
    from tinyh5.ui.tree.filter import TreeFilter

    flt = TreeFilter(m)
    for _ in flt.start("match", None):
        pass
    m.apply_filter(flt.result)
    flat = m.flat_row_of(fid, "/abcmatchxyz")
    assert flat is not None
    assert m.index(flat, 0).data(MATCH_ROLE) == (3, 5)
    view.select_flat(flat)
    rig.qtbot.wait(50)
    image = grab(rig)
    rect = view.visualRect(m.index(flat, 0))
    left = text_left(rect, 1)
    fm = QFontMetrics(ui_font())
    span_left = left + fm.horizontalAdvance("abc")
    span_right = span_left + fm.horizontalAdvance("match")
    ink = QColor(LIGHT.selection_text if view.hasFocus() else LIGHT.selection_inactive_text)
    longest = 0
    for y in range(rect.top() + 1, rect.bottom() - 2):
        run = best = 0
        for x in range(span_left, span_right):
            if _close(image.pixelColor(x, y), ink):
                run += 1
                best = max(best, run)
            else:
                run = 0
        longest = max(longest, best)
    assert longest >= 0.6 * (span_right - span_left)  # the underline across the span
    m.apply_filter(None)


def test_focus_ring_on_the_current_row(rig: Rig) -> None:
    open_demo(rig)
    view = view_of(rig)
    view.select_flat(2)
    view.clearFocus()
    rig.qtbot.wait(30)
    unfocused = grab(rig)
    view.activateWindow()
    view.setFocus()
    rig.qtbot.waitUntil(view.hasFocus, timeout=WAIT_MS)
    view.viewport().update()
    rig.qtbot.wait(30)
    focused = grab(rig)
    rect = view.visualRect(rig.model.index(2, 0))
    differ = sum(
        1
        for x in range(rect.left(), rect.left() + 200)
        for y in (rect.top() + 1, rect.top() + 2, rect.bottom() - 1, rect.bottom() - 2)
        if focused.pixelColor(x, y) != unfocused.pixelColor(x, y)
    )
    assert differ >= 20


# ---------------------------------------------------------------------------- context menu
def test_context_requests(rig: Rig, qtbot: QtBot) -> None:
    """Right click, the Menu key and Shift+F10 request the menu with the row's RowRef (the
    menu itself is ActionRegistry.context_menu, built from registry actions only)."""
    fid = open_demo(rig)
    view = view_of(rig)
    m = rig.model
    requests: list[tuple[RowRef, QPoint]] = []
    view.contextRequested.connect(lambda ref, pos: requests.append((ref, pos)))
    data = rig.flat(fid, "/data")
    pos = _cell_center(view, data, 0)
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, view.viewport().mapToGlobal(pos))
    QApplication.sendEvent(view.viewport(), event)
    assert requests[-1][0].path == "/data"
    assert requests[-1][1] == view.viewport().mapToGlobal(pos)
    assert current_path(rig) == "/data"  # the clicked row became current
    view.select_flat(rig.flat(fid, "/link"))
    qtbot.keyClick(view, Qt.Key.Key_Menu)
    rect = view.visualRect(m.index(rig.flat(fid, "/link"), 0))
    assert requests[-1][0].path == "/link"
    assert requests[-1][1] == view.viewport().mapToGlobal(rect.bottomLeft())
    view.select_flat(rig.flat(fid, "/wide"))
    qtbot.keyClick(view, Qt.Key.Key_F10, Qt.KeyboardModifier.ShiftModifier)
    assert requests[-1][0].path == "/wide"
    keyboard = QContextMenuEvent(QContextMenuEvent.Reason.Keyboard, QPoint(0, 0), QPoint(0, 0))
    QApplication.sendEvent(view.viewport(), keyboard)
    assert requests[-1][0].path == "/wide"
    # every row kind reaches the menu with its kind
    rig.expand(fid, "/cycle")
    kinds = {}
    for flat in range(m.rowCount()):
        view.select_flat(flat, center=False)
        view.open_context_menu()
        kinds[requests[-1][0].kind] = requests[-1][0]
    expected = {Kind.FILE, Kind.GROUP, Kind.DATASET, Kind.SOFT, Kind.EXTERNAL, Kind.CYCLE}
    assert expected <= set(kinds)
    assert kinds[Kind.CYCLE].path in ("/cycle/self", "/cycle/up")


def test_context_requests_for_more_error_and_opening_rows(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tinyh5.ui.tree import model as model_mod

    monkeypatch.setattr(model_mod, "NODE_ROW_CAP", 1_000)
    fid = open_demo(rig)
    view = view_of(rig)
    refs: list[RowRef] = []
    view.contextRequested.connect(lambda ref, _pos: refs.append(ref))
    rig.expand(fid, "/wide")
    view.select_flat(rig.flat(fid, "/wide") + 1_001)
    view.open_context_menu()
    assert refs[-1].kind == Kind.MORE_AFTER
    assert refs[-1].path == "/wide"
    rig.fake.add_synthetic("/virtual/slow.h5", SGroup({}))
    rig.fake.op_delays["open_file"] = 60_000
    slow = rig.fake.open_file("/virtual/slow.h5")
    view.select_flat(rig.model.flat_row_of(slow, "/"))
    view.open_context_menu()
    assert refs[-1].kind == Kind.FILE_OPENING
    rig.fake.cancel_open(slow)
    rig.fake.add_synthetic("/virtual/bad.h5", SGroup({}))
    rig.fake.op_delays["open_file"] = 0
    rig.fake.fail("open_file", path="/virtual/bad.h5")
    bad = rig.open("/virtual/bad.h5")
    view.select_flat(rig.model.flat_row_of(bad, "/"))
    view.open_context_menu()
    assert refs[-1].kind == Kind.FILE_ERROR


# ---------------------------------------------------------------------------- type-ahead
def test_type_ahead_on_wide(
    qtbot: QtBot,
    icons_theme: Any,
    ci_fixture_path: Callable[[str], Path],
    input_interval: Callable[[int], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/wide fully loaded (20,004 rows): type-ahead selects the next matching sibling, wraps,
    and never calls match() or data(), never requests a page or a badge [C6]."""
    r = Rig(qtbot, theme=icons_theme, delay_ms=None)
    try:
        fid = r.open(ci_fixture_path("wide_group.h5"))
        wide = r.expand(fid, "/wide")
        r.page_all(wide)
        assert len(wide.names) == 20_004
        view = view_of(r)
        m = r.model

        def no_match(*_args: object) -> None:
            raise AssertionError("type-ahead must not call model.match()")

        monkeypatch.setattr(m, "match", no_match)
        data_calls: list[int] = []
        original_data = type(m).data

        def counting_data(self: Any, *args: Any) -> Any:
            data_calls.append(1)
            return original_data(self, *args)

        monkeypatch.setattr(type(m), "data", counting_data)
        view.select_flat(r.flat(fid, "/wide/c0000005"))
        # The pointer stays off the rows: where an earlier test's QTest mouse moves left it, a
        # scroll makes Qt ask data() for the status tip of the row under it (wave-2 gate).
        QCursor.setPos(view.viewport().mapToGlobal(QPoint(-40, -40)))
        r.qtbot.wait(50)
        before = len(r.fake.requests)
        data_calls.clear()
        input_interval(0)  # every keystroke starts a new search
        view.keyboardSearch("c")
        assert current_path(r) == "/wide/c0000006"
        view.keyboardSearch("Ü")  # "ü-c" (case-insensitive prefix)
        assert current_path(r) == "/wide/ü-c"
        view.keyboardSearch("日")
        assert current_path(r) == "/wide/日本語"
        view.keyboardSearch("c")  # wraps to the start of /wide
        assert current_path(r) == "/wide/c0000000"
        view.keyboardSearch("q")  # no match: stays
        assert current_path(r) == "/wide/c0000000"
        input_interval(10_000)  # keystrokes accumulate
        view._ta_time = 0.0  # the first of them starts a new search
        for ch in "c0012":
            view.keyboardSearch(ch)
        assert current_path(r) == "/wide/c0012000"
        assert r.fake.requests[before:] == []  # synchronous: nothing was requested
        assert data_calls == []
    finally:
        r.close()


def test_type_ahead_ignores_rows_hidden_by_the_filter(
    rig: Rig, input_interval: Callable[[int], None]
) -> None:
    rig.fake.add_synthetic(
        "/virtual/t.h5",
        SGroup(
            {"alpha": SDataset(), "beta": SDataset(), "alpine": SDataset(), "bx": SLink("/beta")}
        ),
    )
    fid = rig.open("/virtual/t.h5")
    view = view_of(rig)
    m = rig.model
    from tinyh5.ui.tree.filter import TreeFilter

    flt = TreeFilter(m)
    for _ in flt.start("al", None):
        pass
    m.apply_filter(flt.result)
    view.select_flat(m.flat_row_of(fid, "/alpha"))
    input_interval(0)
    view.keyboardSearch("a")
    assert current_path(rig) == "/alpine"
    view.keyboardSearch("b")  # "beta" exists but is filtered out
    assert current_path(rig) == "/alpine"
    m.apply_filter(None)
    assert current_path(rig) == "/alpine"  # selection kept across the reset


def test_cycle_rows_have_no_arrow(rig: Rig) -> None:
    rig.fake.add_synthetic("/virtual/c.h5", SGroup({"g": {"loop": SHard("/g")}}))
    fid = rig.open("/virtual/c.h5")
    rig.expand(fid, "/g")
    flat = rig.flat(fid, "/g/loop")
    info = rig.model.paint_info(flat)
    assert info is not None
    assert info.state == RowState.CYCLE
    assert info.kind == Kind.CYCLE


# ---------------------------------------------------------------------------- review fixes
def test_failed_open_row_draws_the_error_and_the_file_icon(
    rig: Rig, ci_fixture_path: Callable[[str], Path]
) -> None:
    """A FILE_ERROR row has the error icon in the arrow slot and the file icon (error colour) in
    the kind slot, as ERROR group rows pair the error icon with a folder (review ui-14: two
    identical error icons)."""
    fid = rig.open(ci_fixture_path("bad_hdf4.hdf"))
    assert rig.model.file_kind(fid) == Kind.FILE_ERROR
    view = view_of(rig)
    view.clearFocus()
    width = view.visualRect(rig.model.index(0, 0)).width()
    image = paint_cell(view, 0, 0, width, ground=LIGHT.base)
    cell = QRect(0, 0, width, Space.ROW)
    arrow = pixels(image, arrow_rect(cell, 0))
    kind = pixels(image, icon_rect(cell, 0))
    assert arrow != kind
    assert any(_close(c, QColor(LIGHT.error), 40) for c in arrow)
    assert any(_close(c, QColor(LIGHT.error), 40) for c in kind)


def test_file_state_icons_in_the_badge_column(rig: Rig) -> None:
    """Contract 7.5: a changed or unresponsive file row shows the warning icon before its badge,
    a deleted or moved one the error icon (review spec-08: neither was drawn)."""
    rig.fake.add_synthetic("/virtual/s.h5", SGroup({"a": SDataset()}))
    fid = rig.open("/virtual/s.h5")
    view = view_of(rig)
    view.clearFocus()
    width = view.visualRect(rig.model.index(0, 1)).width()
    slot = QRect(Space.HALF, (Space.ROW - Space.ICON) // 2, Space.ICON, Space.ICON)
    states: tuple[tuple[Literal["changed", "gone"], str], ...] = (
        ("changed", LIGHT.warning),
        ("gone", LIGHT.error),
    )
    for state, colour in states:
        rig.fake.set_file_state(fid, state, plain_error("FileGoneError", "gone"))
        image = paint_cell(view, 0, 1, width, ground=LIGHT.base)
        assert any(_close(c, QColor(colour), 40) for c in pixels(image, slot)), state
    rig.fake.set_file_state(fid, "ok")
    image = paint_cell(view, 0, 1, width, ground=LIGHT.base)
    icon_colours = (QColor(LIGHT.warning), QColor(LIGHT.error))
    assert not any(_close(c, k, 40) for c in pixels(image, slot) for k in icon_colours)


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_accent_text_contrast_in_an_unfocused_selected_row(
    rig: Rig, icons_theme: Any, monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    """While the user types in the filter field the tree is not focused: the selected row's
    match span and a selected "Show links" row are drawn in selection_inactive_text, at least
    4.5:1 on selection_inactive (review ui-8: accent_fg gave 3.95:1 in the light theme); the
    match keeps its weight and underline [C8]."""
    from tinyh5.ui.tree import model as model_mod
    from tinyh5.ui.tree.filter import TreeFilter

    monkeypatch.setattr(model_mod, "NODE_ROW_CAP", 1_000)
    icons_theme.theme.set_preference(scheme)
    tokens = icons_theme.theme.tokens
    ground = QColor(tokens.selection_inactive)
    rig.fake.add_synthetic(
        "/virtual/m.h5", SGroup({"abcmatchxyz": SDataset(), "wide": SWide(1_500)})
    )
    fid = rig.open("/virtual/m.h5")
    view = view_of(rig)
    m = rig.model
    rig.expand(fid, "/wide")
    more = rig.flat(fid, "/wide") + 1_001
    assert m.index(more, 0).data(KIND_ROLE) == Kind.MORE_AFTER
    view.clearFocus()
    rig.qtbot.waitUntil(lambda: not view.hasFocus(), timeout=WAIT_MS)
    width = view.visualRect(m.index(0, 0)).width()
    cell = QRect(0, 0, width, Space.ROW)

    def strongest(flat: int, area: QRect) -> float:
        image = paint_cell(view, flat, 0, width, selected=True, ground=tokens.base)
        return max(contrast(c, ground) for c in pixels(image, area))

    left = text_left(cell, 2)
    assert strongest(more, QRect(left, 0, width - left, Space.ROW)) >= 4.5

    flt = TreeFilter(m)
    for _ in flt.start("match", None):
        pass
    m.apply_filter(flt.result)
    flat = m.flat_row_of(fid, "/abcmatchxyz")
    assert flat is not None
    assert m.index(flat, 0).data(MATCH_ROLE) == (3, 5)
    fm = QFontMetrics(ui_font())
    span_left = text_left(cell, 1) + fm.horizontalAdvance("abc")
    span = QRect(span_left, 0, QFontMetrics(ui_font()).horizontalAdvance("match"), Space.ROW)
    assert strongest(flat, span) >= 4.5
    m.apply_filter(None)

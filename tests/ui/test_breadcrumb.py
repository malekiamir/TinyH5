"""Breadcrumb path bar: segments, overflow, copy, edit mode (contract 4.9, 8.2)."""

from __future__ import annotations

import time
from collections.abc import Iterator

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QGuiApplication, QKeySequence
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLineEdit, QPushButton, QWidget
from pytestqt.qtbot import QtBot

from tests.timing import limit
from tests.ui.conftest import IconsTheme
from tests.ui.test_gauge import (
    focus_in_window,
    grabs_without_and_with_focus,
    popup_warnings,
    ring_pixels,
)
from tinyh5.ui.breadcrumb import (
    MAX_OVERFLOW_ITEMS,
    MAX_SEGMENT_TEXT_PX,
    BreadcrumbBar,
    normalize_path,
)
from tinyh5.ui.theme.tokens import Space

pytestmark = pytest.mark.gui

DEEP_LEVELS = 1_024


class Host:
    def __init__(self, qtbot: QtBot, bar: BreadcrumbBar, width: int) -> None:
        self.widget = QWidget()
        qtbot.addWidget(self.widget)
        layout = QHBoxLayout(self.widget)
        layout.setContentsMargins(Space.S1, Space.S1, Space.S1, Space.S1)
        layout.addWidget(bar)
        self.widget.resize(width, 48)
        self.widget.show()
        qtbot.waitUntil(lambda: bar.width() > 0, timeout=10_000)


@pytest.fixture
def make_bar(qtbot: QtBot, icons_theme: IconsTheme) -> Iterator[object]:
    hosts: list[Host] = []

    def make(width: int = 700, data_font: QFont | None = None) -> BreadcrumbBar:
        bar = BreadcrumbBar(icons_theme.icons, data_font=data_font)
        hosts.append(Host(qtbot, bar, width))
        return bar

    yield make
    for host in hosts:
        host.widget.close()


def _texts(bar: BreadcrumbBar) -> list[str]:
    return [b.text() for b in bar.segment_buttons()]


def _deep_path(levels: int = DEEP_LEVELS) -> str:
    return "/" + "/".join(f"level{i:04d}" for i in range(levels))


def test_normalize_path() -> None:
    assert normalize_path("") == "/"
    assert normalize_path("/") == "/"
    assert normalize_path("//a///b/") == "/a/b"
    assert normalize_path("a/b") == "/a/b"


def test_segments_of_a_short_path(make_bar) -> None:
    bar = make_bar()
    assert bar.objectName() == "breadcrumb"
    assert bar.accessibleName() == "Path"
    bar.set_location(7, "zoo.h5", "/dtypes/int32")
    assert _texts(bar) == ["zoo.h5", "dtypes", "int32"]
    assert [b.accessibleName() for b in bar.segment_buttons()] == [
        "Go to / in zoo.h5",
        "Go to /dtypes",
        "Go to /dtypes/int32",
    ]
    assert bar.visible_segments() == [0, 1, 2]
    assert bar.overflow_button() is None
    assert bar.location() == (7, "/dtypes/int32")
    assert bar.segment_count() == 3
    assert bar.copy_button().isEnabled()
    assert bar.copy_button().accessibleName() == "Copy path"
    buttons = bar.segment_buttons()
    assert all(b.focusPolicy() == Qt.FocusPolicy.StrongFocus for b in buttons)
    assert buttons[-1].font().weight() > buttons[0].font().weight()  # the current location
    xs = [b.geometry().x() for b in buttons]
    assert xs == sorted(xs)
    separators = [s for s in bar._separators if not s.isHidden()]
    assert len(separators) == 2
    assert all(s.icon_name() == "chevron_right" for s in separators)


def test_root_path_shows_only_the_file_segment(make_bar) -> None:
    bar = make_bar()
    for path in ("/", "", "//"):
        bar.set_location(1, "a.h5", path)
        assert _texts(bar) == ["a.h5"]
        assert bar.location() == (1, "/")


def test_segment_click_and_keyboard_emit(qtbot: QtBot, make_bar) -> None:
    bar = make_bar()
    bar.set_location(7, "zoo.h5", "/dtypes/int32")
    buttons = bar.segment_buttons()
    with qtbot.waitSignal(bar.segmentActivated, timeout=5_000) as blocker:
        qtbot.mouseClick(buttons[1], Qt.MouseButton.LeftButton)
    assert blocker.args == [(7, "/dtypes")]
    focus_in_window(qtbot, buttons[0])
    with qtbot.waitSignal(bar.segmentActivated, timeout=5_000) as blocker:
        qtbot.keyClick(buttons[0], Qt.Key.Key_Space)
    assert blocker.args == [(7, "/")]


@popup_warnings
def test_overflow_for_a_1024_level_path_renders_in_visible_work(qtbot: QtBot, make_bar) -> None:
    bar = make_bar(700)
    path = _deep_path()
    started = time.perf_counter()
    bar.set_location(3, "wide_group.h5", path)
    image = bar.grab()
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert not image.isNull()
    assert elapsed_ms <= limit(50, 250), f"{elapsed_ms:.1f} ms"
    visible = bar.visible_segments()
    assert visible[0] == 0
    assert visible[-1] == DEEP_LEVELS
    assert 2 <= len(visible) < 20
    assert visible[1:] == list(range(visible[1], DEEP_LEVELS + 1))  # a trailing run
    overflow = bar.overflow_button()
    assert overflow is not None
    assert overflow.isVisible()
    assert overflow.accessibleName() == "Hidden path segments"
    assert bar.hidden_segments() == range(1, visible[1])
    assert bar.pooled_buttons() <= len(visible) + 1, "buttons are made only for what is shown"
    assert _texts(bar)[-1] == f"level{DEEP_LEVELS - 1:04d}"
    last = bar.segment_buttons()[-1]
    assert last.accessibleName() == f"Go to {path}"
    assert last.geometry().right() <= bar._area.width()

    qtbot.mouseClick(overflow, Qt.MouseButton.LeftButton)
    menu = bar.overflow_menu()
    assert menu is not None
    qtbot.waitUntil(menu.isVisible, timeout=5_000)
    actions = menu.actions()
    hidden = len(bar.hidden_segments())
    assert hidden > MAX_OVERFLOW_ITEMS
    assert len(actions) == MAX_OVERFLOW_ITEMS + 1
    assert actions[0].text() == "level0000"
    note = actions[MAX_OVERFLOW_ITEMS // 2]
    assert not note.isEnabled()
    assert note.text() == f"… {hidden - MAX_OVERFLOW_ITEMS:,} more levels (use Go to Path)"
    assert actions[-1].text() == f"level{visible[1] - 2:04d}"
    with qtbot.waitSignal(bar.segmentActivated, timeout=5_000) as blocker:
        actions[2].trigger()
    assert blocker.args == [(3, "/level0000/level0001/level0002")]
    menu.close()

    started = time.perf_counter()  # warm: a different deep path in the same bar
    bar.set_location(3, "wide_group.h5", _deep_path(DEEP_LEVELS - 1))
    bar.grab()
    assert (time.perf_counter() - started) * 1000 <= limit(50, 250)


@popup_warnings
def test_overflow_menu_lists_every_hidden_segment_when_few(qtbot: QtBot, make_bar) -> None:
    bar = make_bar(420)
    bar.set_location(1, "f.h5", _deep_path(30))
    overflow = bar.overflow_button()
    assert overflow is not None
    bar._show_overflow_menu()
    menu = bar.overflow_menu()
    assert menu is not None
    texts = [a.text() for a in menu.actions()]
    assert texts == [f"level{i - 1:04d}" for i in bar.hidden_segments()]
    assert menu.actions()[0].toolTip() == "/level0000"
    menu.close()


@popup_warnings
def test_overflow_entries_keep_their_target_when_the_location_changes(
    qtbot: QtBot, make_bar
) -> None:
    bar = make_bar(420)
    bar.set_location(1, "f.h5", _deep_path(30))
    bar._show_overflow_menu()
    menu = bar.overflow_menu()
    assert menu is not None
    first = menu.actions()[0]
    bar.set_location(2, "g.h5", "/other/place")  # selection moved while the menu was open
    with qtbot.waitSignal(bar.segmentActivated, timeout=5_000) as blocker:
        first.trigger()
    assert blocker.args == [(1, "/level0000")]
    menu.close()


def test_resize_shows_more_segments(qtbot: QtBot, make_bar) -> None:
    bar = make_bar(420)
    bar.set_location(1, "f.h5", _deep_path(30))
    narrow = len(bar.visible_segments())
    bar.window().resize(1400, 48)
    qtbot.waitUntil(lambda: len(bar.visible_segments()) > narrow, timeout=10_000)
    bar.window().resize(5000, 48)
    qtbot.waitUntil(lambda: bar.overflow_button() is None, timeout=10_000)
    assert bar.visible_segments() == list(range(31))


def test_clear_hides_the_segments_and_disables_copy(make_bar) -> None:
    bar = make_bar()
    bar.set_location(7, "zoo.h5", _deep_path(40))
    assert bar.segment_buttons()
    bar.clear()
    assert bar.segment_buttons() == []
    assert all(b.isHidden() for b in bar._buttons)
    assert all(s.isHidden() for s in bar._separators)
    assert bar.overflow_button() is None
    assert bar._overflow.isHidden()
    assert not bar.copy_button().isEnabled()
    assert bar.location() is None
    assert bar.segment_count() == 0


def test_copy_path(qtbot: QtBot, make_bar) -> None:
    bar = make_bar()
    clipboard = QGuiApplication.clipboard()
    bar.set_location(7, "zoo.h5", "/dtypes/int32")
    clipboard.setText("before")
    bar.copy_path()
    assert clipboard.text() == "/dtypes/int32"
    clipboard.setText("before")
    qtbot.mouseClick(bar.copy_button(), Qt.MouseButton.LeftButton)
    assert clipboard.text() == "/dtypes/int32"
    bar.clear()
    clipboard.setText("untouched")
    bar.copy_path()
    assert clipboard.text() == "untouched"


def test_edit_mode_enter_and_escape(qtbot: QtBot, make_bar, icons_theme: IconsTheme) -> None:
    font = QFont("Menlo")
    font.setPointSizeF(11.5)
    bar = make_bar(data_font=font)
    bar.set_location(7, "zoo.h5", "/dtypes/int32")
    focus_in_window(qtbot, bar.segment_buttons()[0])
    entered: list[object] = []
    bar.pathEntered.connect(entered.append)

    bar.begin_edit()
    edit = bar.line_edit()
    assert bar.is_editing()
    assert edit.isVisible()
    assert not bar._area.isVisible()
    assert edit.text() == "/dtypes/int32"
    assert edit.selectedText() == "/dtypes/int32"
    assert edit.font().family() == font.family()
    assert edit.accessibleName() == "Go to path"
    qtbot.waitUntil(edit.hasFocus, timeout=10_000)
    qtbot.keyClick(edit, Qt.Key.Key_Escape)
    assert not bar.is_editing()
    assert not edit.isVisible()
    assert _texts(bar) == ["zoo.h5", "dtypes", "int32"]
    assert entered == []

    bar.begin_edit()
    qtbot.waitUntil(edit.hasFocus, timeout=10_000)
    qtbot.keyClicks(edit, "/groups/g1")  # replaces the selected text
    with qtbot.waitSignal(bar.pathEntered, timeout=5_000) as blocker:
        qtbot.keyClick(edit, Qt.Key.Key_Return)
    assert blocker.args == [(7, "/groups/g1")]
    assert not bar.is_editing()
    assert bar.segment_buttons()[0].isVisible()

    bar.begin_edit()  # an empty entry goes to the root
    edit.clear()
    with qtbot.waitSignal(bar.pathEntered, timeout=5_000) as blocker:
        qtbot.keyClick(edit, Qt.Key.Key_Return)
    assert blocker.args == [(7, "/")]


def test_edit_mode_without_a_selection(qtbot: QtBot, make_bar) -> None:
    bar = make_bar()
    bar.begin_edit()  # no file at all: nothing to edit
    assert not bar.is_editing()
    bar.set_location(4, "a.h5", "/x")
    bar.clear()
    bar.begin_edit()  # still targets the last file, from the root
    assert bar.is_editing()
    assert bar.line_edit().text() == "/"
    with qtbot.waitSignal(bar.pathEntered, timeout=5_000) as blocker:
        bar.line_edit().setText("/y")
        bar.line_edit().returnPressed.emit()
    assert blocker.args == [(4, "/y")]
    bar.set_edit_file(None)
    bar.begin_edit()
    assert not bar.is_editing()
    bar.set_location(4, "a.h5", "/x")
    bar.begin_edit()
    bar.clear()  # clearing ends edit mode without emitting
    assert not bar.is_editing()


def test_tab_away_cancels_edit_mode(qtbot: QtBot, make_bar) -> None:
    bar = make_bar()
    bar.set_location(7, "zoo.h5", "/dtypes")
    focus_in_window(qtbot, bar.segment_buttons()[0])
    bar.begin_edit()
    qtbot.waitUntil(bar.line_edit().hasFocus, timeout=10_000)
    bar.copy_button().setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(lambda: not bar.is_editing(), timeout=10_000)


def test_unicode_and_non_utf8_names(qtbot: QtBot, make_bar) -> None:
    bar = make_bar(900)
    bar.set_location(3, "données é 数据.h5", "/grp\udcff/数据")
    assert _texts(bar) == ["données é 数据.h5", "grp\\xff", "数据"]
    with qtbot.waitSignal(bar.segmentActivated, timeout=5_000) as blocker:
        qtbot.mouseClick(bar.segment_buttons()[1], Qt.MouseButton.LeftButton)
    assert blocker.args == [(3, "/grp\udcff")]  # the real path, not the escaped text
    bar.copy_path()
    assert QGuiApplication.clipboard().text() == "/grp\\xff/数据"


def test_long_names_are_elided_with_the_full_path_in_the_tooltip(make_bar) -> None:
    bar = make_bar(900)
    name = "x" * 255
    bar.set_location(1, "f.h5", f"/{name}/leaf")
    button = bar.segment_buttons()[1]
    assert "…" in button.text()
    assert button.toolTip() == f"/{name}"
    assert button.width() <= MAX_SEGMENT_TEXT_PX + 4 * Space.S2


def test_a_huge_name_is_measured_shortened(make_bar) -> None:
    """Segments are measured from at most ``DISPLAY_TEXT_MAX`` characters: ``horizontalAdvance``
    and ``elidedText`` over a 100,001-character name cost 87 ms per location change (review
    conc-5). Tooltip and accessible name keep the whole path."""
    from tinyh5.ui.inspector.overview import DISPLAY_TEXT_MAX

    bar = make_bar(900)
    name = "n" + "a" * 100_000
    t0 = time.perf_counter()
    bar.set_location(1, "f.h5", f"/{name}")
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    button = bar.segment_buttons()[1]
    assert len(button.text()) <= DISPLAY_TEXT_MAX
    assert button.toolTip() == f"/{name}"
    assert button.accessibleName() == f"Go to /{name}"
    assert elapsed_ms <= limit(20, 100), f"set_location took {elapsed_ms:.1f} ms"


def test_a_narrow_bar_elides_the_last_segment(make_bar) -> None:
    bar = make_bar(220)
    bar.set_location(1, "file.h5", "/" + "a_rather_long_group_name_" * 4)
    assert bar.overflow_button() is None
    texts = _texts(bar)
    assert texts[0] == "file.h5"
    assert texts[1].count("…") == 1
    last = bar.segment_buttons()[-1]
    assert last.geometry().right() <= bar._area.width()


def test_segment_buttons_paint_a_focus_ring(
    qtbot: QtBot, make_bar, icons_theme: IconsTheme
) -> None:
    bar = make_bar()
    bar.set_location(7, "zoo.h5", "/dtypes")
    button = bar.segment_buttons()[1]
    without, with_focus = grabs_without_and_with_focus(qtbot, button)
    assert ring_pixels(without, with_focus, icons_theme.theme.tokens.window) >= 20
    copy = bar.copy_button()
    without, with_focus = grabs_without_and_with_focus(qtbot, copy)
    assert ring_pixels(without, with_focus, icons_theme.theme.tokens.window) >= 20


# ---------------------------------------------------------------------------- review fixes
@popup_warnings
def test_ampersands_in_names_are_text_not_mnemonics(qtbot: QtBot, make_bar) -> None:
    """'&' in a file or object name is shown as is: Qt would drop it and underline the next
    character (review ui-5: "names & co.h5" > "R&D" > "a&&b" read "names _co.h5" > "RD" >
    "a&b"), and register an Alt mnemonic on Windows and Linux."""
    bar = make_bar(900)
    bar.set_location(1, "names & co.h5", "/R&D/a&&b")
    labels = ["names & co.h5", "R&D", "a&&b"]
    buttons = bar.segment_buttons()
    assert len(buttons) == len(labels)
    for button, label in zip(buttons, labels, strict=True):
        assert QKeySequence.mnemonic(button.text()).isEmpty(), button.text()
        assert button.text().replace("&&", "&") == label
    assert [b.toolTip() for b in buttons[1:]] == ["/R&D", "/R&D/a&&b"]

    narrow = make_bar(420)
    names = [f"g&{i}" for i in range(30)]
    narrow.set_location(1, "f.h5", "/" + "/".join(names))
    narrow._show_overflow_menu()
    menu = narrow.overflow_menu()
    assert menu is not None
    actions = menu.actions()
    assert len(actions) == len(narrow.hidden_segments())
    for action, index in zip(actions, narrow.hidden_segments(), strict=True):
        assert QKeySequence.mnemonic(action.text()).isEmpty(), action.text()
        assert action.text().replace("&&", "&") == names[index - 1]
    menu.close()


def test_go_to_path_returns_to_the_shown_object_exactly(qtbot: QtBot, make_bar) -> None:
    """Enter on the pre-filled path goes back to the same object, also when its name has
    control characters (shown escaped) or spaces at its ends (review ui-9: '/tab\\tname' went
    to '/' with "Nothing exists", a dataset named three spaces to the file root)."""
    bar = make_bar()
    edit = bar.line_edit()
    for path in ("/tab\tname", "/   ", "/grp\udcff/x", "/a/ b ", "/line\nbreak"):
        bar.set_location(7, "f.h5", path)
        bar.begin_edit()
        with qtbot.waitSignal(bar.pathEntered, timeout=5_000) as blocker:
            edit.returnPressed.emit()
        assert blocker.args == [(7, path)], repr(path)


def test_go_to_path_edits_keep_the_real_names_they_start_with(qtbot: QtBot, make_bar) -> None:
    """Components the user kept from the pre-filled path are the real names; typed ones are
    taken as typed, without line breaks or spaces around the whole path."""
    bar = make_bar()
    edit = bar.line_edit()
    bar.set_location(7, "f.h5", "/tab\tname/x")
    cases = (
        ("/tab\\tname/child", "/tab\tname/child"),  # kept the escaped name, typed a child
        ("  /dtypes/int32 ", "/dtypes/int32"),
        ("/dtypes\n", "/dtypes"),
        ("", "/"),
    )
    for typed, expected in cases:
        bar.begin_edit()
        edit.setText(typed)
        with qtbot.waitSignal(bar.pathEntered, timeout=5_000) as blocker:
            edit.returnPressed.emit()
        assert blocker.args == [(7, expected)], repr(typed)


def test_tab_order_follows_the_segments(qtbot: QtBot, icons_theme: IconsTheme) -> None:
    """Tab walks the bar left to right: the file segment, the overflow button, the shown
    segments, then Copy path, also for buttons made after the bar was shown (review ui-4: new
    buttons joined the window's focus chain at its end, after every other pane)."""
    host = QWidget()
    qtbot.addWidget(host)
    before = QLineEdit(host)
    bar = BreadcrumbBar(icons_theme.icons, parent=host)
    after = QPushButton("after", host)
    layout = QHBoxLayout(host)
    for widget in (before, bar, after):
        layout.addWidget(widget)
    host.resize(700, 48)
    host.show()
    qtbot.waitUntil(lambda: bar.width() > 0, timeout=10_000)

    def tab_from(start: QWidget, steps: int) -> list[QWidget | None]:
        focus_in_window(qtbot, start)
        seen: list[QWidget | None] = []
        for _ in range(steps):
            focused = QApplication.focusWidget()
            assert focused is not None
            qtbot.keyClick(focused, Qt.Key.Key_Tab)
            seen.append(QApplication.focusWidget())
        return seen

    bar.set_location(1, "f.h5", "/a")
    bar.set_location(1, "f.h5", "/a/b/c")  # two more pooled buttons, made while shown
    buttons = bar.segment_buttons()
    assert len(buttons) == 4
    assert tab_from(before, 6) == [*buttons, bar.copy_button(), after]

    bar.set_location(1, "f.h5", _deep_path(40))  # overflow button after the file segment
    buttons = bar.segment_buttons()
    overflow = bar.overflow_button()
    assert overflow is not None
    expected = [buttons[0], overflow, *buttons[1:], bar.copy_button(), after]
    assert tab_from(before, len(expected)) == expected
    host.close()

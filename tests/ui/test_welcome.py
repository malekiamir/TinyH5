"""WelcomePage (contract 4.8, 8.2): texts and buttons, recent entries with the missing state
and Remove (button and Delete/Backspace), the empty-list text, the drop highlight and the
last-crash banner."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tinyh5.services.recent import RecentEntry
from tinyh5.ui.center.welcome import (
    CONTENT_MAX_WIDTH,
    CRASH_MESSAGE,
    DROP_TEXT,
    EMPTY_RECENT,
    SUBTITLE,
    WelcomePage,
)
from tinyh5.ui.theme.tokens import LIGHT

pytestmark = pytest.mark.gui

WAIT_MS = 10_000

ENTRIES = (
    RecentEntry("/data/run1/data.h5", True),
    RecentEntry("/data/gone/old.h5", False),
    RecentEntry("/Volumes/slow/share/unknown.h5", None),
    RecentEntry("/tmp/a folder/données é 数据.h5", True),
)


@pytest.fixture
def page(qtbot: QtBot, icons_theme) -> WelcomePage:
    page = WelcomePage(icons_theme.theme, icons_theme.icons)
    qtbot.addWidget(page)
    page.resize(900, 900)
    page.show()
    return page


def _activate(qtbot: QtBot, page: WelcomePage) -> None:
    page.activateWindow()
    qtbot.waitUntil(page.isActiveWindow, timeout=WAIT_MS)


def test_texts_and_buttons(page: WelcomePage, qtbot: QtBot) -> None:
    assert page.objectName() == "welcomePage"
    assert page.title.text() == "TinyH5"
    assert page.subtitle.text() == SUBTITLE == "Open any HDF5 file, browse it and inspect it."
    assert page.title.font().pointSizeF() > page.subtitle.font().pointSizeF() + 6
    assert page.open_button.text() == "Open File..."
    assert page.sample_button.text() == "Open Sample File"
    assert page.open_button.toolTip().startswith("Open File... (")
    page.set_shortcut_hint("⌘O")
    assert page.open_button.toolTip() == "Open File... (⌘O)"
    with qtbot.waitSignal(page.openRequested, timeout=WAIT_MS):
        page.open_button.click()
    with qtbot.waitSignal(page.openSampleRequested, timeout=WAIT_MS):
        page.sample_button.click()
    assert page.drop_target.label.text() == DROP_TEXT == "Drop HDF5 files here"
    assert page.drop_target.icon.icon_name() == "inbox"


def test_primary_button_is_accent_filled(page: WelcomePage) -> None:
    image = page.open_button.grab().toImage()
    inside = image.pixelColor(page.open_button.INSET + 3, image.height() // 2)
    assert inside.name() == LIGHT.accent  # the fill, left of the label


def test_content_column_is_at_most_560_px(page: WelcomePage, qtbot: QtBot) -> None:
    page.resize(1400, 900)
    qtbot.waitUntil(lambda: page.column.width() > 0, timeout=WAIT_MS)
    assert page.column.maximumWidth() == CONTENT_MAX_WIDTH == 560
    assert page.column.width() <= CONTENT_MAX_WIDTH


def test_empty_recent_list_text(page: WelcomePage) -> None:
    assert page.recent_rows() == []
    assert page.empty_recent.isVisibleTo(page)
    assert page.empty_recent.text() == EMPTY_RECENT == "Files you open appear here."
    page.set_recent(ENTRIES)
    assert not page.empty_recent.isVisibleTo(page)
    page.set_recent(())
    assert page.empty_recent.isVisibleTo(page)


def test_recent_entries_and_the_missing_state(page: WelcomePage) -> None:
    page.set_recent(ENTRIES)
    rows = page.recent_rows()
    assert [r.name_text for r in rows] == ["data.h5", "old.h5", "unknown.h5", "données é 数据.h5"]
    assert rows[0].folder_text == "/data/run1"
    assert [r.missing for r in rows] == [False, True, False, False]
    present, missing, unknown, unicode_row = rows
    assert missing.name.role() == "disabled_text"
    assert missing.tag.isVisibleTo(missing)
    assert missing.tag.text() == "Missing"
    assert missing.remove.isVisibleTo(missing)
    assert missing.accessibleName() == "old.h5, missing"
    assert unknown.name.role() == "text"  # not answered yet: shown normally
    assert not unknown.tag.isVisibleTo(unknown)
    assert not present.tag.isVisibleTo(present)
    assert present.accessibleName() == "data.h5"
    assert unicode_row.folder_text == "/tmp/a folder"
    assert present.remove.accessibleName() == "Remove data.h5 from recent files"


def test_folder_is_elided_in_the_middle(page: WelcomePage, qtbot: QtBot) -> None:
    long_folder = "/" + "/".join(f"segment{i:02d}" for i in range(40))
    page.set_recent([RecentEntry(f"{long_folder}/file.h5", True)])
    row = page.recent_rows()[0]
    qtbot.waitUntil(lambda: row.folder.width() > 300, timeout=WAIT_MS)
    shown = row.folder.shown()
    assert "…" in shown
    assert shown.startswith("/segment00")
    assert shown.endswith("segment39")


def test_remove_button_and_delete_and_backspace(page: WelcomePage, qtbot: QtBot) -> None:
    page.set_recent(ENTRIES)
    removed: list[str] = []
    page.removeRecentRequested.connect(removed.append)
    missing = page.recent_rows()[1]
    missing.remove.click()
    assert removed == ["/data/gone/old.h5"]
    _activate(qtbot, page)
    first = page.recent_rows()[0]
    first.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(first.hasFocus, timeout=WAIT_MS)
    assert first.remove.isVisibleTo(first)  # shown on the focused entry
    qtbot.keyClick(first, Qt.Key.Key_Delete)
    assert removed[-1] == "/data/run1/data.h5"
    qtbot.keyClick(page.recent_rows()[2], Qt.Key.Key_Backspace)
    assert removed[-1] == "/Volumes/slow/share/unknown.h5"


def test_return_and_click_open_a_recent_entry(page: WelcomePage, qtbot: QtBot) -> None:
    page.set_recent(ENTRIES)
    opened: list[str] = []
    page.openRecentRequested.connect(opened.append)
    rows = page.recent_rows()
    qtbot.keyClick(rows[0], Qt.Key.Key_Return)
    qtbot.mouseClick(rows[3], Qt.MouseButton.LeftButton)
    assert opened == ["/data/run1/data.h5", "/tmp/a folder/données é 数据.h5"]


def test_arrow_keys_move_between_entries(page: WelcomePage, qtbot: QtBot) -> None:
    page.set_recent(ENTRIES)
    _activate(qtbot, page)
    rows = page.recent_rows()
    rows[0].setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(rows[0].hasFocus, timeout=WAIT_MS)
    qtbot.keyClick(rows[0], Qt.Key.Key_Down)
    assert QApplication.focusWidget() is rows[1]
    qtbot.keyClick(rows[1], Qt.Key.Key_Up)
    assert QApplication.focusWidget() is rows[0]


def test_focused_entry_paints_the_focus_ring(page: WelcomePage, qtbot: QtBot) -> None:
    page.set_recent(ENTRIES)
    _activate(qtbot, page)
    row = page.recent_rows()[0]
    before = row.grab().toImage()
    row.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(row.hasFocus, timeout=WAIT_MS)
    after = row.grab().toImage()
    ring = QColor(LIGHT.focus_ring)
    changed = sum(
        1
        for y in range(after.height())
        for x in (0, 1)
        if after.pixelColor(x, y) != before.pixelColor(x, y)
        and abs(after.pixelColor(x, y).blue() - ring.blue()) < 60
    )
    assert changed >= 20


def test_drop_highlight(page: WelcomePage, qtbot: QtBot) -> None:
    target = page.drop_target
    assert not target.active()
    assert target.border_color() == LIGHT.control_border
    assert target.label.role() == "secondary_text"
    page.set_drag_active(True)
    assert target.active()
    assert target.border_color() == LIGHT.accent
    assert target.label.role() == "accent_fg"
    assert target.label.color() == LIGHT.accent_fg
    image = target.grab().toImage()
    accent = QColor(LIGHT.accent)
    edge = [image.pixelColor(x, image.height() // 2) for x in range(3)]
    assert any(abs(c.blue() - accent.blue()) < 40 and c.red() < 120 for c in edge)
    page.set_drag_active(False)
    assert target.border_color() == LIGHT.control_border


def test_last_crash_banner(page: WelcomePage, qtbot: QtBot) -> None:
    banner = page.crash_banner
    assert not banner.isVisibleTo(page)
    page.set_last_crash("/logs/last-crash.log")
    assert banner.isVisibleTo(page)
    assert banner.message() == CRASH_MESSAGE == "TinyH5 closed unexpectedly last time."
    assert banner.severity == "warning"
    show_log, dismiss = banner.buttons()
    assert (show_log.text(), dismiss.text()) == ("Show Log", "Dismiss")
    with qtbot.waitSignal(page.showLogsRequested, timeout=WAIT_MS):
        show_log.click()
    dismiss.click()
    assert not banner.isVisibleTo(page)
    page.set_last_crash(None)
    assert not banner.isVisibleTo(page)
    assert page.last_crash() is None


def test_set_recent_keeps_focus_on_the_same_entry(page: WelcomePage, qtbot: QtBot) -> None:
    page.set_recent(ENTRIES)
    _activate(qtbot, page)
    page.recent_rows()[2].setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(page.recent_rows()[2].hasFocus, timeout=WAIT_MS)
    page.set_recent((ENTRIES[1], ENTRIES[2]))  # the stat probe answered
    rows = page.recent_rows()
    assert rows[1].entry.path == ENTRIES[2].path
    qtbot.waitUntil(rows[1].hasFocus, timeout=WAIT_MS)


def test_windows_paths_split_into_name_and_folder(page: WelcomePage) -> None:
    page.set_recent([RecentEntry("C:\\Users\\amir\\runs\\data.h5", None)])
    row = page.recent_rows()[0]
    assert row.name_text == "data.h5"
    assert row.folder_text == "C:\\Users\\amir\\runs"

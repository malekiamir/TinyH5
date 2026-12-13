"""The center's Data | Plot | Summary | Image tab bar on its own (M3 contract 4.5.5, 8.2; M4
contract 4.5.1, 8.2; M5a contract 4.5 #1, 8.2): Plot in the middle, ``tabChosen`` for user
choices only, its names and tooltips, and switching by keyboard; the fourth tab, Image, hidden by
default and shown by ``set_image_available``, refused by ``set_tab`` while hidden, skipped by the
arrow keys, and hidden while shown without a ``tabChosen`` (the bar moves to Data). The window's
use of it (tabs only for datasets, the choice persisted, Summary inspecting only when shown) is
tested in ``test_main_window.py``."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tinyh5.ui.center.tabs import IMAGE_TAB_TIP, TAB_TEXTS, TAB_TIPS, CenterTabs

pytestmark = pytest.mark.gui


@pytest.fixture
def tabs(qtbot: QtBot) -> Iterator[CenterTabs]:
    host = QWidget()
    qtbot.addWidget(host)
    layout = QVBoxLayout(host)
    before = QLineEdit(host)
    before.setObjectName("before")
    bar = CenterTabs(host)
    layout.addWidget(before)
    layout.addWidget(bar)
    host.resize(400, 120)
    host.show()
    qtbot.waitExposed(host)
    yield bar
    host.close()


def _chosen(bar: CenterTabs) -> list[object]:
    seen: list[object] = []
    bar.tabChosen.connect(seen.append)
    return seen


def test_four_tabs_with_their_names(tabs: CenterTabs) -> None:
    assert tabs.objectName() == "centerTabs"
    assert tabs.accessibleName() == "Dataset views"  # unchanged by M4 (4.5.1) and M5a
    assert tabs.count() == 4
    assert [tabs.tabText(i) for i in range(4)] == ["Data", "Plot", "Summary", "Image"]
    assert [tabs.tabData(i) for i in range(4)] == ["data", "plot", "summary", "image"]
    assert TAB_TEXTS == {"data": "Data", "plot": "Plot", "summary": "Summary", "image": "Image"}
    assert [tabs.tabToolTip(i) for i in range(4)] == [
        "Show the dataset's data",
        "Show the dataset's plot",
        "Show the dataset's summary",
        "Show the dataset as an image",
    ]
    assert IMAGE_TAB_TIP == TAB_TIPS["image"] == "Show the dataset as an image"
    assert list(TAB_TIPS) == list(TAB_TEXTS)
    assert tabs.tab() == "data"  # Data is the default (7 #1)
    assert tabs.focusPolicy() & Qt.FocusPolicy.TabFocus
    # the fourth tab is hidden by default (M5a 4.5 #1): the bar shows three
    assert [tabs.isTabVisible(i) for i in range(4)] == [True, True, True, False]
    assert not tabs.image_available()
    assert tabs.tabs() == ("data", "plot", "summary")
    assert tabs.tabRect(3).isEmpty()


def test_set_tab_shows_without_emitting(tabs: CenterTabs) -> None:
    seen = _chosen(tabs)
    tabs.set_tab("summary")
    assert tabs.tab() == "summary"
    assert tabs.currentIndex() == 2
    tabs.set_tab("summary")  # unchanged: nothing happens
    tabs.set_tab("plot")
    assert tabs.tab() == "plot"
    assert tabs.currentIndex() == 1
    tabs.set_tab("data")
    assert tabs.tab() == "data"
    assert seen == []
    with pytest.raises(ValueError, match="unknown dataset tab"):
        tabs.set_tab("graph")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Image tab is hidden"):
        tabs.set_tab("image")  # hidden: refused (M5a 4.5 #1)
    assert tabs.tab() == "data"
    tabs.set_image_available(True)
    tabs.set_tab("image")
    assert tabs.tab() == "image"
    assert tabs.currentIndex() == 3
    assert seen == []


def test_a_click_chooses_a_tab(qtbot: QtBot, tabs: CenterTabs) -> None:
    seen = _chosen(tabs)
    qtbot.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(2).center())
    assert seen == ["summary"]
    assert tabs.tab() == "summary"
    qtbot.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(2).center())
    assert seen == ["summary"]  # the shown tab again: no new choice
    qtbot.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(1).center())
    assert seen == ["summary", "plot"]
    assert tabs.tab() == "plot"
    qtbot.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(0).center())
    assert seen == ["summary", "plot", "data"]


def test_keyboard_reaches_the_bar_and_switches_tabs(qtbot: QtBot, tabs: CenterTabs) -> None:
    seen = _chosen(tabs)
    host = tabs.parentWidget()
    assert host is not None
    before = host.findChild(QLineEdit, "before")
    assert before is not None
    before.setFocus()
    qtbot.waitUntil(before.hasFocus, timeout=10_000)
    qtbot.keyClick(before, Qt.Key.Key_Tab)  # Tab reaches the bar (6.2: tree -> tab bar)
    qtbot.waitUntil(tabs.hasFocus, timeout=10_000)
    qtbot.keyClick(tabs, Qt.Key.Key_Right)
    assert seen == ["plot"]
    assert tabs.tab() == "plot"
    qtbot.keyClick(tabs, Qt.Key.Key_Right)
    assert seen == ["plot", "summary"]
    assert tabs.tab() == "summary"
    qtbot.keyClick(tabs, Qt.Key.Key_Right)  # no tab after Summary: nothing
    assert seen == ["plot", "summary"]
    qtbot.keyClick(tabs, Qt.Key.Key_Left)
    qtbot.keyClick(tabs, Qt.Key.Key_Left)
    assert seen == ["plot", "summary", "plot", "data"]
    assert tabs.tab() == "data"


def test_the_image_tab_is_shown_only_while_available(qtbot: QtBot, tabs: CenterTabs) -> None:
    """M5a 4.5 #1, 7 #1: ``set_image_available`` shows and hides the fourth tab without moving
    the other three and without a ``tabChosen``; a click on the shown Image tab chooses it."""
    seen = _chosen(tabs)
    rects = [tabs.tabRect(i) for i in range(3)]
    tabs.set_image_available(True)
    assert tabs.image_available()
    assert tabs.isTabVisible(3)
    assert tabs.tabs() == ("data", "plot", "summary", "image")
    assert [tabs.tabRect(i) for i in range(3)] == rects  # a tab at the end moves none
    assert not tabs.tabRect(3).isEmpty()
    tabs.set_image_available(True)  # unchanged: nothing happens
    assert seen == []
    qtbot.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(3).center())
    assert seen == ["image"]
    assert tabs.tab() == "image"
    tabs.set_image_available(False)
    assert not tabs.image_available()
    assert tabs.tabs() == ("data", "plot", "summary")
    assert [tabs.tabRect(i) for i in range(3)] == rects


def test_hiding_the_shown_image_tab_moves_to_data_silently(tabs: CenterTabs) -> None:
    """Hiding is the window's decision (a dataset without an Image tab), never a user's choice:
    the bar moves to Data (Qt alone would pick Summary, the previous visible tab) and emits no
    ``tabChosen``; the setting the window keeps is its own (4.5 #6)."""
    seen = _chosen(tabs)
    tabs.set_image_available(True)
    tabs.set_tab("image")
    tabs.set_image_available(False)
    assert tabs.tab() == "data"
    assert tabs.currentIndex() == 0
    assert seen == []
    tabs.set_image_available(True)  # shown again: Data stays the tab shown
    assert tabs.tab() == "data"
    tabs.set_tab("summary")
    tabs.set_image_available(False)  # not the tab shown: nothing moves
    assert tabs.tab() == "summary"
    assert seen == []


def test_a_hidden_image_tab_made_current_is_not_a_choice(tabs: CenterTabs) -> None:
    """Qt lets ``setCurrentIndex`` pick a hidden tab: the bar puts back the tab shown before
    and emits nothing, so a hidden Image tab is never shown or chosen."""
    seen = _chosen(tabs)
    tabs.set_tab("plot")
    tabs.setCurrentIndex(3)
    assert tabs.tab() == "plot"
    assert seen == []
    tabs.setCurrentIndex(2)  # a visible tab: a choice, as a click is
    assert seen == ["summary"]
    tabs.setCurrentIndex(3)
    assert tabs.tab() == "summary"
    assert seen == ["summary"]


def test_the_arrow_keys_skip_a_hidden_image_tab(qtbot: QtBot, tabs: CenterTabs) -> None:
    seen = _chosen(tabs)
    tabs.setFocus()
    qtbot.waitUntil(tabs.hasFocus, timeout=10_000)
    tabs.set_tab("summary")
    qtbot.keyClick(tabs, Qt.Key.Key_Right)  # the hidden Image tab: nothing
    assert tabs.tab() == "summary"
    assert seen == []
    tabs.set_image_available(True)
    qtbot.keyClick(tabs, Qt.Key.Key_Right)
    assert seen == ["image"]
    assert tabs.tab() == "image"
    qtbot.keyClick(tabs, Qt.Key.Key_Right)  # no tab after Image
    qtbot.keyClick(tabs, Qt.Key.Key_Left)
    assert seen == ["image", "summary"]


# =================================================================================== Milestone 5b
def test_a_table_has_no_image_tab(tabs: CenterTabs) -> None:
    """``set_tabs_for("table")`` (5b 4.5 #5): Data, Plot and Summary only; the Image tab stays
    hidden whatever ``set_image_available`` says, and the bar moves from Image to Data without
    ``tabChosen``; back to ``"dataset"`` the Image tab shows again when the dataset qualifies."""
    seen = _chosen(tabs)
    assert tabs.tabs_kind() == "dataset"
    tabs.set_image_available(True)
    tabs.set_tab("image")
    tabs.set_tabs_for("table")
    assert tabs.tabs_kind() == "table"
    assert tabs.tabs() == ("data", "plot", "summary")
    assert tabs.tab() == "data"
    assert not tabs.image_available()
    tabs.set_image_available(True)  # a window that asks anyway: still no Image for a table
    assert not tabs.image_available()
    with pytest.raises(ValueError, match="hidden"):
        tabs.set_tab("image")
    tabs.set_tabs_for("dataset")
    assert tabs.tabs() == ("data", "plot", "summary", "image")
    tabs.set_image_available(False)
    tabs.set_tabs_for("table")
    tabs.set_tabs_for("dataset")
    assert tabs.tabs() == ("data", "plot", "summary")
    assert seen == []
    with pytest.raises(ValueError, match="unknown tab set"):
        tabs.set_tabs_for("image")  # type: ignore[arg-type]

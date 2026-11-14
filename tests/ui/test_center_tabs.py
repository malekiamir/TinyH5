"""The center's Data | Plot | Summary tab bar on its own (M3 contract 4.5.5, 8.2; M4 contract
4.5.1, 8.2): three tabs with Plot in the middle, ``tabChosen`` for user choices only, its names
and tooltips, and switching by keyboard. The window's use of it (tabs only for datasets, the
choice persisted, Summary inspecting only when shown) is tested in ``test_main_window.py``."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tinyh5.ui.center.tabs import TAB_TEXTS, CenterTabs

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


def test_three_tabs_with_their_names(tabs: CenterTabs) -> None:
    assert tabs.objectName() == "centerTabs"
    assert tabs.accessibleName() == "Dataset views"  # unchanged by M4 (4.5.1)
    assert tabs.count() == 3
    assert [tabs.tabText(i) for i in range(3)] == ["Data", "Plot", "Summary"]
    assert [tabs.tabData(i) for i in range(3)] == ["data", "plot", "summary"]
    assert TAB_TEXTS == {"data": "Data", "plot": "Plot", "summary": "Summary"}
    assert [tabs.tabToolTip(i) for i in range(3)] == [
        "Show the dataset's data",
        "Show the dataset's plot",
        "Show the dataset's summary",
    ]
    assert tabs.tab() == "data"  # Data is the default (7 #1)
    assert tabs.focusPolicy() & Qt.FocusPolicy.TabFocus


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
        tabs.set_tab("image")  # type: ignore[arg-type]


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

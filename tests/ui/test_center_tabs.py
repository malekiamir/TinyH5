"""The center's Data | Summary tab bar on its own (M3 contract 4.5.5, 8.2): two tabs,
``tabChosen`` for user choices only, its names, and switching by keyboard. The window's use of
it (tabs only for datasets, the choice persisted, Summary inspecting only when shown) is tested
in ``test_main_window.py``."""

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


def test_two_tabs_with_their_names(tabs: CenterTabs) -> None:
    assert tabs.objectName() == "centerTabs"
    assert tabs.accessibleName() == "Dataset views"
    assert tabs.count() == 2
    assert [tabs.tabText(i) for i in range(2)] == ["Data", "Summary"]
    assert [tabs.tabData(i) for i in range(2)] == ["data", "summary"]
    assert TAB_TEXTS == {"data": "Data", "summary": "Summary"}
    assert tabs.tab() == "data"  # Data is the default (7 #1)
    assert tabs.focusPolicy() & Qt.FocusPolicy.TabFocus


def test_set_tab_shows_without_emitting(tabs: CenterTabs) -> None:
    seen = _chosen(tabs)
    tabs.set_tab("summary")
    assert tabs.tab() == "summary"
    assert tabs.currentIndex() == 1
    tabs.set_tab("summary")  # unchanged: nothing happens
    tabs.set_tab("data")
    assert tabs.tab() == "data"
    assert seen == []
    with pytest.raises(ValueError, match="unknown dataset tab"):
        tabs.set_tab("plot")  # type: ignore[arg-type]


def test_a_click_chooses_a_tab(qtbot: QtBot, tabs: CenterTabs) -> None:
    seen = _chosen(tabs)
    qtbot.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(1).center())
    assert seen == ["summary"]
    assert tabs.tab() == "summary"
    qtbot.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(1).center())
    assert seen == ["summary"]  # the shown tab again: no new choice
    qtbot.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(0).center())
    assert seen == ["summary", "data"]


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
    assert seen == ["summary"]
    assert tabs.tab() == "summary"
    qtbot.keyClick(tabs, Qt.Key.Key_Right)  # no tab after Summary: nothing
    assert seen == ["summary"]
    qtbot.keyClick(tabs, Qt.Key.Key_Left)
    assert seen == ["summary", "data"]
    assert tabs.tab() == "data"

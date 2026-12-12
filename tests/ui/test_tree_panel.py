"""TreePanel (contract 4.6 panel, 8.2): filter field, state page around the view, footer; the
"No files open" empty state with the Open action, partial and degraded footer texts, focus.
Milestone 5b (contract 4.5 #1, 8.2): the "Search whole file for “q”" button under the filter,
``searchRequested`` on its click and on Shift+Return, ``set_search_available``."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests.fakes.browse import SDataset, SGroup, SWide
from tests.ui.test_gauge import focus_in_window
from tests.ui.test_tree_model import WAIT_MS, Rig
from tinyh5.ui.tree.delegate import TreeDelegate
from tinyh5.ui.tree.filter import FilterController
from tinyh5.ui.tree.model import FlatTreeModel
from tinyh5.ui.tree.panel import (
    FILTER_PLACEHOLDER,
    NO_FILES_MESSAGE,
    NO_FILES_TITLE,
    WORKER_STOPPED_NOTE,
    TreePanel,
    search_file_name,
    search_file_text,
)
from tinyh5.ui.tree.view import FlatTreeView

pytestmark = pytest.mark.gui


class PanelRig:
    def __init__(self, qtbot: QtBot, icons_theme: Any, *, action: QAction | None = None) -> None:
        self.rig = Rig(qtbot, view=False, delay_ms=0)
        self.view = FlatTreeView()  # the panel sets the model and the delegate
        self.panel = TreePanel(self.rig.model, self.view, icons_theme.theme, open_action=action)
        self.panel.resize(560, 480)
        self.panel.show()
        qtbot.waitExposed(self.panel)

    def close(self) -> None:
        self.panel.close()
        shiboken6.delete(self.panel)  # deterministic, outside event delivery (see Rig.close)
        self.rig.close()


@pytest.fixture
def owner() -> Iterator[QWidget]:
    widget = QWidget()
    yield widget
    shiboken6.delete(widget)


@pytest.fixture
def prig(qtbot: QtBot, icons_theme: Any, owner: QWidget) -> Iterator[PanelRig]:
    action = QAction("Open…", owner)
    r = PanelRig(qtbot, icons_theme, action=action)
    yield r
    r.close()


def test_layout_names_and_wiring(prig: PanelRig) -> None:
    panel = prig.panel
    assert panel.objectName() == "treePanel"
    assert panel.filter_edit.placeholderText() == FILTER_PLACEHOLDER
    assert panel.filter_edit.accessibleName() == "Filter tree"
    assert panel.filter_edit.isClearButtonEnabled()
    assert isinstance(panel.filter_controller, FilterController)
    assert panel.view is prig.view
    assert prig.view.model() is prig.rig.model
    assert isinstance(prig.view.itemDelegate(), TreeDelegate)
    assert panel.state_page.content is prig.view
    assert prig.view.accessibleName() == "Object tree"
    assert prig.view.horizontalHeader().accessibleName() == "Tree columns"
    headers = [prig.rig.model.headerData(c, Qt.Orientation.Horizontal) for c in range(3)]
    assert headers == ["Name", "Type", "Size"]
    focusable = [
        w
        for w in panel.findChildren(QWidget)
        if w.isVisible() and w.focusPolicy() != Qt.FocusPolicy.NoFocus
    ]
    for widget in focusable:
        name = widget.accessibleName() or getattr(widget, "text", lambda: "")()
        assert name, widget


def test_empty_state_without_files(prig: PanelRig, qtbot: QtBot) -> None:
    panel = prig.panel
    assert panel.state_page.state() == "empty"
    assert panel.empty_state.title() == NO_FILES_TITLE
    assert panel.empty_state.message() == NO_FILES_MESSAGE
    assert panel.open_button.isVisible()
    assert panel.open_button.text() == "Open…"
    action = panel._open_action
    assert action is not None
    triggered: list[bool] = []
    action.triggered.connect(lambda *_: triggered.append(True))
    qtbot.mouseClick(panel.open_button, Qt.MouseButton.LeftButton)
    assert triggered == [True]
    action.setText("Open File…")
    assert panel.open_button.text() == "Open File…"
    action.setEnabled(False)
    assert not panel.open_button.isEnabled()


def test_no_open_button_without_action(qtbot: QtBot, icons_theme: Any) -> None:
    r = PanelRig(qtbot, icons_theme, action=None)
    try:
        assert r.panel.state_page.state() == "empty"
        assert not r.panel.open_button.isVisible()
    finally:
        r.close()


def test_files_switch_between_empty_and_content(prig: PanelRig, qtbot: QtBot) -> None:
    rig = prig.rig
    rig.fake.add_synthetic("/virtual/a.h5", SGroup({"x": SDataset()}))
    rig.fake.op_delays["open_file"] = 200
    fid = rig.fake.open_file("/virtual/a.h5")
    assert prig.panel.state_page.state() == "content"  # the opening row is shown at once
    assert not prig.panel.open_button.isVisible()
    rig.wait_file(fid)
    assert prig.panel.state_page.state() == "content"
    rig.fake.close_file(fid)
    assert prig.panel.state_page.state() == "empty"
    assert prig.panel.empty_state.title() == NO_FILES_TITLE
    assert prig.panel.open_button.isVisible()


def test_footer_partial_and_worker_texts(prig: PanelRig, qtbot: QtBot) -> None:
    rig = prig.rig
    rig.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(2_500)}))
    fid = rig.open("/virtual/w.h5")
    assert prig.panel.footer_text() == ""
    assert not prig.panel.footer.isVisible()
    wide = rig.expand(fid, "/wide")
    qtbot.waitUntil(lambda: wide.total == 2_500, timeout=WAIT_MS)
    qtbot.waitUntil(
        lambda: prig.panel.footer_text() == "1,000 of 2,500 links loaded in /wide",
        timeout=WAIT_MS,
    )
    assert prig.panel.footer.isVisible()
    rig.fake.set_worker_state("unavailable")
    assert WORKER_STOPPED_NOTE in prig.panel.footer_text()
    rig.fake.set_worker_state("ready")
    assert WORKER_STOPPED_NOTE not in prig.panel.footer_text()
    rig.page_all(wide)
    qtbot.waitUntil(lambda: prig.panel.footer_text() == "", timeout=WAIT_MS)


def test_two_partial_groups_footer(prig: PanelRig, qtbot: QtBot) -> None:
    rig = prig.rig
    rig.fake.add_synthetic("/virtual/w.h5", SGroup({"a": SWide(1_500), "b": SWide(1_200)}))
    fid = rig.open("/virtual/w.h5")
    rig.expand(fid, "/a")
    rig.expand(fid, "/b")
    qtbot.waitUntil(
        lambda: prig.panel.footer_text() == "2,002 links loaded; 2 groups are not fully loaded",
        timeout=WAIT_MS,
    )


def test_focus_filter_and_keys(prig: PanelRig, qtbot: QtBot) -> None:
    rig = prig.rig
    panel = prig.panel
    rig.fake.add_synthetic("/virtual/a.h5", SGroup({"x": SDataset(), "y": SDataset()}))
    rig.open("/virtual/a.h5")
    panel.activateWindow()
    qtbot.waitUntil(panel.isActiveWindow, timeout=WAIT_MS)
    panel.filter_edit.setText("x")
    panel.focus_filter()
    qtbot.waitUntil(panel.filter_edit.hasFocus, timeout=WAIT_MS)
    assert panel.filter_edit.selectedText() == "x"
    qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Down)  # to the tree
    qtbot.waitUntil(prig.view.hasFocus, timeout=WAIT_MS)
    assert prig.view.currentIndex().isValid()
    panel.focus_filter()
    qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Escape)  # Escape clears
    assert panel.filter_edit.text() == ""
    assert not rig.model.filtering


def test_tab_reaches_the_filter_then_the_tree(qtbot: QtBot, icons_theme: Any) -> None:
    """Tab walks the panel in visual order, the filter field and then the tree, and Shift+Tab
    back (review ui-4: with the panel's focus proxy on the view, Tab went from the widget
    before the panel straight to the tree and never reached the filter)."""
    rig = Rig(qtbot, view=False, delay_ms=0)
    host = QWidget()
    try:
        before = QLineEdit(host)
        panel = TreePanel(rig.model, FlatTreeView(), icons_theme.theme, parent=host)
        after = QPushButton("after", host)
        layout = QVBoxLayout(host)
        for widget in (before, panel, after):
            layout.addWidget(widget)
        host.resize(560, 600)
        host.show()
        qtbot.waitExposed(host)
        rig.fake.add_synthetic("/virtual/a.h5", SGroup({"x": SDataset()}))
        rig.open("/virtual/a.h5")

        def walk(start: QWidget, key: Qt.Key) -> list[QWidget | None]:
            focus_in_window(qtbot, start)
            seen: list[QWidget | None] = []
            for _ in range(3):
                focused = QApplication.focusWidget()
                assert focused is not None
                qtbot.keyClick(focused, key)
                seen.append(QApplication.focusWidget())
            return seen

        assert walk(before, Qt.Key.Key_Tab) == [panel.filter_edit, panel.view, after]
        assert walk(after, Qt.Key.Key_Backtab) == [panel.view, panel.filter_edit, before]
    finally:
        host.close()
        shiboken6.delete(host)
        rig.close()


def test_panel_with_its_own_model_and_view(qtbot: QtBot, icons_theme: Any) -> None:
    """The panel works with a view that already has its model and delegate."""
    rig = Rig(qtbot, theme=icons_theme, view=True)
    try:
        assert rig.view is not None
        delegate = rig.view.itemDelegate()
        panel = TreePanel(rig.model, rig.view, icons_theme.theme)
        assert rig.view.itemDelegate() is delegate
        assert isinstance(rig.model, FlatTreeModel)
        rig.view.setParent(None)  # Rig.close deletes the view itself
        shiboken6.delete(panel)
    finally:
        rig.close()


# ---------------------------------------------------------------------------- 5b: whole-file search
def test_search_button_follows_the_filter_text_and_open_files(prig: PanelRig) -> None:
    """Contract 4.5 #1: the flat button under the filter, shown while the filter has text and
    a file is open; its text (the query clipped to 60 characters) and accessible name (5.5)."""
    panel = prig.panel
    button = panel.search_button
    assert button.objectName() == "searchFileButton"
    assert button.isFlat()
    assert button.isHidden()
    panel.filter_edit.setText("temp")
    assert button.isHidden()  # no file open
    rig = prig.rig
    rig.fake.add_synthetic("/virtual/a.h5", SGroup({"temp": SDataset(), "y": SDataset()}))
    fid = rig.open("/virtual/a.h5")
    assert not button.isHidden()
    assert button.text() == search_file_text("temp") == "Search whole file for “temp”"
    assert button.accessibleName() == search_file_name("temp") == "Search whole file for temp"
    assert button.toolTip() == button.text()
    assert button.isEnabled()
    panel.filter_edit.setText("   ")
    assert button.isHidden()
    panel.filter_edit.setText("q" * 70)
    assert button.text() == f"Search whole file for “{'q' * 60}…”"
    assert button.accessibleName() == f"Search whole file for {'q' * 60}…"
    panel.filter_edit.setText("")
    assert button.isHidden()
    panel.filter_edit.setText("y")
    rig.fake.close_file(fid)
    assert button.isHidden()


def test_search_requested_by_click_and_shift_return(prig: PanelRig, qtbot: QtBot) -> None:
    panel = prig.panel
    rig = prig.rig
    rig.fake.add_synthetic("/virtual/a.h5", SGroup({"temp": SDataset(), "y": SDataset()}))
    rig.open("/virtual/a.h5")
    seen: list[str] = []
    panel.searchRequested.connect(seen.append)
    panel.filter_edit.setText("  te ")
    qtbot.mouseClick(panel.search_button, Qt.MouseButton.LeftButton)
    assert seen == ["te"]
    panel.activateWindow()
    qtbot.waitUntil(panel.isActiveWindow, timeout=WAIT_MS)
    panel.focus_filter()
    qtbot.waitUntil(panel.filter_edit.hasFocus, timeout=WAIT_MS)
    qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Enter, Qt.KeyboardModifier.ShiftModifier)
    assert seen == ["te", "te", "te"]
    assert panel.filter_edit.hasFocus()
    qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Return)  # plain Return: to the tree
    qtbot.waitUntil(prig.view.hasFocus, timeout=WAIT_MS)
    assert seen == ["te", "te", "te"]


def test_search_unavailable_disables_the_button(prig: PanelRig, qtbot: QtBot) -> None:
    panel = prig.panel
    rig = prig.rig
    rig.fake.add_synthetic("/virtual/a.h5", SGroup({"temp": SDataset()}))
    rig.open("/virtual/a.h5")
    seen: list[str] = []
    panel.searchRequested.connect(seen.append)
    panel.filter_edit.setText("temp")
    assert panel.search_available()
    panel.set_search_available(False)
    assert not panel.search_available()
    assert not panel.search_button.isHidden()
    assert not panel.search_button.isEnabled()
    qtbot.mouseClick(panel.search_button, Qt.MouseButton.LeftButton)
    qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    panel._request_search()
    assert seen == []
    panel.set_search_available(True)
    assert panel.search_button.isEnabled()
    panel._request_search()
    assert seen == ["temp"]


def test_shift_return_without_a_query_keeps_the_old_keys(prig: PanelRig, qtbot: QtBot) -> None:
    panel = prig.panel
    rig = prig.rig
    seen: list[str] = []
    panel.searchRequested.connect(seen.append)
    rig.fake.add_synthetic("/virtual/a.h5", SGroup({"x": SDataset()}))
    rig.open("/virtual/a.h5")
    panel.activateWindow()
    qtbot.waitUntil(panel.isActiveWindow, timeout=WAIT_MS)
    panel.focus_filter()
    qtbot.waitUntil(panel.filter_edit.hasFocus, timeout=WAIT_MS)
    qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    qtbot.waitUntil(prig.view.hasFocus, timeout=WAIT_MS)  # empty filter: Return's old move
    assert seen == []


def test_tab_reaches_the_search_button_between_filter_and_tree(
    qtbot: QtBot, icons_theme: Any
) -> None:
    rig = Rig(qtbot, view=False, delay_ms=0)
    host = QWidget()
    try:
        panel = TreePanel(rig.model, FlatTreeView(), icons_theme.theme, parent=host)
        layout = QVBoxLayout(host)
        layout.addWidget(panel)
        host.resize(300, 600)
        host.show()
        qtbot.waitExposed(host)
        rig.fake.add_synthetic("/virtual/a.h5", SGroup({"x": SDataset()}))
        rig.open("/virtual/a.h5")
        panel.filter_edit.setText("x")
        assert panel.search_button.isVisible()
        assert panel.search_button.width() <= panel.width()  # never widens the sidebar
        focus_in_window(qtbot, panel.filter_edit)
        qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Tab)
        assert QApplication.focusWidget() is panel.search_button
        qtbot.keyClick(panel.search_button, Qt.Key.Key_Tab)
        assert QApplication.focusWidget() is panel.view
        panel.search_button.repaint()  # the elided label paints without errors
        panel.filter_edit.setText("x" * 200)
        panel.search_button.repaint()
    finally:
        host.close()
        shiboken6.delete(host)
        rig.close()

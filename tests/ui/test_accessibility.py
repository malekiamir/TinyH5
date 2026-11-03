"""Accessibility of the main window (contract 1.1, 5.1, 8.2 "test_accessibility.py"): every
focusable widget has an accessible name (or a button / action text) [H14], every focusable
widget shows a visible focus indicator (the grabs with and without focus differ in at least 20
pixels that reach 3:1 against what was there before [H5]), and tree rows expose accessible text
and description roles. Checked in several window states: the welcome page, a dataset with
attributes, a group, a soft link, a failed open, and a file banner."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QAbstractButton, QApplication, QToolButton, QWidget
from pytestqt.qtbot import QtBot

from tests.ui.test_main_window import WAIT_MS, activate, go, open_file
from tinyh5.services.types import FileStateEvent
from tinyh5.ui.main_window import MainWindow

pytestmark = pytest.mark.gui

#: Ring pixels a focused widget must show (8.2) [H5].
MIN_RING_PIXELS = 20


def _luminance(color: QColor) -> float:
    def channel(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    return (
        0.2126 * channel(color.redF())
        + 0.7152 * channel(color.greenF())
        + 0.0722 * channel(color.blueF())
    )


def contrast(a: QColor, b: QColor) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def ring_pixels(without: QImage, with_focus: QImage) -> int:
    """Pixels the focus changed to a colour at least 3:1 against the unfocused pixel."""
    assert without.size() == with_focus.size()
    count = 0
    for y in range(with_focus.height()):
        for x in range(with_focus.width()):
            a, b = without.pixelColor(x, y), with_focus.pixelColor(x, y)
            if a != b and contrast(a, b) >= 3.0:
                count += 1
    return count


def focusable(window: QWidget) -> list[QWidget]:
    """Widgets of ``window`` that Tab can reach now."""
    return [
        w
        for w in window.findChildren(QWidget)
        if w.isVisible()
        and w.isEnabled()
        and w.focusPolicy() & Qt.FocusPolicy.TabFocus
        and w.width() > 0
        and w.height() > 0
        and w.window() is window
    ]


def spoken_name(widget: QWidget) -> str:
    """What a screen reader announces: the accessible name, else a button's or its action's
    text (Qt's accessibility interface falls back to those)."""
    name = widget.accessibleName().strip()
    if name:
        return name
    if isinstance(widget, QToolButton):
        action = widget.defaultAction()
        if action.text().strip():
            return action.text().replace("&", "").strip()
    if isinstance(widget, QAbstractButton):
        return widget.text().replace("&", "").strip()
    return ""


def describe(widget: QWidget) -> str:
    parent = type(widget.parentWidget()).__name__
    return f"{type(widget).__name__}(objectName={widget.objectName()!r}, parent={parent})"


def _unfocused(widget: QWidget) -> Callable[[], bool]:
    return lambda: not widget.hasFocus()


def check_window(qtbot: QtBot, window: MainWindow) -> list[str]:
    """Problems of every focusable widget: missing names and missing focus rings."""
    problems: list[str] = []
    widgets = focusable(window)
    assert widgets, "nothing focusable"
    for widget in widgets:
        if not spoken_name(widget):
            problems.append(f"no accessible name: {describe(widget)}")
        widget.clearFocus()
        qtbot.waitUntil(_unfocused(widget), timeout=10_000)
        without = widget.grab().toImage()
        widget.setFocus(Qt.FocusReason.TabFocusReason)
        # What a Tab key press does besides moving focus: the window shows keyboard focus.
        window.setAttribute(Qt.WidgetAttribute.WA_KeyboardFocusChange, True)
        qtbot.waitUntil(widget.hasFocus, timeout=10_000)
        with_focus = widget.grab().toImage()
        count = ring_pixels(without, with_focus)
        if count < MIN_RING_PIXELS:
            problems.append(f"focus ring {count} px < {MIN_RING_PIXELS}: {describe(widget)}")
    return problems


@pytest.fixture
def window(qtbot: QtBot, main_window: MainWindow) -> MainWindow:
    activate(qtbot, main_window)
    return main_window


def settle(qtbot: QtBot, window: MainWindow) -> None:
    qtbot.waitUntil(lambda: window.inspector().info() is not None, timeout=WAIT_MS)
    qtbot.waitUntil(
        lambda: window.summary().info() is not None or window.summary().state.state() == "error",
        timeout=WAIT_MS,
    )
    qtbot.waitUntil(
        lambda: window.inspector().attributes_page.state() != "loading", timeout=WAIT_MS
    )


def test_welcome_page(
    qtbot: QtBot, window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    assert window.center().page() == "welcome"
    assert check_window(qtbot, window) == []
    zoo = open_file(qtbot, window, ci_fixture_path("zoo.h5"))
    window.services.browse.close_file(zoo)
    qtbot.waitUntil(lambda: len(window.welcome().recent_rows()) == 1, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: window.center().page() == "welcome", timeout=WAIT_MS)
    assert check_window(qtbot, window) == []


def test_dataset_with_attributes(
    qtbot: QtBot, window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    zoo = open_file(qtbot, window, ci_fixture_path("zoo.h5"))
    go(qtbot, window, zoo, "/attrs/on_dataset")
    settle(qtbot, window)
    assert check_window(qtbot, window) == []


def test_compound_dataset(
    qtbot: QtBot, window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    zoo = open_file(qtbot, window, ci_fixture_path("zoo.h5"))
    go(qtbot, window, zoo, "/dtypes/compound_nested")
    settle(qtbot, window)
    assert check_window(qtbot, window) == []


def test_group_link_and_banner(
    qtbot: QtBot, window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    zoo = open_file(qtbot, window, ci_fixture_path("zoo.h5"))
    go(qtbot, window, zoo, "/groups")
    settle(qtbot, window)
    assert check_window(qtbot, window) == []
    go(qtbot, window, zoo, "/links/soft")
    settle(qtbot, window)
    window.services.browse.fileStateChanged.emit(FileStateEvent(zoo, "changed", None))
    assert window.banners()
    assert check_window(qtbot, window) == []


def test_failed_open(
    qtbot: QtBot, window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    open_file(qtbot, window, ci_fixture_path("bad_not_hdf5.bin"))
    qtbot.waitUntil(lambda: window.summary().state.state() == "error", timeout=WAIT_MS)
    qtbot.waitUntil(lambda: window.inspector().overview_page.state() == "error", timeout=WAIT_MS)
    assert check_window(qtbot, window) == []


def test_tree_rows_expose_accessible_text_and_description(
    qtbot: QtBot, window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    zoo = open_file(qtbot, window, ci_fixture_path("zoo.h5"))
    go(qtbot, window, zoo, "/dtypes/int32")
    model = window.model()
    flat = model.flat_row_of(zoo, "/dtypes/int32")
    assert flat is not None
    index = model.index(flat, 0)
    text = index.data(Qt.ItemDataRole.AccessibleTextRole)
    assert isinstance(text, str)
    assert text.startswith("int32, ")
    qtbot.waitUntil(
        lambda: (
            "level" in str(model.index(flat, 0).data(Qt.ItemDataRole.AccessibleDescriptionRole))
        ),
        timeout=WAIT_MS,
    )
    file_row = model.flat_row_of(zoo, "/")
    assert file_row is not None
    assert model.index(file_row, 0).data(Qt.ItemDataRole.AccessibleTextRole)
    header = window.tree_view().horizontalHeader()
    assert [model.headerData(i, Qt.Orientation.Horizontal) for i in range(3)] == [
        "Name",
        "Type",
        "Size",
    ]
    assert header.accessibleName()


def test_menus_and_toolbar_are_named(window: MainWindow) -> None:
    bar = window.registry.menu_bar()
    assert bar is not None
    assert bar.accessibleName() == "Menu bar"
    for menu_action in bar.actions():
        assert menu_action.text().replace("&", "")
    assert window.toolbar().accessibleName() == "Main toolbar"
    for action in window.registry.all().values():
        assert action.text().replace("&", "").strip(), action.objectName()
        assert action.toolTip(), action.objectName()


def test_focus_ring_follows_text_views(
    qtbot: QtBot, window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    """Text views and scroll areas get the window's 2 px ring; it follows the focus and goes
    with the widget it marks."""
    zoo = open_file(qtbot, window, ci_fixture_path("zoo.h5"))
    go(qtbot, window, zoo, "/dtypes/int32")
    settle(qtbot, window)
    code = window.inspector().code_view
    code.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(code.hasFocus, timeout=10_000)
    rings = code.findChildren(QWidget, "focusRing")
    assert len(rings) == 1
    assert rings[0].geometry() == code.rect()
    assert rings[0].testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    window.tree_view().setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(window.tree_view().hasFocus, timeout=10_000)
    qtbot.waitUntil(lambda: code.findChildren(QWidget, "focusRing") == [], timeout=10_000)


def test_tab_cycle_follows_the_panes(
    qtbot: QtBot, window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    """One Tab cycle of the window (review ui-4): the breadcrumb, then the tree filter right
    before the tree, the summary, the inspector and the status bar. Summary cards and
    Inspector overview rows are rebuilt per selection, and Qt puts new widgets at the end of
    the window's focus chain (after the status bar), so the panes chain them in place."""
    zoo = open_file(qtbot, window, ci_fixture_path("zoo.h5"))
    go(qtbot, window, zoo, "/netcdf/temperature")
    settle(qtbot, window)
    summary, inspector = window.summary(), window.inspector()

    def shown(widgets: list[QWidget]) -> bool:
        return bool(widgets) and all(w.isVisible() for w in widgets)

    # Widgets added to a shown layout are shown on the next event-loop pass.
    qtbot.waitUntil(lambda: shown(list(summary.cards())), timeout=WAIT_MS)
    qtbot.waitUntil(lambda: shown(list(inspector.overview.links())), timeout=WAIT_MS)
    start = window.breadcrumb().copy_button()
    start.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(start.hasFocus, timeout=WAIT_MS)
    cycle: list[QWidget] = []
    for _ in range(200):
        current = QApplication.focusWidget()
        assert current is not None
        qtbot.keyClick(current, Qt.Key.Key_Tab)
        reached = QApplication.focusWidget()
        assert reached is not None
        if reached is start:
            break
        cycle.append(reached)
    else:
        pytest.fail("Tab never came back to the breadcrumb's Copy path button")
    names = [w.objectName() for w in cycle]
    tree_filter, tree = names.index("treeFilter"), names.index("treeView")
    assert tree == tree_filter + 1, [describe(w) for w in cycle]
    in_summary = [i for i, w in enumerate(cycle) if summary.isAncestorOf(w)]
    in_inspector = [i for i, w in enumerate(cycle) if inspector.isAncestorOf(w)]
    gauge = names.index("memoryGauge")
    assert in_summary
    assert in_inspector
    assert max(in_summary) < min(in_inspector), [describe(w) for w in cycle]
    assert max(in_inspector) < gauge, [describe(w) for w in cycle]
    links = inspector.overview.links()
    assert links  # the Dimension N scale links
    assert [describe(link) for link in links if link not in cycle] == []

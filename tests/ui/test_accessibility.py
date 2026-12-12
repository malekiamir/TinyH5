"""Accessibility of the main window (contract 1.1, 5.1, 8.2 "test_accessibility.py"): every
focusable widget has an accessible name (or a button / action text) [H14], every focusable
widget shows a visible focus indicator (the grabs with and without focus differ in at least 20
pixels that reach 3:1 against what was there before [H5]), and tree rows expose accessible text
and description roles. Checked in several window states: the welcome page, a dataset with
attributes, a group, a soft link, a failed open, and a file banner.

Milestone 3 (8.2): the data grid's parts, slice bar, go bar and value card are named (4.4.6,
4.5.1, 4.5.3) and pass the same checks on the Data tab; Tab follows 6.2's focus order (tree →
tab bar → dimension pickers → each slider's controls → grid → go bar → Inspector) both ways
with no trap; every column command works from the keyboard alone; Space on an enum cell opens
its popover with the raw value.

Milestone 4 (8.2): the Plot tab's parts are named and show their focus (the plot, its series
panel, the grid below the plot), also on a histogram and a complex series; Tab follows 6.2's
focus order (tree → tab bar → plot → series panel → banners → the grid below → Inspector) both
ways with no trap.

Milestone 5a (8.2, 5.4): the Image tab's parts and the Column Statistics pane are named and show
their focus; Tab follows 5.4's focus order (tree → tab bar → canvas → controls → banners →
Inspector) both ways with no trap; an image is shown, zoomed, a pixel selected, its colormap
changed and its data exported from the keyboard alone.

Milestone 5b (5.5, 8.2): the Search Results pane, the tree's "Search whole file" button, the
command palette (its toolbar button and its overlay) and the Settings dialog carry 5.5's names;
the pane's parts and the palette's button pass the window's focus check; every focusable field
of every Settings page has a spoken name."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QFileDialog,
    QToolButton,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.ui.conftest import GridWindow, ImageWindow, PlotWindow
from tests.ui.test_main_window import WAIT_MS, activate, go, open_file
from tinyh5.services.gridgeom import MIN_COLUMN_PX
from tinyh5.services.settings import Settings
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
    """Widgets of ``window`` that Tab can reach now. A widget with a focus proxy is never the
    focus widget (Qt's Tab chain skips it and focusing it focuses the proxy, which is checked
    on its own): the ``DataGrid`` frame and its cells."""
    return [
        w
        for w in window.findChildren(QWidget)
        if w.isVisible()
        and w.isEnabled()
        and w.focusPolicy() & Qt.FocusPolicy.TabFocus
        and w.focusProxy() is None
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
    """The inspector and the center have loaded the selection: the summary, or on a dataset's
    Data tab the grid (opened, its viewport filled)."""
    qtbot.waitUntil(lambda: window.inspector().info() is not None, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: window.center().page() != "welcome", timeout=WAIT_MS)
    if window.center().page() == "data":
        c = window.grid_panel().controller
        qtbot.waitUntil(lambda: c.phase not in ("idle", "opening"), timeout=WAIT_MS)
        if c.phase == "ready":
            qtbot.waitUntil(lambda: c.filled and not c.in_flight, timeout=WAIT_MS)
    else:
        qtbot.waitUntil(
            lambda: (
                window.summary().info() is not None or window.summary().state.state() == "error"
            ),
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
    qtbot: QtBot, window: MainWindow, settings: Settings, ci_fixture_path: Callable[[str], Path]
) -> None:
    """One Tab cycle of the window (review ui-4): the breadcrumb, then the tree filter right
    before the tree, the summary, the inspector and the status bar. Summary cards and
    Inspector overview rows are rebuilt per selection, and Qt puts new widgets at the end of
    the window's focus chain (after the status bar), so the panes chain them in place. The
    dataset is shown on its Summary tab (M3 8.2; the Data tab's order is
    ``test_grid_focus_order``)."""
    settings.set_dataset_tab("summary")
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


# ---------------------------------------------------------------------------------------------
# the data grid (M3 8.2)
# ---------------------------------------------------------------------------------------------
def spoken(widget: QWidget | None) -> str:
    assert widget is not None
    return spoken_name(widget) or widget.objectName()


def tab_walk(qtbot: QtBot, start: QWidget, stop: QWidget, *, back: bool = False) -> list[str]:
    """Press Tab (Shift+Tab with ``back``) from ``start`` until the focus enters ``stop``;
    the spoken names of the widgets reached, ``stop``'s first one last."""
    start.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(start.hasFocus, timeout=10_000)
    reached: list[str] = []
    for _ in range(80):
        current = QApplication.focusWidget()
        assert current is not None
        if back:
            qtbot.keyClick(current, Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
        else:
            qtbot.keyClick(current, Qt.Key.Key_Tab)
        widget = QApplication.focusWidget()
        assert widget is not None
        reached.append(spoken(widget))
        if widget is stop or stop.isAncestorOf(widget):
            return reached
    pytest.fail(f"Tab never reached {stop.objectName()}: {reached}")


def test_grid_parts_are_named_and_show_focus(grid_window: GridWindow) -> None:
    """4.4.6, 4.5.1, 4.5.3: every part of the Data tab has its accessible name, and every
    focusable widget of the window is named and shows its focus, for an N-D dataset (slice bar,
    row labels from a dimension scale), a compound and a compound scalar's value card."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/netcdf/temperature")
    grid = panel.grid
    assert grid.cells.accessibleName() == "Data: /netcdf/temperature"
    assert grid.header.accessibleName() == "Column headers"
    assert grid.index.accessibleName() == "Row numbers"
    assert grid.labels.isVisible()
    assert grid.labels.accessibleName() == "Row labels: lat"
    assert grid.corner.accessibleName() == "Select all cells"
    assert (grid.vbar.accessibleName(), grid.hbar.accessibleName()) == ("Rows", "Columns")
    assert w.center_tabs().accessibleName() == "Dataset views"
    bar = panel.slicebar
    assert bar is not None
    assert bar.accessibleName() == "Slice controls"
    assert [spoken(x) for x in bar.tab_order()] == [
        "Rows",
        "Columns",
        "Previous time",
        "time",
        "Next time",
        "time index",
        "Play time",
    ]
    assert panel.position.accessibleName() == "Position"
    assert panel.gobar.field.accessibleName() == "Go to row"
    settle(qtbot, w)
    assert check_window(qtbot, w) == []
    gw.show(zoo, "/dtypes/compound_simple")
    settle(qtbot, w)
    assert check_window(qtbot, w) == []
    card = gw.show(zoo, "/shapes/scalar_compound").card
    assert card.accessibleName() == "Value of scalar_compound"
    settle(qtbot, w)
    assert check_window(qtbot, w) == []


def test_grid_focus_order(grid_window: GridWindow) -> None:
    """6.2: tree → center tab bar → Rows/Columns pickers → per slider [Previous, slider, Next,
    field, Play] → grid → go bar (when open) → Inspector, and Shift+Tab back the same way: no
    stop is skipped and Tab never stays inside the grid (WCAG 2.1.2), also after the slice bar
    was rebuilt for another dataset and for new dimensions."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    gw.show(zoo, "/netcdf/temperature")
    tree, inspector = w.tree_view(), w.inspector()
    expected = [
        "Dataset views",
        "Rows",
        "Columns",
        "Previous time",
        "time",
        "Next time",
        "time index",
        "Play time",
        "Data: /netcdf/temperature",
    ]
    forward = tab_walk(qtbot, tree, inspector)
    assert forward[:-1] == expected
    backward = tab_walk(qtbot, inspector.attributes_view, tree, back=True)
    assert [n for n in backward if n in expected] == expected[::-1]
    assert backward[-1] == "Object tree"
    panel = gw.show(zoo, "/shapes/six_d")  # another bar, four sliders
    forward = tab_walk(qtbot, tree, inspector)
    assert forward[:3] == ["Dataset views", "Rows", "Columns"]
    assert forward[-2] == "Data: /shapes/six_d"
    assert len(forward) == 3 + 4 * 5 + 2
    assert panel.slicebar is not None
    panel.slicebar.picker.rows.setCurrentIndex(0)  # new dimensions: the rows are rebuilt
    qtbot.waitUntil(lambda: panel.controller.spec.row_dim == 0, timeout=WAIT_MS)
    bar = panel.slicebar
    # widgets added to a shown layout are shown on the next event-loop pass
    qtbot.waitUntil(lambda: all(x.isVisible() for x in bar.tab_order()), timeout=WAIT_MS)
    forward = tab_walk(qtbot, tree, inspector)
    assert forward[-2] == "Data: /shapes/six_d"
    assert len(forward) == 3 + 4 * 5 + 2
    panel = gw.show(zoo, "/layouts/contiguous")  # 2-D: no slice bar; the go bar when open
    w.registry.action("data.goto_row").trigger()
    qtbot.waitUntil(panel.gobar.field.hasFocus, timeout=10_000)
    forward = tab_walk(qtbot, tree, inspector)
    assert forward[:4] == [
        "Dataset views",
        "Data: /layouts/contiguous",
        "Go to row",
        "Close go to row",
    ]


def test_column_commands_from_the_keyboard_alone(grid_window: GridWindow) -> None:
    """PROMPT 4.4 / WCAG 2.1.1 (7 #28): hide, show all, move, widen, narrow and fit columns
    with the Data menu's shortcuts while the grid's cells have focus, no mouse."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/layouts/contiguous")
    c, cells = panel.controller, panel.grid.cells
    lay = c.layout
    cells.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(cells.hasFocus, timeout=10_000)
    registry = w.registry

    def press(action_id: str) -> None:
        action = registry.action(action_id)
        qtbot.waitUntil(action.isEnabled, timeout=WAIT_MS)
        sequence = action.shortcut()
        assert not sequence.isEmpty(), action_id
        QTest.keySequence(cells, sequence)
        assert cells.hasFocus(), action_id

    qtbot.keyClick(cells, Qt.Key.Key_Right)
    assert c.selection.current == (0, 1)
    width = lay.width(1)
    press("data.widen_column")
    assert lay.width(1) > width
    press("data.narrow_column")
    assert lay.width(1) == width
    for _ in range(40):
        press("data.narrow_column")
    assert lay.width(1) == MIN_COLUMN_PX
    press("data.fit_column")
    assert lay.width(1) > MIN_COLUMN_PX
    press("data.move_column_right")
    assert (lay.logical(1), lay.logical(2)) == (2, 1)
    assert c.selection.current == (0, 2)  # the current cell moved with its column
    press("data.move_column_left")
    assert (lay.logical(1), lay.logical(2)) == (1, 2)
    press("data.hide_column")
    assert lay.visual(1) is None
    assert lay.hidden_count == 1
    press("data.show_columns")
    assert lay.hidden_count == 0


def test_space_on_an_enum_cell_opens_its_value(grid_window: GridWindow) -> None:
    """Space on a loaded cell opens the popover (5.1): for an enum cell its tooltip text,
    which carries the raw value (``RED = 0``) a keyboard user cannot hover for."""
    gw = grid_window
    qtbot = gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/dtypes/enum_i1")
    cells = panel.grid.cells
    cells.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(cells.hasFocus, timeout=10_000)
    assert panel.controller.selection.current == (0, 0)
    qtbot.keyClick(cells, Qt.Key.Key_Space)
    popup = panel.popup
    qtbot.waitUntil(lambda: popup.isVisible() and "RED = 0" in popup.text(), timeout=WAIT_MS)
    assert popup.objectName() == "cellValuePopup"
    assert popup.accessibleName() == "Cell value"
    qtbot.keyClick(popup, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not popup.isVisible(), timeout=WAIT_MS)


# ---------------------------------------------------------------------------------------------
# the plot (M4 8.2)
# ---------------------------------------------------------------------------------------------
#: The series panel's stops of a line plot of one real series (the chart radios are one stop:
#: Tab enters a radio group at its checked button).
SERIES_PANEL_LINE = [
    "X axis",
    "Filter Y series",
    "Y series",
    "Add Dataset…",
    "Line",
    "Log X axis",
    "Log Y axis",
    "Grid lines",
    "Legend",
]


def plot_settled(qtbot: QtBot, window: MainWindow) -> None:
    qtbot.waitUntil(lambda: window.inspector().info() is not None, timeout=WAIT_MS)
    qtbot.waitUntil(
        lambda: window.inspector().attributes_page.state() != "loading", timeout=WAIT_MS
    )


def chain_names(start: QWidget) -> list[str]:
    """The spoken names of the visible Tab stops after ``start`` in its window's focus chain,
    in chain order, once round."""
    names: list[str] = []
    widget = start.nextInFocusChain()
    while widget is not None and widget is not start:
        if widget.focusPolicy() & Qt.FocusPolicy.TabFocus and widget.isVisible():
            names.append(spoken(widget))
        widget = widget.nextInFocusChain()
    return names


def test_plot_parts_are_named_and_show_focus(plot_window: PlotWindow) -> None:
    """4.4, 4.6 [UX R11][PL31]: the plot, its series panel, status and chip carry their
    accessible names, the readout none (its text is read); every focusable widget of the
    window is named and shows its focus on the Plot tab, with the grid below it, on a
    histogram (the Bins box) and on a complex series (the Complex part radios)."""
    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    bt = pw.open("big_table.h5")
    panel = pw.show_plot(bt, "/table")
    view = pw.view
    assert view.accessibleName() == "Plot of table"
    description = view.accessibleDescription()
    assert description.startswith("Line chart of value against Row; 262,144 rows")
    assert panel.status.accessibleName() == "Plot status"
    assert panel.readout.accessibleName() == ""
    assert panel.chip.accessibleName() == "Approximate plot"
    plot_settled(qtbot, w)
    assert check_window(qtbot, w) == []
    w.registry.action("view.data_below").trigger()
    qtbot.waitUntil(
        lambda: w.grid_panel().isVisible() and w.grid_panel().controller.phase == "ready",
        timeout=WAIT_MS,
    )
    assert check_window(qtbot, w) == []
    w.registry.action("plot.type_histogram").trigger()
    pw.wait_plotted(bt, "/table")
    assert pw.plot.chart == "histogram"
    bins = [x for x in w.plot_panel().findChildren(QWidget) if x.accessibleName() == "Bins"]
    assert bins
    assert bins[0].isVisible()
    assert check_window(qtbot, w) == []
    w.registry.action("view.data_below").trigger()
    zoo = pw.open("zoo.h5")
    pw.show_plot(zoo, "/dtypes/complex128")
    # the plot's (the Image tab has a "Complex part" box of its own, hidden here; M5a)
    parts = [
        x for x in w.plot_panel().findChildren(QWidget) if x.accessibleName() == "Complex part"
    ]
    assert parts
    assert parts[0].isVisible()
    plot_settled(qtbot, w)
    assert check_window(qtbot, w) == []


def test_plot_focus_order(plot_window: PlotWindow) -> None:
    """6.2: tree → tab bar → the plot → the series panel → (banners) → the grid below the plot
    when shown → Inspector, and Shift+Tab back the same way; Tab leaves the plot (no keyboard
    trap, WCAG 2.1.2); a late banner joins after the series panel; the Data tab keeps M3's
    order."""
    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    bt = pw.open("big_table.h5")
    pw.show_plot(bt, "/table")
    tree, inspector = w.tree_view(), w.inspector()
    qtbot.waitUntil(lambda: not w.plot_panel().sync_pending(), timeout=WAIT_MS)
    expected = ["Dataset views", "Plot of table", *SERIES_PANEL_LINE]
    forward = tab_walk(qtbot, tree, inspector)
    assert forward[:-1] == expected
    backward = tab_walk(qtbot, inspector.attributes_view, tree, back=True)
    assert [n for n in backward if n in expected] == expected[::-1]
    assert backward[-1] == "Object tree"
    w.registry.action("view.data_below").trigger()
    grid = w.grid_panel()
    qtbot.waitUntil(lambda: grid.isVisible() and grid.controller.phase == "ready", timeout=WAIT_MS)
    qtbot.waitUntil(grid.grid.cells.isVisible, timeout=WAIT_MS)
    forward = tab_walk(qtbot, tree, inspector)
    assert forward[:-1] == [*expected, "Data: /table"]
    backward = tab_walk(qtbot, inspector.attributes_view, tree, back=True)
    assert [n for n in backward if n in [*expected, "Data: /table"]] == [
        "Data: /table",
        *expected[::-1],
    ]
    # a late banner (a notice of the plot) joins after the series panel, before the grid
    panel = w.plot_panel()
    panel.controller.noticeRaised.emit(
        (
            "read_failure",
            "Some values could not be read; the plot leaves gaps there.",
            (("retry", "Retry"),),
        )
    )
    qtbot.waitUntil(lambda: panel.late_banner("read_failure") is not None, timeout=WAIT_MS)
    qtbot.waitUntil(panel.late_strip.isVisible, timeout=WAIT_MS)

    # the window puts the new banner in place one event-loop pass later
    def banner_in_place() -> bool:
        names = chain_names(w.center_tabs())
        return "Retry" in names and names.index("Retry") < names.index("Data: /table")

    qtbot.waitUntil(banner_in_place, timeout=WAIT_MS)
    forward = tab_walk(qtbot, tree, inspector)
    data = forward.index("Data: /table")
    assert forward.index("Legend") < forward.index("Retry") < data
    trigger_data = w.registry.action("view.center_data")
    trigger_data.trigger()
    forward = tab_walk(qtbot, tree, inspector)
    assert forward == ["Dataset views", "Data: /table", "Inspector contents"]


# ---------------------------------------------------------------------------------------------
# the image and the statistics pane (M5a 8.2, 5.4)
# ---------------------------------------------------------------------------------------------
def press(qtbot: QtBot, window: MainWindow, target: QWidget, action_id: str) -> None:
    """The shortcut of ``action_id`` typed on ``target`` once the action is enabled."""
    action = window.registry.action(action_id)
    qtbot.waitUntil(action.isEnabled, timeout=WAIT_MS)
    sequence = action.shortcut()
    assert not sequence.isEmpty(), action_id
    QTest.keySequence(target, sequence)


def test_image_parts_and_the_stats_pane_are_named_and_show_focus(
    image_window: ImageWindow,
) -> None:
    """5.4: the canvas ("Image of {dataset}", with its description), the controls, the
    "Approximate image" chip and the statistics pane ("Column statistics", its table "Column
    statistics table") carry their names; every focusable widget of the window is named and
    shows its focus on the Image tab and with the statistics pane shown."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    zoo = iw.open("zoo.h5")
    iw.show_image(zoo, "/images/gray")
    canvas = iw.canvas
    assert canvas.accessibleName() == "Image of gray"
    assert canvas.accessibleDescription().startswith("512 × 512 pixels; Gray; contrast ")
    assert iw.image_panel.chip.accessibleName() == "Approximate image"
    names = [spoken(widget) for widget in iw.image_panel.tab_order()]
    assert names[:5] == ["Image of gray", "Colormap", "Contrast", "Low", "High"]
    plot_settled(qtbot, w)
    assert check_window(qtbot, w) == []
    bt = iw.open("big_table.h5")
    iw.show(bt, "/table")
    w.registry.action("view.column_stats").trigger()
    pane = w.stats_pane()
    qtbot.waitUntil(lambda: pane.isVisible() and pane.table.isVisible(), timeout=WAIT_MS)
    assert pane.accessibleName() == "Column statistics"
    assert pane.table.accessibleName() == "Column statistics table"
    plot_settled(qtbot, w)
    assert check_window(qtbot, w) == []


def test_image_focus_order(image_window: ImageWindow) -> None:
    """5.4: tree → tab bar → canvas → controls (colormap, contrast, Low, High, color bar; the
    slice bar of a stack) → Inspector, and Shift+Tab back the same way; Tab leaves the canvas
    (no keyboard trap, WCAG 2.1.2); the Data tab keeps M3's order."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    zoo = iw.open("zoo.h5")
    iw.show_image(zoo, "/images/gray")
    tree, inspector = w.tree_view(), w.inspector()
    plot_settled(qtbot, w)
    controls = [spoken(x) for x in iw.image_panel.controls.tab_order() if x.isVisible()]
    assert controls[:4] == ["Colormap", "Contrast", "Low", "High"]
    expected = ["Dataset views", "Image of gray", *controls]
    forward = tab_walk(qtbot, tree, inspector)
    assert forward[:-1] == expected
    backward = tab_walk(qtbot, inspector.attributes_view, tree, back=True)
    assert [n for n in backward if n in expected] == expected[::-1]
    assert backward[-1] == "Object tree"
    iw.go(zoo, "/images/stack")
    iw.wait_image(zoo, "/images/stack")
    plot_settled(qtbot, w)
    forward = tab_walk(qtbot, tree, inspector)
    assert forward[:2] == ["Dataset views", "Image of stack"]
    stack_controls = [spoken(x) for x in iw.image_panel.controls.tab_order() if x.isVisible()]
    assert forward[2:-1] == stack_controls
    assert len(stack_controls) > len(controls)  # the slice bar joined after the controls
    w.registry.action("view.center_data").trigger()
    iw.wait_shown(zoo, "/images/stack")
    forward = tab_walk(qtbot, tree, inspector)
    assert forward[0] == "Dataset views"
    assert "Image of stack" not in forward


def test_an_image_from_the_keyboard_alone(image_window: ImageWindow) -> None:
    """PROMPT 4.6 / WCAG 2.1.1: show an image with View > Show Image's shortcut, reach the
    canvas with Focus Center, zoom with its key, select a pixel with Shift+arrows (the first
    selects the centre pixel), cycle the colormap with its shortcut, copy the pixel, then
    Export Data… with its shortcut and Export… with Return (the save dialog opens); no
    mouse."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    zoo = iw.open("zoo.h5")
    tree = w.tree_view()
    iw.go(zoo, "/images/gray")
    iw.wait_shown(zoo, "/images/gray")
    tree.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(tree.hasFocus, timeout=10_000)
    press(qtbot, w, tree, "view.center_image")
    panel = iw.wait_image(zoo, "/images/gray")
    c, canvas = iw.image, iw.canvas
    press(qtbot, w, tree, "view.focus_center")
    qtbot.waitUntil(canvas.hasFocus, timeout=10_000)
    fit = canvas.view_rect()
    qtbot.keyClick(canvas, Qt.Key.Key_Plus)
    qtbot.waitUntil(lambda: canvas.view_rect().height < fit.height, timeout=WAIT_MS)
    qtbot.keyClick(canvas, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    qtbot.waitUntil(lambda: c.selected is not None, timeout=WAIT_MS)
    first = c.selected
    qtbot.keyClick(canvas, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    qtbot.waitUntil(lambda: c.selected == (first[0], first[1] + 1), timeout=WAIT_MS)
    qtbot.waitUntil(lambda: panel.readout_text().startswith("Selected: "), timeout=WAIT_MS)
    colormap = c.colormap
    press(qtbot, w, canvas, "image.cycle_colormap")
    qtbot.waitUntil(lambda: c.colormap != colormap, timeout=WAIT_MS)
    assert canvas.hasFocus()
    press(qtbot, w, canvas, "edit.copy")
    row, col = c.selected
    qtbot.waitUntil(
        lambda: QApplication.clipboard().text().startswith(f"{row}\t{col}\t"), timeout=WAIT_MS
    )
    press(qtbot, w, canvas, "data.export")
    qtbot.waitUntil(lambda: w.export_dialog() is not None, timeout=WAIT_MS)
    dialog = w.export_dialog()
    assert dialog is not None
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is dialog, timeout=WAIT_MS)
    assert dialog.export_button.isDefault()  # Return in the dialog presses Export…
    qtbot.waitUntil(
        lambda: (f := QApplication.focusWidget()) is not None and dialog.isAncestorOf(f),
        timeout=WAIT_MS,
    )
    focus = QApplication.focusWidget()
    assert focus is not None
    qtbot.keyClick(focus, Qt.Key.Key_Return)
    qtbot.waitUntil(
        lambda: isinstance(QApplication.activeModalWidget(), QFileDialog), timeout=WAIT_MS
    )
    save = QApplication.activeModalWidget()
    assert isinstance(save, QFileDialog)
    assert save.windowTitle() == "Export Data as CSV"
    save.reject()
    dialog.reject()


# ---------------------------------------------------------------------------------------------
# Milestone 5b (5.5)
# ---------------------------------------------------------------------------------------------
def test_search_pane_and_palette_are_named_and_show_focus(
    qtbot: QtBot, window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    zoo = open_file(qtbot, window, ci_fixture_path("zoo.h5"))
    go(qtbot, window, zoo, "/dtypes")
    settle(qtbot, window)
    edit = window.tree_panel().filter_edit
    edit.setText("int")
    button = window.tree_panel().search_button
    qtbot.waitUntil(button.isVisible, timeout=WAIT_MS)
    assert button.accessibleName() == "Search whole file for int"
    edit.clear()
    window.registry.action("view.search_results").trigger()
    pane = window.search_pane()
    qtbot.waitUntil(pane.isVisible, timeout=WAIT_MS)
    pane.start("int32")
    controller = pane.controller
    qtbot.waitUntil(
        lambda: controller.state().phase == "done" and controller.pending() == 0, timeout=WAIT_MS
    )
    assert pane.accessibleName() == "Search results"
    assert pane.field.accessibleName() == "Search whole file"
    assert pane.list.accessibleName() == "Search results list"
    assert pane.stop_button.accessibleName() == "Stop search"
    assert pane.options_button.accessibleName() == "Search options"
    assert pane.close_button.accessibleName() == "Close search results"
    assert window.palette_button().accessibleName() == "Command palette"
    assert check_window(qtbot, window) == []
    palette = window.command_palette()
    palette.open_palette()
    qtbot.waitUntil(palette.field().hasFocus, timeout=WAIT_MS)
    assert palette.accessibleName() == "Command palette"
    assert palette.field().accessibleName() == "Command palette query"
    assert palette.results_view().accessibleName() == "Command palette results"
    palette.close_palette()


def test_every_settings_field_is_named(qtbot: QtBot, window: MainWindow) -> None:
    from PySide6.QtWidgets import QListWidget, QTableWidget

    from tinyh5.ui.settings.apply import PAGES

    window.registry.action("edit.settings").trigger()
    dialog = window.settings_dialog()
    assert dialog is not None
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    assert dialog.accessibleName() == "Settings"
    pages = dialog.findChild(QListWidget, "settingsPages")
    assert pages is not None
    assert pages.accessibleName() == "Settings pages"
    tables = [t.accessibleName() for t in dialog.findChildren(QTableWidget)]
    assert "Memory accounts" in tables
    problems: list[str] = []
    for page in PAGES:
        dialog.show_page(page)
        shown = dialog.page_widget(page)
        qtbot.waitUntil(shown.isVisible, timeout=WAIT_MS)
        problems += [f"{page}: {describe(w)}" for w in focusable(dialog) if not spoken_name(w)]
    assert problems == []
    dialog.close()

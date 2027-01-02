"""MainWindow on the real services (contract 4.17, 8.2 "test_main_window.py"): layout and object
names (no dock widgets), the pages of the center, selection feeding the inspector, summary,
breadcrumb and status bar, failed opens, pane toggles, per-file banners, the worker notice, the
context menu, the debug overlay, copy / navigation / file actions, focus between panes, the
About dialog, CLI requests, the crash notice and what closing the window releases."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QContextMenuEvent, QGuiApplication, QPalette, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QMenu,
    QMessageBox,
    QSplitter,
    QToolButton,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.conftest import bring_back, make_gone, vanishing_folder
from tests.core.test_filehandle import CRASHED_SWMR_WRITER, SWMR_NOTICE
from tests.guard import allow_direct_reads
from tests.timing import ui_limit
from tests.ui.conftest import GridWindow, PlotWindow
from tinyh5.core.adapters import TABLE_SEP, table_target
from tinyh5.core.budget import DECODED_STRINGS, READ_SCRATCH
from tinyh5.core.util import library_versions
from tinyh5.services import tables as tables_module
from tinyh5.services.cells import NumberFormat
from tinyh5.services.cli import CliArgs, OpenRequest
from tinyh5.services.goto import GotoTarget
from tinyh5.services.gridgeom import CellRange
from tinyh5.services.plot_types import ColumnRef
from tinyh5.services.types import FileStateEvent, Kind
from tinyh5.services.worker_client import WorkerClient
from tinyh5.ui import main_window as main_window_module
from tinyh5.ui.about import AboutDialog
from tinyh5.ui.center.stack import CenterStack
from tinyh5.ui.crash import CrashHandler
from tinyh5.ui.inspector.panel import InspectorPanel
from tinyh5.ui.main_window import (
    DEFAULT_TREE_COLUMNS,
    INSPECTOR_MIN_WIDTH,
    TREE_MIN_WIDTH,
    MainWindow,
)
from tinyh5.ui.plot.model import PlotPoint
from tinyh5.ui.plot.runtime import PlotRuntime
from tinyh5.ui.statusbar import WORKER_NOTICE, MainStatusBar
from tinyh5.ui.theme.tokens import DARK, LIGHT
from tinyh5.ui.tree.panel import TreePanel
from tinyh5.ui.widgets.banner import Banner

pytestmark = pytest.mark.gui

WAIT_MS = 20_000


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def open_file(qtbot: QtBot, window: MainWindow, path: Path | str) -> int:
    """Open ``path`` through the open controller and wait for its row to settle."""
    before = {fid for fid, _ in window.model().files()}
    window.opener().open_paths([str(path)])
    model = window.model()

    def settled() -> bool:
        new = [fid for fid, _ in model.files() if fid not in before]
        return bool(new) and model.file_kind(new[0]) in (Kind.FILE, Kind.FILE_ERROR)

    qtbot.waitUntil(settled, timeout=WAIT_MS)
    file_id = next(fid for fid, _ in model.files() if fid not in before)
    qtbot.waitUntil(
        lambda: (ref := window.tree_view().current_ref()) is not None and ref.file_id == file_id,
        timeout=WAIT_MS,
    )
    return file_id


def go(qtbot: QtBot, window: MainWindow, file_id: int, path: str) -> None:
    """Navigate and wait until ``path`` is the current row."""
    window.navigation().go(file_id, path)
    wait_current(qtbot, window, file_id, path)


def wait_current(qtbot: QtBot, window: MainWindow, file_id: int, path: str) -> None:
    def there() -> bool:
        ref = window.tree_view().current_ref()
        return ref is not None and (ref.file_id, ref.path) == (file_id, path)

    qtbot.waitUntil(there, timeout=WAIT_MS)


def activate(qtbot: QtBot, window: QWidget) -> None:
    window.activateWindow()
    qtbot.waitUntil(window.isActiveWindow, timeout=10_000)


def wait_code_settled(qtbot: QtBot, window: MainWindow) -> None:
    """Wait until the Data tab shows the selected dataset and the Inspector's code reads its
    grid selection: the snippet follows the grid's on a 0 ms timer, after the grid has opened
    (which may come after the Inspector's own snippet, as on the Windows CI)."""

    def settled() -> None:
        grid = window.grid_panel().copy_code()
        assert grid is not None, "the Data tab's grid has not opened"
        shown = window.inspector().snippet()
        assert shown == grid, (shown, grid, window.inspector().isVisible())

    qtbot.waitUntil(settled, timeout=WAIT_MS)


def roomy(qtbot: QtBot, window: MainWindow) -> None:
    """Make ``window`` 1200x800: a first start on the 800 x 800 offscreen screen is smaller,
    too narrow for three wide panes."""
    window.resize(1200, 800)
    qtbot.waitUntil(lambda: window.splitter().width() == 1200, timeout=10_000)


def trigger(window: MainWindow, action_id: str) -> None:
    action = window.registry.action(action_id)
    assert action.isEnabled(), action_id
    action.trigger()


def clipboard_text() -> str:
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    return clipboard.text()


def expected_default_size(window: QWidget) -> tuple[int, int]:
    """A first start's window size: 1200x800, or less when the frame would not fit the
    available area of the window's screen."""
    area = window.screen().availableGeometry()
    frame = window.frameGeometry()
    margin_w, margin_h = frame.width() - window.width(), frame.height() - window.height()
    return min(1200, area.width() - margin_w), min(800, area.height() - margin_h)


@pytest.fixture
def opened_urls(monkeypatch: pytest.MonkeyPatch) -> list[QUrl]:
    """Record what the window would open with the desktop (Finder, the log folder)."""
    urls: list[QUrl] = []

    def record(url: QUrl) -> bool:
        urls.append(url)
        return True

    monkeypatch.setattr(main_window_module, "_open_url", record)
    return urls


# ---------------------------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------------------------
def test_layout_object_names_and_no_docks(main_window: MainWindow) -> None:
    w = main_window
    assert w.objectName() == "mainWindow"
    assert w.findChildren(QDockWidget) == []
    toolbar = w.toolbar()
    assert toolbar.objectName() == "mainToolbar"
    assert toolbar.height() == 40
    assert not toolbar.isMovable()
    assert toolbar.contextMenuPolicy() == Qt.ContextMenuPolicy.PreventContextMenu
    toolbar_ids = [a.objectName() for a in toolbar.actions() if a.objectName()]
    assert toolbar_ids[:3] == ["file.open", "go.back", "go.forward"]
    for action_id in ("file.open", "go.back", "go.forward"):
        button = toolbar.widgetForAction(w.registry.action(action_id))
        assert isinstance(button, QToolButton)
        assert (button.width(), button.height()) == (32, 32)
        assert button.accessibleName()
    assert w.breadcrumb().objectName() == "breadcrumb"
    assert w.breadcrumb().parent() is toolbar
    splitter = w.findChild(QSplitter, "mainSplitter")
    assert splitter is w.splitter()
    assert splitter.handleWidth() == 1
    panes = [splitter.widget(i) for i in range(splitter.count())]
    # Milestone 5b (4.5 #6): the sidebar is a vertical splitter, the tree panel above the
    # Search Results pane (hidden until first used)
    sidebar = panes[0]
    assert isinstance(sidebar, QSplitter)
    assert sidebar is w.sidebar()
    assert sidebar.objectName() == "sidebarSplitter"
    assert sidebar.orientation() == Qt.Orientation.Vertical
    assert sidebar.count() == 2
    tree_panel = sidebar.widget(0)
    assert isinstance(tree_panel, TreePanel)
    assert tree_panel.objectName() == "treePanel"
    assert tree_panel.minimumWidth() == TREE_MIN_WIDTH
    assert sidebar.widget(1) is w.search_pane()
    assert w.search_pane().objectName() == "searchPane"
    assert w.search_pane().isHidden()
    assert panes[1].findChild(CenterStack, "centerStack") is w.center()
    assert isinstance(panes[2], InspectorPanel)
    assert panes[2].objectName() == "inspectorPanel"
    assert panes[0].minimumWidth() == TREE_MIN_WIDTH == 200
    assert panes[2].minimumWidth() == INSPECTOR_MIN_WIDTH == 260
    assert [splitter.isCollapsible(i) for i in range(3)] == [True, False, True]
    status = w.statusBar()
    assert isinstance(status, MainStatusBar)
    assert status.objectName() == "statusBar"
    assert w.tree_view() is tree_panel.view
    assert w.inspector() is panes[2]
    # Right-clicking the toolbar shows no menu (QMainWindow's toolbar toggles are not
    # registry actions).
    point = QPoint(5, 5)
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, toolbar.mapToGlobal(point))
    QApplication.sendEvent(toolbar, event)
    assert QApplication.activePopupWidget() is None
    bar = w.registry.menu_bar()
    assert bar is not None
    if sys.platform == "darwin":
        assert bar.parent() is None
    else:
        assert bar is w.menuBar()


def test_the_toolbar_cannot_be_hidden(
    qtbot: QtBot,
    make_main_window: Callable[..., MainWindow],
    settings: Any,
    ci_fixture_path: Callable[[str], Path],
) -> None:
    """Back, Forward and the breadcrumb have no menu item to bring them back, so nothing may
    hide the toolbar: the menu bar's context menu (Windows/Linux) offers no "Main toolbar"
    toggle, and a saved state with a hidden toolbar (from an older build) shows it again, so
    Go to Path reaches its line edit."""
    w = make_main_window(platform="linux")
    assert w.createPopupMenu() is None
    bar = w.menuBar()
    point = bar.rect().center()
    QApplication.sendEvent(
        w,
        QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, bar.mapTo(w, point), bar.mapToGlobal(point)
        ),
    )
    assert QApplication.activePopupWidget() is None
    w.toolbar().hide()
    w.save_layout()
    again = make_main_window(platform="linux", settings=settings)
    assert again.toolbar().isVisible()
    activate(qtbot, again)
    open_file(qtbot, again, ci_fixture_path("zoo.h5"))
    trigger(again, "edit.goto_path")
    edit = again.breadcrumb().line_edit()
    qtbot.waitUntil(edit.hasFocus, timeout=10_000)
    assert edit.isVisible()


def test_default_layout(main_window: MainWindow) -> None:
    """No saved settings: 1200x800, or the screen's available area when smaller (offscreen:
    800 x 800 with 2 px frame margins), the whole frame on the screen; panes 280 | stretch |
    320 [S15]."""
    w = main_window
    assert (w.width(), w.height()) == expected_default_size(w)
    assert w.screen().availableGeometry().contains(w.frameGeometry())
    tree, center, inspector = w.pane_widths()
    assert tree == 280
    assert inspector == 320
    assert center > 0
    assert w.pane_visible("sidebar")
    assert w.pane_visible("inspector")
    assert w.registry.action("view.sidebar").isChecked()
    assert w.registry.action("view.inspector").isChecked()
    header = w.tree_view().horizontalHeader()
    assert (header.sectionSize(1), header.sectionSize(2)) == DEFAULT_TREE_COLUMNS
    assert header.sectionSize(0) >= 100  # the Name column keeps room in the 280 px pane


#: Builds a first-start window (empty INI) on each offscreen screen and prints its geometry.
_FIRST_START_CHILD = """
import json, sys, tempfile
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
app = QApplication(["tinyh5-test"])
from tinyh5.app import build_services
from tinyh5.core.budget import MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.paths import AppPaths
from tinyh5.services.settings import Settings
from tinyh5.ui.main_window import MainWindow
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import ThemeManager
root = Path(sys.argv[1])
services = build_services(
    MemoryBudget(64 * MiB), AppPaths(root / "c", root / "l", root / "k"), start_worker=False
)
icons = IconSet()
theme = ThemeManager(app, icons, preference="light")
shown = []
for i, screen in enumerate(app.screens()):
    w = MainWindow(services, theme, icons, Settings(root / f"{i}.ini"), fallback_data_font())
    w.setScreen(screen)
    w.restore_layout()
    w.show()
    shown.append((screen, w))
def report():
    out = {}
    for screen, w in shown:
        a, f, g = screen.availableGeometry(), w.frameGeometry(), w.geometry()
        out[screen.name()] = {
            "area": [a.x(), a.y(), a.width(), a.height()],
            "frame": [f.x(), f.y(), f.width(), f.height()],
            "size": [g.width(), g.height()],
        }
        w.release()
    print(json.dumps(out))
    services.shutdown(2.0)
    app.quit()
QTimer.singleShot(200, report)
app.exec()
"""


def test_first_start_fits_the_screen(tmp_path: Path) -> None:
    """On a 1920 x 1080 screen a first start is 1200x800 with its frame centred; on a 1280 x
    720 one (1920 x 1080 at 150 %) the window shrinks so that the title bar and the status
    bar stay on the screen (offscreen screens from a config file, in a child process)."""
    config = tmp_path / "screens.json"
    screens = [("big", 0, 1920, 1080), ("small", 1920, 1280, 720)]
    config.write_text(
        json.dumps(
            {
                "synchronousWindowSystemEvents": False,
                "windowFrameMargins": True,
                "screens": [
                    {"name": n, "x": x, "y": 0, "width": w, "height": h, "logicalDpi": 96}
                    for n, x, w, h in screens
                ],
            }
        )
    )
    from tests.ui import plotdriver

    env = {**os.environ, "QT_QPA_PLATFORM": plotdriver.offscreen_platform(config)}
    done = subprocess.run(
        [sys.executable, "-c", _FIRST_START_CHILD, str(tmp_path)],
        cwd=plotdriver.REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    report = json.loads(done.stdout.strip().splitlines()[-1])
    for name, result in report.items():
        ax, ay, aw, ah = result["area"]
        fx, fy, fw, fh = result["frame"]
        assert ax <= fx, (name, result)  # the title bar stays on the screen
        assert ay <= fy, (name, result)
        assert fx + fw <= ax + aw, (name, result)  # and the status bar too
        assert fy + fh <= ay + ah, (name, result)
    big, small = report["big"], report["small"]
    assert big["size"] == [1200, 800]
    fx, fy, fw, fh = big["frame"]
    assert (fx + fw // 2, fy + fh // 2) == (960, 540)  # centred on the screen
    assert small["size"][0] == 1200
    assert small["size"][1] < 720


# ---------------------------------------------------------------------------------------------
# center pages and selection
# ---------------------------------------------------------------------------------------------
def test_welcome_summary_and_empty_pages(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    assert w.center().page() == "welcome"
    assert not w.breadcrumb().copy_button().isEnabled()
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    qtbot.waitUntil(lambda: w.center().page() == "summary", timeout=WAIT_MS)
    assert w.summary().current() == (zoo, "/")
    w.tree_view().setCurrentIndex(w.model().index(-1, -1))  # nothing selected
    qtbot.waitUntil(lambda: w.center().page() == "empty", timeout=WAIT_MS)
    assert w.inspector().current() is None
    assert not w.breadcrumb().copy_button().isEnabled()
    w.services.browse.close_file(zoo)
    qtbot.waitUntil(lambda: w.center().page() == "welcome", timeout=WAIT_MS)
    assert w.model().files() == []


def test_selection_feeds_every_panel(
    qtbot: QtBot,
    make_main_window: Callable[..., MainWindow],
    settings: Any,
    ci_fixture_path: Callable[[str], Path],
) -> None:
    """A dataset row feeds the inspector, the summary (its tab chosen before the window was
    built, M3 7 #1), the breadcrumb, the status bar and the actions."""
    settings.set_dataset_tab("summary")
    w = make_main_window()
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes/int32")
    qtbot.waitUntil(lambda: w.inspector().current() == (zoo, "/dtypes/int32"), timeout=WAIT_MS)
    qtbot.waitUntil(lambda: w.inspector().info() is not None, timeout=WAIT_MS)
    assert w.summary().current() == (zoo, "/dtypes/int32")
    assert w.center().page() == "summary"
    assert w.breadcrumb().location() == (zoo, "/dtypes/int32")
    assert w.breadcrumb().copy_button().isEnabled()
    qtbot.waitUntil(lambda: "int32" in w.status().selection_text(), timeout=WAIT_MS)
    size = os.path.getsize(ci_fixture_path("zoo.h5"))
    assert w.status().file_size_text()
    assert w.services.browse.file_info(zoo).size_bytes == size  # type: ignore[union-attr]
    # Actions follow the selection (4.16).
    registry = w.registry
    for action_id in ("edit.copy_path", "edit.copy_name", "file.close", "file.refresh", "go.up"):
        assert registry.action(action_id).isEnabled(), action_id
    assert not registry.action("go.target").isEnabled()
    assert not registry.action("tree.toggle").isEnabled()
    go(qtbot, w, zoo, "/dtypes")
    assert registry.action("tree.toggle").isEnabled()


def test_expand_in_tree_is_offered_only_where_the_tree_would_expand(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    """A hard-link cycle row and link rows are never expanded by the tree, and an expanded row
    is expanded already: no "Expand in Tree" there (review spec-07). Collapsing the row in
    the tree offers it again."""
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    summary = w.summary()

    def buttons_at(path: str) -> list[str]:
        qtbot.waitUntil(
            lambda: (
                summary.current() == (zoo, path)
                and summary.info() is not None
                and bool(summary.cards())
            ),
            timeout=WAIT_MS,
        )
        return [key for card in summary.cards() for key in card.buttons]

    for path in ("/cycle/root", "/links/soft_to_group", "/links/external_self"):
        go(qtbot, w, zoo, path)
        assert "expand" not in buttons_at(path), path
        if path == "/cycle/root":
            ref = w.tree_view().current_ref()
            assert ref is not None
            assert ref.kind == Kind.CYCLE
    go(qtbot, w, zoo, "/")
    model = w.model()
    flat = model.flat_row_of(zoo, "/")
    assert flat is not None
    if not model.group_stats(zoo, "/").expanded:  # type: ignore[union-attr]
        model.expand_row(flat)
    qtbot.waitUntil(lambda: "expand" not in buttons_at("/"), timeout=WAIT_MS)
    model.collapse_row(flat)
    qtbot.waitUntil(lambda: "expand" in buttons_at("/"), timeout=WAIT_MS)
    model.expand_row(flat)
    qtbot.waitUntil(lambda: "expand" not in buttons_at("/"), timeout=WAIT_MS)


def test_window_title_follows_the_selection(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    assert w.windowTitle() == "TinyH5"
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    qtbot.waitUntil(lambda: w.windowTitle() == "zoo.h5 — TinyH5", timeout=WAIT_MS)
    w.services.browse.close_file(zoo)
    qtbot.waitUntil(lambda: w.windowTitle() == "TinyH5", timeout=WAIT_MS)


def test_the_window_title_shortens_a_long_file_name(
    qtbot: QtBot, main_window: MainWindow, tmp_path: Path
) -> None:
    w = main_window
    path = tmp_path / ("t" * 240 + ".h5")
    with h5py.File(path, "w") as f:
        f.create_group("g")
    open_file(qtbot, w, path)
    qtbot.waitUntil(lambda: w.windowTitle().endswith(" — TinyH5"), timeout=WAIT_MS)
    shown = w.windowTitle().removesuffix(" — TinyH5")
    assert len(shown) == main_window_module.TITLE_NAME_MAX
    assert "…" in shown
    assert shown.endswith(".h5")


def test_failed_open_shows_the_error(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    bad = open_file(qtbot, w, ci_fixture_path("bad_not_hdf5.bin"))
    assert w.model().file_kind(bad) == Kind.FILE_ERROR
    qtbot.waitUntil(lambda: w.summary().state.state() == "error", timeout=WAIT_MS)
    assert w.center().page() == "summary"
    qtbot.waitUntil(lambda: w.inspector().overview_page.state() == "error", timeout=WAIT_MS)
    registry = w.registry
    assert registry.action("tree.activate").isEnabled()  # Retry
    assert registry.action("tree.activate").text() == "Retry"
    assert not registry.action("file.refresh").isEnabled()
    assert not registry.action("edit.copy_name").isEnabled()


def test_cli_requests_and_notices(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = str(ci_fixture_path("zoo.h5"))
    w.process_cli(
        CliArgs((OpenRequest(zoo, "/dtypes/int8"),), ("Unknown option ignored: -x",), None)
    )
    qtbot.waitUntil(
        lambda: (ref := w.tree_view().current_ref()) is not None and ref.path == "/dtypes/int8",
        timeout=WAIT_MS,
    )
    assert w.status().notice_text() == "Unknown option ignored: -x"


# ---------------------------------------------------------------------------------------------
# panes
# ---------------------------------------------------------------------------------------------
def test_pane_toggles_keep_the_last_width(
    qtbot: QtBot, main_window: MainWindow, settings: Any
) -> None:
    w = main_window
    roomy(qtbot, w)
    splitter = w.splitter()
    splitter.setSizes([300, 520, 380])
    tree_w, _center, inspector_w = w.pane_widths()
    activate(qtbot, w)
    w.inspector().setFocus(Qt.FocusReason.OtherFocusReason)
    trigger(w, "view.inspector")
    assert not w.pane_visible("inspector")
    focus = QApplication.focusWidget()  # focus left the hidden pane for the center
    assert focus is not None
    assert w.center().isAncestorOf(focus) or focus is w.center()
    assert w.inspector().isHidden()
    assert not w.registry.action("view.inspector").isChecked()
    assert settings.panel_visible("inspector") is False
    assert w.last_widths()[1] == inspector_w
    trigger(w, "view.inspector")
    assert w.pane_visible("inspector")
    assert w.pane_widths()[2] == inspector_w
    assert settings.panel_visible("inspector") is True
    trigger(w, "view.sidebar")
    assert not w.pane_visible("sidebar")
    trigger(w, "view.sidebar")
    assert w.pane_widths()[0] == tree_w
    # Focusing a hidden pane shows it first (no file yet: the tree panel's filter field).
    trigger(w, "view.sidebar")
    activate(qtbot, w)
    trigger(w, "view.focus_tree")
    assert w.pane_visible("sidebar")
    qtbot.waitUntil(w.tree_panel().filter_edit.hasFocus, timeout=10_000)


def test_pane_dragged_to_zero_is_hidden(
    qtbot: QtBot, main_window: MainWindow, settings: Any
) -> None:
    w = main_window
    roomy(qtbot, w)
    splitter = w.splitter()
    splitter.setSizes([280, 600, 340])
    assert w.last_widths() == (280, 340)
    splitter.setSizes([280, 940, 0])  # what a drag of the handle to the edge leaves
    handle = splitter.handle(2)
    qtbot.mouseRelease(handle, Qt.MouseButton.LeftButton, pos=QPoint(2, 10))
    qtbot.waitUntil(w.inspector().isHidden, timeout=10_000)
    assert settings.panel_visible("inspector") is False
    assert not w.registry.action("view.inspector").isChecked()
    trigger(w, "view.inspector")
    assert w.pane_widths()[2] == 340


# ---------------------------------------------------------------------------------------------
# banners and notices
# ---------------------------------------------------------------------------------------------
def test_file_state_banners(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    browse = w.services.browse
    browse.fileStateChanged.emit(FileStateEvent(zoo, "changed", None))
    (banner,) = w.banners()
    assert banner.severity == "warning"
    assert banner.message() == "'zoo.h5' changed on disk."
    assert [b.text() for b in banner.buttons()] == ["Refresh File", "Close File"]
    assert banner.toolTip() == str(ci_fixture_path("zoo.h5"))
    browse.fileStateChanged.emit(FileStateEvent(zoo, "unreachable", None))
    (banner,) = w.banners()
    assert banner.message() == "'zoo.h5' is not responding (slow or network storage)."
    assert [b.text() for b in banner.buttons()] == ["Close File"]
    browse.fileStateChanged.emit(FileStateEvent(zoo, "ok", None))
    assert w.banners() == []
    browse.fileStateChanged.emit(FileStateEvent(zoo, "gone", None))
    (banner,) = w.banners()
    assert banner.severity == "error"
    assert banner.message() == "'zoo.h5' was deleted, moved or replaced."
    assert [b.text() for b in banner.buttons()] == ["Close File"]  # until the stat probe answers
    # zoo.h5 is still there (as after a replace): the probe's answer adds Reopen
    qtbot.waitUntil(lambda: banner_buttons(w) == ["Reopen", "Close File"], timeout=WAIT_MS)
    w.banners()[0].buttons()[1].click()  # Close File
    qtbot.waitUntil(lambda: w.model().files() == [], timeout=WAIT_MS)
    assert w.banners() == []


def banner_buttons(w: MainWindow) -> list[str]:
    """Button texts of the window's first banner ([] when there is none)."""
    banners = w.banners()
    return [b.text() for b in banners[0].buttons()] if banners else []


def test_gone_banner_offers_reopen_only_when_the_path_is_back(
    qtbot: QtBot,
    main_window: MainWindow,
    ci_fixture_path: Callable[[str], Path],
    tmp_path: Path,
) -> None:
    """A deleted file's banner offers Close File only; once the path exists again (checked by
    the stat probe when one of its objects is selected) it also offers Reopen, which opens the
    file anew at the object last selected (7.5). On Windows, which refuses to delete an open
    file, the folder link on its path is removed, then made again to a new copy."""
    w = main_window
    zoo = ci_fixture_path("zoo.h5")
    copy = vanishing_folder(tmp_path) / "copy.h5"
    shutil.copyfile(zoo, copy)
    gone = open_file(qtbot, w, copy)
    go(qtbot, w, gone, "/dtypes")
    make_gone(copy)
    w.services.browse.check_files()
    qtbot.waitUntil(lambda: banner_buttons(w) == ["Close File"], timeout=WAIT_MS)

    def window_probe_answered() -> None:
        """The window's own probe of the missing path has answered once a later request
        has (one stat at a time), and its answer is handled on the next pass."""
        probed: list[bool] = []
        w.services.stat.check([str(copy)], lambda _results: probed.append(True))
        qtbot.waitUntil(lambda: bool(probed), timeout=WAIT_MS)
        passes: list[bool] = []
        QTimer.singleShot(0, lambda: passes.append(True))
        qtbot.waitUntil(lambda: bool(passes), timeout=WAIT_MS)

    window_probe_answered()
    assert banner_buttons(w) == ["Close File"]
    go(qtbot, w, gone, "/groups")
    summary = w.summary()
    qtbot.waitUntil(lambda: summary.state.state() == "error", timeout=WAIT_MS)
    assert "Reopen" not in [b.text() for b in summary.state.error_state.action_buttons()]
    window_probe_answered()  # the probe of this selection, before the file comes back
    bring_back(copy, zoo)
    go(qtbot, w, gone, "/links")
    qtbot.waitUntil(lambda: banner_buttons(w) == ["Reopen", "Close File"], timeout=WAIT_MS)
    w.banners()[0].buttons()[0].click()
    qtbot.waitUntil(
        lambda: (
            (ref := w.tree_view().current_ref()) is not None
            and ref.file_id != gone
            and ref.path == "/links"
        ),
        timeout=WAIT_MS,
    )
    assert [fid for fid, _ in w.model().files()] != [gone]
    assert w.banners() == []


def test_changed_banner_refresh_button(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    w.services.browse.fileStateChanged.emit(FileStateEvent(zoo, "changed", None))
    with qtbot.waitSignal(w.services.browse.fileRefreshed, timeout=WAIT_MS):
        w.banners()[0].buttons()[0].click()  # Refresh File
    qtbot.waitUntil(lambda: w.banners() == [], timeout=WAIT_MS)


@pytest.fixture
def swmr_file(tmp_path: Path) -> Path:
    """A file whose SWMR writer ended without closing it (superblock flags left set): TinyH5
    opens it in SWMR read mode with the SWMR notice. The writer crashes hard (``os._exit``
    leaves the flags set on POSIX; on Windows the HDF5 DLL's exit cleanup would clear them, so
    it calls ``TerminateProcess`` there)."""
    path = tmp_path / "swmr.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f.create_dataset("data", data=np.arange(10), maxshape=(None,), chunks=(10,))
    subprocess.run([sys.executable, "-c", CRASHED_SWMR_WRITER, str(path)], check=True, timeout=60)
    return path


def test_swmr_notice_banner_follows_the_selection(
    qtbot: QtBot,
    main_window: MainWindow,
    swmr_file: Path,
    ci_fixture_path: Callable[[str], Path],
) -> None:
    w = main_window
    swmr = open_file(qtbot, w, swmr_file)
    info = w.services.browse.file_info(swmr)
    assert info is not None
    assert info.is_swmr
    assert info.notice == SWMR_NOTICE  # Windows reads SWMR files without HDF5's locking
    qtbot.waitUntil(lambda: len(w.banners()) == 1, timeout=WAIT_MS)
    (banner,) = w.banners()
    assert banner.severity == "info"
    assert banner.message() == SWMR_NOTICE
    assert [b.text() for b in banner.buttons()] == ["Refresh File"]
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    qtbot.waitUntil(lambda: w.banners() == [], timeout=WAIT_MS)  # another file's object
    go(qtbot, w, swmr, "/data")
    qtbot.waitUntil(lambda: len(w.banners()) == 1, timeout=WAIT_MS)
    with qtbot.waitSignal(w.services.browse.fileRefreshed, timeout=WAIT_MS):
        w.banners()[0].buttons()[0].click()
    qtbot.waitUntil(lambda: len(w.banners()) == 1, timeout=WAIT_MS)  # the reload's notice
    # Dismissed: it stays away while the user moves between the files.
    close = w.banners()[0].close_button()
    assert close is not None
    close.click()
    qtbot.waitUntil(lambda: all(b.isHidden() for b in w.banners()), timeout=WAIT_MS)
    go(qtbot, w, zoo, "/dtypes")
    go(qtbot, w, swmr, "/data")
    assert all(b.isHidden() for b in w.banners())


def test_worker_unavailable_notice(qtbot: QtBot, main_window: MainWindow) -> None:
    w = main_window
    browse = w.services.browse
    restart = w.registry.action("view.restart_worker")
    assert not restart.isEnabled()
    browse.workerStateChanged.emit("unavailable")
    assert w.status().notice_text() == WORKER_NOTICE
    assert w.status().notice_severity() == "warning"
    button = w.status().notice_button()
    assert button is not None
    assert button.text() == restart.text()
    browse.workerStateChanged.emit("ready")
    assert w.status().notice_text() is None


def test_worker_process_loads_no_qt(qtbot: QtBot, main_window: MainWindow) -> None:
    """The spawn child re-imports the main module; nothing on its import path may load Qt."""
    worker = main_window.services.worker
    assert isinstance(worker, WorkerClient)
    qtbot.waitUntil(lambda: worker.state == "ready", timeout=WAIT_MS)
    info = worker.worker_info
    assert info is not None
    assert info["qt_modules"] == []
    assert info["pyside6"] is False


# ---------------------------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------------------------
def test_context_menu_from_the_tree(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/links/soft")
    w.tree_view().open_context_menu()  # what the Menu key and Shift+F10 do
    qtbot.waitUntil(lambda: isinstance(QApplication.activePopupWidget(), QMenu), timeout=10_000)
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    assert menu.objectName() == "treeContextMenu"
    ids = [a.objectName() for a in menu.actions() if not a.isSeparator()]
    assert ids[0] == "go.target"
    assert all(w.registry.action(i) for i in ids)
    menu.close()
    qtbot.waitUntil(lambda: not shiboken6.isValid(menu) or not menu.isVisible(), timeout=10_000)


def test_debug_overlay_shortcut(qtbot: QtBot, main_window: MainWindow) -> None:
    w = main_window
    activate(qtbot, w)
    mods = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
    qtbot.keyClick(w, Qt.Key.Key_D, mods)
    assert w.overlay().is_active()
    assert w.registry.action("view.debug_overlay").isChecked()
    assert w.watchdog().running
    qtbot.waitUntil(lambda: "max gap" in w.overlay().text(), timeout=10_000)
    qtbot.keyClick(w, Qt.Key.Key_D, mods)
    assert not w.overlay().is_active()
    assert not w.registry.action("view.debug_overlay").isChecked()
    assert not w.watchdog().running


def test_copy_actions(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    path = ci_fixture_path("zoo.h5")
    zoo = open_file(qtbot, w, path)
    trigger(w, "edit.copy_path")
    assert clipboard_text() == str(path)  # a file row: the file's path
    trigger(w, "edit.copy_name")
    assert clipboard_text() == "zoo.h5"
    go(qtbot, w, zoo, "/dtypes/int32")
    trigger(w, "edit.copy_path")
    assert clipboard_text() == "/dtypes/int32"
    trigger(w, "edit.copy_name")
    assert clipboard_text() == "int32"
    trigger(w, "edit.copy")  # no text selection: the row's path
    assert clipboard_text() == "/dtypes/int32"
    field = w.tree_panel().filter_edit
    field.setText("selected words")
    field.setSelection(0, 8)
    activate(qtbot, w)
    field.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(field.hasFocus, timeout=10_000)
    trigger(w, "edit.copy")
    assert clipboard_text() == "selected"
    field.clear()
    wait_code_settled(qtbot, w)
    trigger(w, "edit.copy_code")
    assert clipboard_text() == w.inspector().snippet()
    assert "h5py.File" in clipboard_text()


def test_select_all_selects_the_whole_text_of_a_focused_text_view(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    """``data.select_all`` (Ctrl/Cmd+A, a window shortcut since M3) takes the key from text
    views while it is enabled, so its handler selects their text (4.7): the read-only Inspector
    code view and the editable filter field (wave-3a gate; the grid branch comes with the
    window's grid, W3-A2)."""
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes/int32")
    wait_code_settled(qtbot, w)  # the code no longer changes under the keystroke
    activate(qtbot, w)
    view = w.inspector().code_view
    text = view.toPlainText()
    assert len(text) > 20
    cursor = view.textCursor()
    cursor.setPosition(0)
    cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
    view.setTextCursor(cursor)
    view.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(view.hasFocus, timeout=10_000)
    action = w.registry.action("data.select_all")
    qtbot.waitUntil(action.isEnabled, timeout=WAIT_MS)
    QTest.keyClick(view, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    selected = view.textCursor().selectedText().replace(" ", "\n")
    assert selected == text
    field = w.tree_panel().filter_edit
    field.setText("some words")
    field.setSelection(0, 4)
    field.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(field.hasFocus, timeout=10_000)
    qtbot.waitUntil(action.isEnabled, timeout=WAIT_MS)
    trigger(w, "data.select_all")
    assert field.selectedText() == "some words"
    field.clear()


def test_go_target_up_back_and_forward(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/links/soft")
    assert w.registry.action("go.target").isEnabled()
    trigger(w, "go.target")
    wait_current(qtbot, w, zoo, "/dtypes/int32")
    trigger(w, "go.up")
    wait_current(qtbot, w, zoo, "/dtypes")
    qtbot.waitUntil(lambda: w.registry.action("go.back").isEnabled(), timeout=WAIT_MS)
    trigger(w, "go.back")
    wait_current(qtbot, w, zoo, "/dtypes/int32")
    qtbot.waitUntil(lambda: w.registry.action("go.forward").isEnabled(), timeout=WAIT_MS)
    trigger(w, "go.forward")
    wait_current(qtbot, w, zoo, "/dtypes")
    # Return on a link row does what Go to Target does (tree.activate).
    go(qtbot, w, zoo, "/links/soft_to_group")
    activate(qtbot, w)
    view = w.tree_view()
    view.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(view.hasFocus, timeout=10_000)
    qtbot.keyClick(view, Qt.Key.Key_Return)
    wait_current(qtbot, w, zoo, "/groups/compact_3")


def test_missing_path_is_an_inline_error_and_the_enclosing_group_returns(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    """Go to Path to a missing object: the center shows "Nothing exists at ..." while the tree
    keeps the deepest group; Go to Enclosing Group, which selects the row that is already
    selected, brings the group's summary back (lead fix, wave 3)."""
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes")
    summary = w.summary()
    qtbot.waitUntil(lambda: summary.state.state() == "content", timeout=WAIT_MS)
    w.breadcrumb().pathEntered.emit((zoo, "/dtypes/no_such_dataset"))
    qtbot.waitUntil(lambda: summary.state.state() == "error", timeout=WAIT_MS)
    assert w.center().page() == "summary"
    error = summary.state.error_state
    assert error.message() == "Nothing exists at '/dtypes/no_such_dataset' in this file."
    wait_current(qtbot, w, zoo, "/dtypes")
    assert w.inspector().current() == (zoo, "/dtypes")
    buttons = error.action_buttons()
    assert [b.text() for b in buttons] == ["Go to Enclosing Group"]
    buttons[0].click()
    qtbot.waitUntil(lambda: summary.state.state() == "content", timeout=WAIT_MS)
    assert summary.current() == (zoo, "/dtypes")
    wait_current(qtbot, w, zoo, "/dtypes")
    # the same through the breadcrumb: a failure, then the current row's own segment
    w.breadcrumb().pathEntered.emit((zoo, "/dtypes/still_missing"))
    qtbot.waitUntil(lambda: summary.state.state() == "error", timeout=WAIT_MS)
    w.breadcrumb().segmentActivated.emit((zoo, "/dtypes"))
    qtbot.waitUntil(lambda: summary.state.state() == "content", timeout=WAIT_MS)
    assert summary.current() == (zoo, "/dtypes")


def test_open_target_file_of_an_external_link(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/links/external")
    assert w.registry.action("file.open_target").isEnabled()
    trigger(w, "file.open_target")
    target = os.path.normcase(str(ci_fixture_path("zoo_external.h5")))

    def opened() -> bool:
        return any(
            os.path.normcase(w.services.browse.file_path(fid) or "") == target
            for fid, _ in w.model().files()
        )

    qtbot.waitUntil(opened, timeout=WAIT_MS)


def test_close_reopen_refresh_and_close_all(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    wide = open_file(qtbot, w, ci_fixture_path("wide_group.h5"))
    go(qtbot, w, zoo, "/dtypes/int8")
    with qtbot.waitSignal(w.services.browse.fileRefreshed, timeout=WAIT_MS):
        trigger(w, "file.refresh")
    wait_current(qtbot, w, zoo, "/dtypes/int8")  # the selection survives the reload
    go(qtbot, w, zoo, "/dtypes")
    assert not w.registry.action("file.reopen_closed").isEnabled()
    trigger(w, "file.close")
    qtbot.waitUntil(lambda: [f for f, _ in w.model().files()] == [wide], timeout=WAIT_MS)
    qtbot.waitUntil(lambda: w.registry.action("file.reopen_closed").isEnabled(), timeout=WAIT_MS)
    trigger(w, "file.reopen_closed")
    qtbot.waitUntil(
        lambda: (ref := w.tree_view().current_ref()) is not None and ref.path == "/dtypes",
        timeout=WAIT_MS,
    )
    assert len(w.model().files()) == 2
    trigger(w, "file.close_all")
    qtbot.waitUntil(lambda: w.model().files() == [], timeout=WAIT_MS)
    assert w.center().page() == "welcome"
    assert not w.registry.action("file.close_all").isEnabled()
    assert not w.registry.action("edit.filter").isEnabled()


def test_close_all_of_200_files_stays_responsive(
    qtbot: QtBot, main_window: MainWindow, tmp_path: Path
) -> None:
    """Close All is one batch (review conc-4): the services close the files with one
    display-name pass, the tree removes the rows per run of adjacent rows and the window
    updates its actions once (it did about 1 ms of work per file: 192 ms for 200 files)."""
    paths: list[str] = []
    for folder in range(10):
        directory = tmp_path / f"folder {folder}"
        directory.mkdir()
        for name in range(20):  # 20 names in 10 folders: display names need their folders
            path = directory / f"f{name:02d}.h5"
            with h5py.File(path, "w") as f:
                f.create_group("g")
            paths.append(str(path))
    w = main_window
    model = w.model()
    w.opener().open_paths(paths)
    qtbot.waitUntil(
        lambda: (
            len(model.files()) == 200
            and all(model.file_kind(fid) == Kind.FILE for fid, _ in model.files())
        ),
        timeout=60_000,
    )
    removals: list[float] = []
    model.rowsRemoved.connect(lambda *_args: removals.append(time.perf_counter()))
    closed: list[float] = []  # each file's fileClosed, after the window's own slots ran
    w.services.browse.fileClosed.connect(lambda _event: closed.append(time.perf_counter()))
    cpu0 = time.thread_time()
    t0 = time.perf_counter()
    w._close_all()
    t1 = time.perf_counter()
    elapsed_ms = (t1 - t0) * 1e3
    cpu_ms = (time.thread_time() - cpu0) * 1e3

    def phases() -> str:
        """Where the time went (the slow Windows run's evidence): UI-thread CPU far below the
        wall time means it waited (for the GIL, say), not worked."""
        if not closed or not removals:
            return f"{len(closed)} fileClosed, {len(removals)} removals"
        steps = [
            ("to the first fileClosed", t0, closed[0]),
            (f"{len(closed)} fileClosed", closed[0], closed[-1]),
            ("display names and rows removed", closed[-1], removals[0]),
            ("the rest (actions)", removals[0], t1),
        ]
        return "; ".join(f"{name} {(b - a) * 1e3:.1f}" for name, a, b in steps)

    assert elapsed_ms <= ui_limit(50), (
        f"Close All took {elapsed_ms:.1f} ms, {cpu_ms:.0f} ms of it UI-thread CPU (ms: {phases()})"
    )
    assert model.files() == []
    assert len(removals) == 1  # one run of 200 adjacent file rows
    qtbot.waitUntil(lambda: w.center().page() == "welcome", timeout=WAIT_MS)
    qtbot.waitUntil(lambda: not w.registry.action("file.close_all").isEnabled(), timeout=WAIT_MS)


def test_close_all_runs_the_closes_after_its_batch(
    qtbot: QtBot, main_window: MainWindow, tmp_path: Path
) -> None:
    """Close All holds the I/O thread (``IoService.hold``) while it submits the closes, sends
    every ``fileClosed`` and removes the rows: beside the batch the 200 closes made the UI
    thread wait for the GIL for longer than it worked (82 ms for 28 ms of work); after it they
    all run."""
    paths: list[str] = []
    for name in range(5):
        path = tmp_path / f"f{name}.h5"
        with h5py.File(path, "w") as f:
            f.create_group("g")
        paths.append(str(path))
    w = main_window
    model = w.model()
    io = w.services.io
    w.opener().open_paths(paths)
    qtbot.waitUntil(
        lambda: (
            len(model.files()) == 5
            and all(model.file_kind(fid) == Kind.FILE for fid, _ in model.files())
        ),
        timeout=WAIT_MS,
    )
    t0 = time.perf_counter_ns()

    def closes() -> int:
        """Close jobs started since ``t0`` (ended, or running now)."""
        running = io.busy()
        ran = [t for t in io.trace() if t.label == "close file" and t.t_start_ns >= t0]
        return len(ran) + (running is not None and running.label == "close file")

    during: list[tuple[bool, int]] = []
    w.services.browse.fileClosed.connect(lambda _event: during.append((io.held, closes())))
    removed: list[tuple[bool, int]] = []
    model.rowsRemoved.connect(lambda *_args: removed.append((io.held, closes())))
    w._close_all()
    assert during == [(True, 0)] * 5
    assert removed == [(True, 0)]
    assert not io.held
    qtbot.waitUntil(lambda: closes() == 5, timeout=WAIT_MS)


def test_closing_a_file_keeps_the_selection_on_the_history_entry(
    qtbot: QtBot,
    main_window: MainWindow,
    ci_fixture_path: Callable[[str], Path],
    tmp_path: Path,
) -> None:
    """Closing a file drops its history entries and the tree selects a remaining file's root,
    which records nothing: the window then shows the history's current entry, so Back goes
    to the entry before the place shown."""
    w = main_window
    nav = w.navigation()
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes/int8")
    wide = open_file(qtbot, w, ci_fixture_path("wide_group.h5"))
    for file_id, path in ((wide, "/wide/c0000005"), (zoo, "/links/soft"), (wide, "/_pool")):
        go(qtbot, w, file_id, path)
        qtbot.waitUntil(lambda: not nav.busy, timeout=WAIT_MS)
    trigger(w, "file.close")
    qtbot.waitUntil(lambda: [f for f, _ in w.model().files()] == [zoo], timeout=WAIT_MS)
    wait_current(qtbot, w, zoo, "/links/soft")
    entry = nav.history.current()
    assert entry is not None
    assert (entry.file_id, entry.path) == (zoo, "/links/soft")
    qtbot.waitUntil(lambda: w.summary().current() == (zoo, "/links/soft"), timeout=WAIT_MS)
    assert not w.registry.action("go.forward").isEnabled()
    trigger(w, "go.back")
    wait_current(qtbot, w, zoo, "/dtypes/int8")
    # Closing a file that does not hold the selection leaves it alone, even on a row the
    # history does not record (a failed open's row).
    wide = open_file(qtbot, w, ci_fixture_path("wide_group.h5"))
    failed = open_file(qtbot, w, tmp_path / "missing.h5")
    assert w.model().file_kind(failed) == Kind.FILE_ERROR
    w.services.browse.close_file(wide)
    passes: list[bool] = []
    QTimer.singleShot(0, lambda: passes.append(True))  # after the window's own next pass
    qtbot.waitUntil(lambda: bool(passes), timeout=WAIT_MS)
    ref = w.tree_view().current_ref()
    assert ref is not None
    assert (ref.file_id, ref.kind) == (failed, Kind.FILE_ERROR)


def test_reveal_opens_the_folder(
    qtbot: QtBot,
    main_window: MainWindow,
    ci_fixture_path: Callable[[str], Path],
    opened_urls: list[QUrl],
) -> None:
    w = main_window
    path = ci_fixture_path("zoo.h5")
    open_file(qtbot, w, path)
    trigger(w, "file.reveal")
    # Compare paths: QUrl.toLocalFile() gives "/" separators on Windows too, str(Path) "\\".
    assert [Path(u.toLocalFile()) for u in opened_urls] == [path.parent]


def test_filter_and_go_to_path(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    activate(qtbot, w)
    trigger(w, "edit.filter")
    qtbot.waitUntil(w.tree_panel().filter_edit.hasFocus, timeout=10_000)
    trigger(w, "edit.goto_path")
    edit = w.breadcrumb().line_edit()
    qtbot.waitUntil(edit.hasFocus, timeout=10_000)
    assert w.breadcrumb().is_editing()
    edit.setText("/dtypes/float64")
    qtbot.keyClick(edit, Qt.Key.Key_Return)
    wait_current(qtbot, w, zoo, "/dtypes/float64")


def test_collapse_all_waits_for_the_filter_to_clear(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    """The filtered tree ignores Collapse All, so it is disabled while a filter is applied."""
    w = main_window
    open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    collapse = w.registry.action("view.collapse_all")
    assert collapse.isEnabled()
    w.tree_panel().filter_edit.setText("int")
    qtbot.waitUntil(lambda: w.model().filtering, timeout=WAIT_MS)
    assert not collapse.isEnabled()
    w.tree_panel().filter_edit.clear()
    qtbot.waitUntil(lambda: not w.model().filtering, timeout=WAIT_MS)
    assert collapse.isEnabled()


def test_focus_panes(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes/int32")
    qtbot.waitUntil(lambda: w.inspector().info() is not None, timeout=WAIT_MS)
    activate(qtbot, w)

    def pane_of_focus() -> str:
        focus = QApplication.focusWidget()
        assert focus is not None
        for name, pane in (
            ("tree", w.tree_panel()),
            ("center", w.center()),
            ("inspector", w.inspector()),
        ):
            if pane is focus or pane.isAncestorOf(focus):
                return name
        return "other"

    trigger(w, "view.focus_tree")
    qtbot.waitUntil(lambda: pane_of_focus() == "tree", timeout=10_000)
    trigger(w, "view.focus_inspector")
    qtbot.waitUntil(lambda: pane_of_focus() == "inspector", timeout=10_000)
    trigger(w, "view.focus_center")
    qtbot.waitUntil(lambda: pane_of_focus() == "center", timeout=10_000)
    order = []
    for _ in range(3):
        trigger(w, "view.next_pane")
        qtbot.waitUntil(lambda: pane_of_focus() != "other", timeout=10_000)
        order.append(pane_of_focus())
    assert order == ["inspector", "tree", "center"]
    trigger(w, "view.prev_pane")
    qtbot.waitUntil(lambda: pane_of_focus() == "tree", timeout=10_000)
    trigger(w, "view.inspector")  # hidden panes are skipped
    trigger(w, "view.prev_pane")
    qtbot.waitUntil(lambda: pane_of_focus() == "center", timeout=10_000)


def test_theme_actions(main_window: MainWindow, settings: Any) -> None:
    w = main_window
    theme = w._theme  # the icons_theme manager (light)
    trigger(w, "view.theme_cycle")
    assert theme.preference() == "dark"
    assert w.registry.action("view.theme_dark").isChecked()
    trigger(w, "view.theme_system")
    assert theme.preference() == "system"
    trigger(w, "view.theme_light")
    assert theme.preference() == "light"
    assert w.registry.action("view.theme_light").isChecked()
    w.save_layout()
    assert settings.theme() == "light"


def test_os_scheme_follows_only_the_system_preference(
    qtbot: QtBot, main_window: MainWindow, icons_theme: Any
) -> None:
    """Section 9's cocoa check, offscreen: with preference System an OS switch to dark
    re-themes the window within 1 s; with Light it does not (offscreen reports no scheme of
    its own, so the OS change is delivered as cocoa's colorSchemeChanged would)."""
    w = main_window
    theme = icons_theme.theme
    window_color = QPalette.ColorRole.Window
    trigger(w, "view.theme_system")
    theme.on_os_scheme(Qt.ColorScheme.Dark)
    qtbot.waitUntil(lambda: w.palette().color(window_color).name() == DARK.window, timeout=1000)
    assert w.registry.action("view.theme_system").isChecked()
    trigger(w, "view.theme_light")
    qtbot.waitUntil(lambda: w.palette().color(window_color).name() == LIGHT.window, timeout=1000)
    with qtbot.assertNotEmitted(theme.changed):  # applied synchronously when it applies
        theme.on_os_scheme(Qt.ColorScheme.Dark)
    assert w.palette().color(window_color).name() == LIGHT.window
    assert w.registry.action("view.theme_light").isChecked()


def test_tasks_memory_and_fullscreen(qtbot: QtBot, main_window: MainWindow) -> None:
    w = main_window
    tasks = w.services.tasks
    assert not w.registry.action("view.tasks").isEnabled()
    task = tasks.add("Counting links in /wide", None, show_after_ms=0)
    qtbot.waitUntil(lambda: w.registry.action("view.tasks").isEnabled(), timeout=10_000)
    trigger(w, "view.tasks")
    popup = w.status().task_indicator().popup()
    assert popup is not None
    qtbot.waitUntil(popup.isVisible, timeout=10_000)
    popup.close()
    tasks.finish(task)
    qtbot.waitUntil(lambda: not w.registry.action("view.tasks").isEnabled(), timeout=10_000)
    trigger(w, "view.memory")
    details = w.status().gauge().details_popup()
    assert details is not None
    qtbot.waitUntil(details.isVisible, timeout=10_000)
    details.close()
    trigger(w, "view.fullscreen")
    qtbot.waitUntil(w.isFullScreen, timeout=10_000)
    assert w.registry.action("view.fullscreen").isChecked()
    trigger(w, "view.fullscreen")
    qtbot.waitUntil(lambda: not w.isFullScreen(), timeout=10_000)
    assert not w.registry.action("view.fullscreen").isChecked()


def test_about_dialog(qtbot: QtBot, main_window: MainWindow, opened_urls: list[QUrl]) -> None:
    w = main_window
    trigger(w, "help.about")
    dialog = w.findChild(AboutDialog, "aboutDialog")
    assert isinstance(dialog, AboutDialog)
    qtbot.waitUntil(dialog.isVisible, timeout=10_000)
    assert not dialog.isModal()
    text = dialog.version_text()
    for value in library_versions().values():
        assert value in text
    import PySide6
    from PySide6.QtCore import qVersion

    assert qVersion() in text
    assert PySide6.__version__ in text
    assert text.startswith("TinyH5 ")
    dialog.copy_button.click()
    assert clipboard_text() == text
    dialog.log_button.click()
    assert [Path(u.toLocalFile()) for u in opened_urls] == [w.services.paths.log_dir]
    notices = dialog.notices.toPlainText()
    for name in ("PySide6", "LGPLv3", "h5py", "HDF5", "hdf5plugin", "NumPy", "platformdirs"):
        assert name in notices
    html = dialog.notices.toHtml()
    assert "https://www.qt.io/licensing/open-source-lgpl-obligations" in html
    assert "https://code.qt.io/" in html
    dialog.close()


def test_quit_closes_and_saves(qtbot: QtBot, main_window: MainWindow, settings: Any) -> None:
    w = main_window
    w.splitter().setSizes([310, 500, 330])
    trigger(w, "file.quit")
    qtbot.waitUntil(lambda: not w.isVisible(), timeout=10_000)
    assert settings.last_widths() == (310, 330)
    assert settings.geometry() is not None


# ---------------------------------------------------------------------------------------------
# welcome page, recent files, crash notice
# ---------------------------------------------------------------------------------------------
def test_recent_files_on_the_welcome_page_and_menu(
    qtbot: QtBot,
    main_window: MainWindow,
    ci_fixture_path: Callable[[str], Path],
    settings: Any,
) -> None:
    w = main_window
    path = str(ci_fixture_path("zoo.h5"))
    zoo = open_file(qtbot, w, path)
    qtbot.waitUntil(
        lambda: [a.data() for a in w.registry.recent_actions()] == [path], timeout=WAIT_MS
    )
    assert settings.recent() == [path]
    w.services.browse.close_file(zoo)
    qtbot.waitUntil(lambda: w.center().page() == "welcome", timeout=WAIT_MS)
    rows = w.welcome().recent_rows()
    assert [r.entry.path for r in rows] == [path]
    qtbot.waitUntil(
        lambda: [r.entry.exists for r in w.welcome().recent_rows()] == [True], timeout=WAIT_MS
    )
    w.welcome().removeRecentRequested.emit(path)
    qtbot.waitUntil(lambda: w.welcome().recent_rows() == [], timeout=WAIT_MS)
    assert w.registry.recent_actions() == []
    assert settings.recent() == []


def test_recent_menu_item_opens_the_file(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    path = str(ci_fixture_path("zoo.h5"))
    zoo = open_file(qtbot, w, path)
    w.services.browse.close_file(zoo)
    qtbot.waitUntil(lambda: w.model().files() == [], timeout=WAIT_MS)
    (action,) = w.registry.recent_actions()
    action.trigger()
    qtbot.waitUntil(lambda: len(w.model().files()) == 1, timeout=WAIT_MS)


def test_drag_highlight(main_window: MainWindow) -> None:
    w = main_window
    w._events.dragActive.emit(True)
    assert w.welcome().drop_target.active()
    w._events.dragActive.emit(False)
    assert not w.welcome().drop_target.active()


def test_last_crash_notice_and_dismiss(
    qtbot: QtBot,
    make_main_window: Callable[..., MainWindow],
    app_paths: Any,
    opened_urls: list[QUrl],
) -> None:
    app_paths.log_dir.mkdir(parents=True, exist_ok=True)
    app_paths.last_crash_log.write_text("Fatal Python error: Segmentation fault\n")
    crash = CrashHandler(app_paths, show_dialogs=False)
    w = make_main_window(crash=crash)
    welcome = w.welcome()
    assert welcome.last_crash() == str(app_paths.last_crash_log)
    assert welcome.crash_banner.isVisible()
    show_log, dismiss = welcome.crash_banner.buttons()
    show_log.click()
    assert [Path(u.toLocalFile()) for u in opened_urls] == [app_paths.log_dir]
    dismiss.click()
    assert not welcome.crash_banner.isVisible()
    assert not app_paths.last_crash_log.exists()
    assert crash.last_crash_log() is None


@pytest.mark.allow_logged_errors  # BrowseService logs the internal error at ERROR (rule 0.11)
def test_internal_errors_reach_the_crash_handler(
    qtbot: QtBot,
    make_main_window: Callable[..., MainWindow],
    app_paths: Any,
    ci_fixture_path: Callable[[str], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Contract 7.5: an internal error is shown in the panel's ErrorState and reported to the
    crash handler's dialog; a file problem is not."""
    from tinyh5.services import io_context

    def broken_job_attrs(*_args: object, **_kwargs: object) -> object:
        raise TypeError("job_attrs is broken (injected)")

    crash = CrashHandler(app_paths, show_dialogs=False)
    w = make_main_window(crash=crash)
    bad = open_file(qtbot, w, ci_fixture_path("bad_not_hdf5.bin"))  # a file problem
    assert w.model().file_kind(bad) == Kind.FILE_ERROR
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    assert crash.reports() == []
    monkeypatch.setattr(io_context, "job_attrs", broken_job_attrs)
    go(qtbot, w, zoo, "/dtypes/int32")
    attributes = w.inspector().attributes_page
    qtbot.waitUntil(lambda: attributes.state() == "error", timeout=WAIT_MS)
    qtbot.waitUntil(lambda: len(crash.reports()) == 1, timeout=WAIT_MS)
    (report,) = crash.reports()
    assert report.key[0] == "TypeError"
    assert "job_attrs is broken" in report.summary
    assert crash.dialog() is None


# ---------------------------------------------------------------------------------------------
# lifetime
# ---------------------------------------------------------------------------------------------
def test_release_returns_the_windows_memory(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes/int32")
    qtbot.waitUntil(lambda: w.inspector().info() is not None, timeout=WAIT_MS)
    budget = w.services.budget
    assert budget.used(DECODED_STRINGS) > 0
    w.services.browse.close_file(zoo)
    w.release()
    w.release()  # idempotent
    qtbot.waitUntil(lambda: budget.used(DECODED_STRINGS) == 0, timeout=WAIT_MS)


def test_release_returns_the_summarys_reservation_too(
    qtbot: QtBot,
    make_main_window: Callable[..., MainWindow],
    settings: Any,
    ci_fixture_path: Callable[[str], Path],
) -> None:
    """The summary reserves its shown NodeInfo in decoded_strings: release() gives it back
    before the services shut down, with the file still open (review mem-6). The I/O thread's
    Slicer keeps the dataset's NodeInfo it shares with the grid charged while the file is open
    (M3 contract 3.6, 4.2.8), so the account is empty once the file is closed too. The dataset
    is shown on its Summary tab, chosen before the window was built (M3 8.2)."""
    settings.set_dataset_tab("summary")
    w = make_main_window()
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes/int32")
    qtbot.waitUntil(lambda: w.summary().info() is not None, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: w.inspector().info() is not None, timeout=WAIT_MS)
    budget = w.services.budget
    w.release()
    assert w.summary().info() is None
    w.services.browse.close_file(zoo)
    qtbot.waitUntil(lambda: budget.used(DECODED_STRINGS) == 0, timeout=WAIT_MS)


def test_memory_gauge_shows_the_budget_in_use(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path]
) -> None:
    """The gauge ends on the budget's real usage, also for changes smaller than the budget's
    1 % listener step (lead fix, wave 3: it read "0 B / 2.0 GB" with 15.8 MB in use)."""
    w = main_window
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes/int32")
    qtbot.waitUntil(lambda: w.inspector().info() is not None, timeout=WAIT_MS)
    budget = w.services.budget
    gauge = w.status().gauge()

    def shows_usage() -> bool:
        snap = gauge.snapshot()
        return snap is not None and snap.used == budget.used() > 0

    qtbot.waitUntil(shows_usage, timeout=WAIT_MS)
    assert not gauge.label_text().startswith("0 B")
    # a reservation that stays inside the current 1 % step: no budget listener hears of it
    step = budget.total // 100
    used = budget.used()
    lease = budget.reserve(DECODED_STRINGS, max(1, (step - 1 - used % step) // 2))
    try:
        assert budget.used() // step == used // step
        qtbot.waitUntil(shows_usage, timeout=WAIT_MS)
    finally:
        lease.release()
    qtbot.waitUntil(shows_usage, timeout=WAIT_MS)


def test_notice_banners_name_files_by_display_name(
    qtbot: QtBot, main_window: MainWindow, ci_fixture_path: Callable[[str], Path], tmp_path: Path
) -> None:
    """Two files named data.h5 in different folders are told apart (4.4)."""
    w = main_window
    source = ci_fixture_path("zoo.h5")
    first = tmp_path / "run1" / "data.h5"
    second = tmp_path / "run2" / "data.h5"
    for target in (first, second):
        target.parent.mkdir()
        target.write_bytes(source.read_bytes())
    a = open_file(qtbot, w, first)
    b = open_file(qtbot, w, second)
    qtbot.waitUntil(lambda: dict(w.model().files()).get(a) == "data.h5 — run1", timeout=WAIT_MS)
    assert dict(w.model().files())[b] == "data.h5 — run2"
    w.services.browse.fileStateChanged.emit(FileStateEvent(a, "changed", None))
    (banner,) = w.banners()
    assert banner.message() == "'data.h5 — run1' changed on disk."
    assert isinstance(banner, Banner)


# ---------------------------------------------------------------------------------------------
# the data grid (M3 contract 4.7, 7 #1, 7 #27, 8.2)
# ---------------------------------------------------------------------------------------------
SUMMARY_VIEW = ("summary", 0)

_READ_SETTINGS_CHILD = """
import json, sys
from pathlib import Path
from tinyh5.services.settings import Settings
s = Settings(Path(sys.argv[1]))
f = s.number_format()
print(json.dumps({"float": f.float_mode, "decimals": f.float_decimals, "int": f.int_mode,
                  "separator": f.separator, "tab": s.dataset_tab(), "pin": s.pin_index()}))
"""


def read_settings_in_subprocess(path: Path) -> dict[str, Any]:
    """What a fresh ``Settings`` on ``path`` reads in another process."""
    done = subprocess.run(
        [sys.executable, "-c", _READ_SETTINGS_CHILD, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return result


def wait_written(qtbot: QtBot, ini: Path, *lines: str) -> None:
    """Wait until Qt has written ``lines`` to the INI file (QSettings syncs on its own)."""
    qtbot.waitUntil(
        lambda: ini.is_file() and all(line in ini.read_text("utf-8") for line in lines),
        timeout=WAIT_MS,
    )


def focus_on(qtbot: QtBot, widget: QWidget) -> None:
    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(widget.hasFocus, timeout=10_000)


def wait_enabled(qtbot: QtBot, w: MainWindow, action_id: str, enabled: bool = True) -> None:
    action = w.registry.action(action_id)
    qtbot.waitUntil(lambda: action.isEnabled() == enabled, timeout=WAIT_MS)


def header_point(grid: Any, visual: int) -> QPoint:
    """A point on the header of the visible column ``visual`` (header coordinates)."""
    c = grid.controller
    rect = grid.cell_rect(c.rows.first_item, visual)
    assert rect is not None, f"column {visual} is not visible"
    viewport = grid.cells.viewport()
    point = grid.header.mapFromGlobal(viewport.mapToGlobal(QPoint(rect.center().x(), 0)))
    return QPoint(point.x(), grid.header.height() // 2)


def test_dataset_rows_have_data_and_summary_tabs(grid_window: GridWindow) -> None:
    """M3 7 #1 [UX1]: the Data | Summary bar sits above the stack in ``centerArea`` and is shown
    for dataset rows only, on the Data tab of a fresh INI; groups, links, named types and files
    keep M2's summary and close the grid (3.9); Go to Target to a dataset shows its data; a
    scalar shows its value card."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    tabs = w.center_tabs()
    area = w.findChild(QWidget, "centerArea")
    assert isinstance(area, QWidget)
    assert tabs.parentWidget() is area
    assert w.center().parentWidget() is area
    assert tabs.isHidden()
    zoo = gw.open("zoo.h5")
    qtbot.waitUntil(lambda: w.summary().current() == (zoo, "/"), timeout=WAIT_MS)
    assert tabs.isHidden()
    assert not w.registry.action("view.center_data").isEnabled()
    panel = gw.show(zoo, "/dtypes/int32")
    assert tabs.isVisible()
    assert tabs.tab() == "data"
    assert [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)] == [
        "Data",
        "Plot",
        "Summary",
    ]
    assert tabs.geometry().bottom() < w.center().geometry().top()
    assert panel.grid.isVisible()
    assert w.inspector().current() == (zoo, "/dtypes/int32")
    wait_enabled(qtbot, w, "view.center_summary")
    for path in ("/dtypes", "/links/soft", "/types/compound_t"):
        gw.go(zoo, path)
        qtbot.waitUntil(lambda p=path: w.summary().current() == (zoo, p), timeout=WAIT_MS)
        assert w.center().page() == "summary"
        assert tabs.isHidden()
        assert panel.current() is None  # the grid closed with the selection
        wait_enabled(qtbot, w, "view.center_data", False)
    gw.go(zoo, "/links/soft")
    trigger(w, "go.target")
    gw.wait_shown(zoo, "/dtypes/int32")
    assert tabs.isVisible()
    card = gw.show(zoo, "/shapes/scalar_f8").card
    assert card.isVisible()
    assert not panel.grid.isVisible()
    assert card.accessibleName() == "Value of scalar_f8"


def test_the_tab_choice_is_persisted_and_the_summary_inspects_only_when_shown(
    grid_window: GridWindow, settings: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[UX2]: the Data tab does not inspect for the summary; the Summary tab inspects when it
    is first shown for the dataset; switching tabs neither re-opens the grid nor re-inspects;
    the last tab chosen (bar, View menu) is what the next dataset opens on, and it is written
    to the INI file (``center/dataset_tab``)."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    browse, grid_service = w.services.browse, w.services.grid
    inspects: list[tuple[int, str]] = []
    opens: list[str] = []
    real_inspect, real_open = browse.inspect, grid_service.open

    def inspect(view: Any, file_id: int, path: str) -> int:
        if view == SUMMARY_VIEW:
            inspects.append((file_id, path))
        return real_inspect(view, file_id, path)

    def open_grid(view: Any, file_id: int, path: str) -> int:
        opens.append(path)
        return real_open(view, file_id, path)

    monkeypatch.setattr(browse, "inspect", inspect)
    monkeypatch.setattr(grid_service, "open", open_grid)
    zoo = gw.open("zoo.h5")
    qtbot.waitUntil(lambda: w.summary().current() == (zoo, "/"), timeout=WAIT_MS)
    inspects.clear()
    panel = gw.show(zoo, "/dtypes/int32")
    assert inspects == []
    assert opens == ["/dtypes/int32"]
    tabs = w.center_tabs()
    tabs.setCurrentIndex(2)  # a click or an arrow key on the bar: tabChosen("summary")
    qtbot.waitUntil(lambda: w.summary().info() is not None, timeout=WAIT_MS)
    assert w.center().page() == "summary"
    assert inspects == [(zoo, "/dtypes/int32")]
    assert settings.dataset_tab() == "summary"
    trigger(w, "view.center_data")
    assert w.center().page() == "data"
    assert tabs.tab() == "data"
    assert panel.current() == (zoo, "/dtypes/int32")
    assert panel.controller.phase == "ready"  # kept while hidden: no new open
    trigger(w, "view.center_summary")
    assert w.center().page() == "summary"
    assert (inspects, opens) == ([(zoo, "/dtypes/int32")], ["/dtypes/int32"])
    gw.go(zoo, "/dtypes/float64")  # the next dataset opens on the tab chosen last
    qtbot.waitUntil(lambda: w.summary().current() == (zoo, "/dtypes/float64"), timeout=WAIT_MS)
    assert w.center().page() == "summary"
    assert tabs.tab() == "summary"
    assert panel.current() is None
    assert opens == ["/dtypes/int32"]
    ini = tmp_path / "settings.ini"
    wait_written(qtbot, ini, "dataset_tab=summary")
    assert read_settings_in_subprocess(ini)["tab"] == "summary"
    trigger(w, "view.center_data")
    gw.wait_shown(zoo, "/dtypes/float64")
    assert opens == ["/dtypes/int32", "/dtypes/float64"]
    wait_written(qtbot, ini, "dataset_tab=data")


def test_copy_routes_by_focus(grid_window: GridWindow) -> None:
    """``edit.copy`` (M3 4.7, 7 #27): the tree focused on a dataset row copies its path, as in
    M2; the grid's cells focused copy the selection's canonical TSV once ``copyFinished``
    arrives; a scalar's value card copies its value at once."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/dtypes/int32")
    focus_on(qtbot, w.tree_view())
    trigger(w, "edit.copy")
    assert clipboard_text() == "/dtypes/int32"
    with allow_direct_reads(), h5py.File(gw.fixture_path("zoo.h5"), "r") as f:
        values = f["/dtypes/int32"][2:5]
    c = panel.controller
    c.goto(GotoTarget(2, None))
    c.selection.shift_click(4, 0)
    focus_on(qtbot, panel.grid.cells)
    with qtbot.waitSignal(c.copyFinished, timeout=WAIT_MS):
        trigger(w, "edit.copy")
    assert clipboard_text() == "\n".join(str(int(v)) for v in values)
    wait_notice(qtbot, w, "Copied 3 × 1 cells.")
    wait_enabled(qtbot, w, "data.copy_headers")
    with qtbot.waitSignal(c.copyFinished, timeout=WAIT_MS):
        trigger(w, "data.copy_headers")
    # a first line of column names, a first column of row numbers (7 #4)
    expected = ["row\tint32", *(f"{r}\t{int(v)}" for r, v in zip(range(2, 5), values, strict=True))]
    assert clipboard_text().split("\n") == expected
    card = gw.show(zoo, "/shapes/scalar_f8").card
    label = card.value_labels()[0]
    focus_on(qtbot, label)
    trigger(w, "edit.copy")  # synchronous: no copyFinished for a scalar
    assert clipboard_text() == card.copy_text()
    assert clipboard_text()


def wait_notice(qtbot: QtBot, w: MainWindow, text: str) -> None:
    qtbot.waitUntil(lambda: w.status().notice_text() == text, timeout=WAIT_MS)


def test_select_all_routes_by_focus(grid_window: GridWindow) -> None:
    """``data.select_all`` (M3 4.7): ⌘A / Ctrl+A in the Inspector's code view selects the
    whole snippet and leaves the grid's selection alone; in the tree it does nothing to the
    grid; in the grid it selects every cell, 10^16 of ``/grid_1e10x1e6``."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    huge = gw.open("huge_sparse.h5")
    panel = gw.show(huge, "/grid_1e10x1e6")
    c = panel.controller
    c.goto(GotoTarget(9_999_999_998, 999_998))
    c.selection.shift_click(9_999_999_999, 999_999)
    before = c.selection.count()
    assert before == 4
    view = w.inspector().code_view
    qtbot.waitUntil(lambda: "9_999_999_998" in view.toPlainText(), timeout=WAIT_MS)
    text = view.toPlainText()
    focus_on(qtbot, view)
    wait_enabled(qtbot, w, "data.select_all")
    QTest.keyClick(view, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert view.textCursor().selectedText().replace(" ", "\n") == text
    assert c.selection.count() == before
    tree = w.tree_view()
    focus_on(qtbot, tree)
    wait_enabled(qtbot, w, "data.select_all", False)
    QTest.keyClick(tree, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert c.selection.count() == before
    ref = tree.current_ref()
    assert ref is not None
    assert ref.path == "/grid_1e10x1e6"
    cells = panel.grid.cells
    focus_on(qtbot, cells)
    wait_enabled(qtbot, w, "data.select_all")
    QTest.keyClick(cells, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert c.selection.count() == 10**16
    qtbot.waitUntil(lambda: w.registry.context().grid_cells == 10**16, timeout=WAIT_MS)


def test_copy_as_code_follows_the_data_tab(
    grid_window: GridWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``edit.copy_code`` on the Data tab: before the grid has opened, M2's notice and nothing
    copied; once open, the snippet that reads the grid's selection, with M2's notice."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    grid_service = w.services.grid
    held: list[str] = []

    def never_opens(view: Any, file_id: int, path: str) -> int:
        held.append(path)
        return grid_service.bump(view)  # a generation, and no open job: "opening" for good

    monkeypatch.setattr(grid_service, "open", never_opens)
    gw.go(zoo, "/layouts/contiguous")
    panel = w.grid_panel()
    qtbot.waitUntil(lambda: held == ["/layouts/contiguous"], timeout=WAIT_MS)
    assert panel.controller.phase == "opening"
    clipboard = QGuiApplication.clipboard()
    assert clipboard is not None
    clipboard.setText("before")
    trigger(w, "edit.copy_code")
    assert w.status().notice_text() == "The code appears once the object's details have loaded."
    assert clipboard_text() == "before"
    monkeypatch.undo()
    gw.go(zoo, "/dtypes")
    panel = gw.show(zoo, "/layouts/contiguous")
    c = panel.controller
    c.goto(GotoTarget(10, 3))
    c.selection.shift_click(19, 7)
    trigger(w, "edit.copy_code")
    assert w.status().notice_text() == "Copied the h5py code."
    code = clipboard_text()
    assert "dset[10:20, 3:8]" in code
    assert code == panel.copy_code()


def test_right_click_on_a_header_then_hide_column_hides_that_column(
    grid_window: GridWindow,
) -> None:
    """Right-click makes the clicked column current (4.4.7, 7 #29), so the context menu's Hide
    Column hides column 5, not the column of the cell that was current (0)."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/images/gray")
    grid, c = panel.grid, panel.controller
    assert c.selection.current == (0, 0)
    point = header_point(grid, 5)
    QTest.mousePress(grid.header, Qt.MouseButton.RightButton, Qt.KeyboardModifier(0), point)
    QTest.mouseRelease(grid.header, Qt.MouseButton.RightButton, Qt.KeyboardModifier(0), point)
    qtbot.waitUntil(lambda: isinstance(QApplication.activePopupWidget(), QMenu), timeout=10_000)
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    assert menu.objectName() == "gridContextMenu"
    entries = {a.objectName(): a for a in menu.actions() if not a.isSeparator()}
    assert set(entries) >= {"data.hide_column", "data.show_columns", "data.fit_column"}
    assert c.selection.current[1] == 5
    hide = entries["data.hide_column"]
    assert hide.isEnabled()
    hide.trigger()
    menu.close()
    qtbot.waitUntil(lambda: not shiboken6.isValid(menu) or not menu.isVisible(), timeout=10_000)
    assert c.layout.visual(5) is None
    assert c.layout.visual(0) == 0
    assert c.layout.hidden_count == 1
    wait_enabled(qtbot, w, "data.show_columns")
    trigger(w, "data.show_columns")
    assert c.layout.hidden_count == 0
    # a cell: it becomes current, and the menu's Copy copies it (the focus stays on the grid
    # while the menu is open)
    rect = grid.cell_rect(3, 2)
    assert rect is not None
    viewport = grid.cells.viewport()
    QTest.mousePress(viewport, Qt.MouseButton.RightButton, Qt.KeyboardModifier(0), rect.center())
    QTest.mouseRelease(viewport, Qt.MouseButton.RightButton, Qt.KeyboardModifier(0), rect.center())
    qtbot.waitUntil(lambda: isinstance(QApplication.activePopupWidget(), QMenu), timeout=10_000)
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    assert c.selection.current == (3, 2)
    entries = {a.objectName(): a for a in menu.actions() if not a.isSeparator()}
    with allow_direct_reads(), h5py.File(gw.fixture_path("zoo.h5"), "r") as f:
        value = int(f["/images/gray"][3, 2])
    with qtbot.waitSignal(c.copyFinished, timeout=WAIT_MS):
        entries["edit.copy"].trigger()
    if shiboken6.isValid(menu):  # it deletes itself once closed
        menu.close()
    assert clipboard_text() == str(value)


def test_ctrl_down_in_the_grid_goes_to_the_last_row_and_the_tree_keeps_go_target(
    grid_window: GridWindow,
) -> None:
    """⌘↓ / Ctrl+Down and ⌘↑ / Ctrl+Up are the grid's first/last-row keys while it has focus
    (the cells accept ShortcutOverride, M3 6.2): neither Go to Target nor Enclosing Group runs;
    from the tree Ctrl+Down still goes to a soft link's target."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/layouts/contiguous")
    c, cells, tree = panel.controller, panel.grid.cells, w.tree_view()
    fired: list[str] = []
    for action_id in ("go.up", "go.target"):
        w.registry.action(action_id).triggered.connect(lambda *_a, i=action_id: fired.append(i))
    focus_on(qtbot, cells)
    assert w.registry.action("go.up").isEnabled()  # bound to Ctrl+Up on macOS: still the grid's
    QTest.keyClick(cells, Qt.Key.Key_Down, Qt.KeyboardModifier.ControlModifier)
    assert c.selection.current[0] == 99
    QTest.keyClick(cells, Qt.Key.Key_Up, Qt.KeyboardModifier.ControlModifier)
    assert c.selection.current[0] == 0
    assert fired == []
    ref = tree.current_ref()
    assert ref is not None
    assert ref.path == "/layouts/contiguous"
    gw.go(zoo, "/links/soft")
    focus_on(qtbot, tree)
    wait_enabled(qtbot, w, "go.target")
    QTest.keyClick(tree, Qt.Key.Key_Down, Qt.KeyboardModifier.ControlModifier)
    gw.wait_shown(zoo, "/dtypes/int32")
    assert fired == ["go.target"]
    # Home and End stay the tree's keys (no plain or navigation key is a menu shortcut, 0.20):
    # the tree moves along the current row, as in M2
    focus_on(qtbot, tree)
    row = tree.currentIndex().row()
    QTest.keyClick(tree, Qt.Key.Key_End)
    assert (tree.currentIndex().row(), tree.currentIndex().column()) == (row, 2)
    QTest.keyClick(tree, Qt.Key.Key_Home)
    assert (tree.currentIndex().row(), tree.currentIndex().column()) == (row, 0)
    assert fired == ["go.target"]


def test_focus_center_focuses_the_grid_cells(grid_window: GridWindow) -> None:
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/layouts/contiguous")
    focus_on(qtbot, w.tree_view())
    trigger(w, "view.focus_center")
    qtbot.waitUntil(panel.grid.cells.hasFocus, timeout=10_000)
    wait_enabled(qtbot, w, "data.copy_headers")  # grid_focus with a selected cell
    trigger(w, "view.focus_tree")
    qtbot.waitUntil(w.tree_view().hasFocus, timeout=10_000)
    wait_enabled(qtbot, w, "data.copy_headers", False)


def test_the_inspector_code_view_follows_the_grid_selection_while_visible(
    grid_window: GridWindow,
) -> None:
    """[UX22]: while the Data tab shows a dataset the Inspector's code view reads its
    selection; a hidden Inspector catches up when it is shown; the Summary tab gives back the
    object's snippet."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/layouts/contiguous")
    c = panel.controller
    view = w.inspector().code_view
    qtbot.waitUntil(lambda: "dset[0:1, 0:1]" in view.toPlainText(), timeout=WAIT_MS)
    c.goto(GotoTarget(2, 3))
    c.selection.shift_click(4, 5)
    qtbot.waitUntil(lambda: "dset[2:5, 3:6]" in view.toPlainText(), timeout=WAIT_MS)
    trigger(w, "view.inspector")
    assert not w.pane_visible("inspector")
    c.goto(GotoTarget(40, 1))
    shown = view.toPlainText()
    passes: list[bool] = []
    QTimer.singleShot(0, lambda: passes.append(True))
    qtbot.waitUntil(lambda: bool(passes), timeout=WAIT_MS)
    assert view.toPlainText() == shown  # not updated while hidden
    trigger(w, "view.inspector")
    qtbot.waitUntil(lambda: "dset[40:41, 1:2]" in view.toPlainText(), timeout=WAIT_MS)
    trigger(w, "view.center_summary")
    qtbot.waitUntil(lambda: "dset[40:41" not in view.toPlainText(), timeout=WAIT_MS)
    assert "h5py.File" in view.toPlainText()
    trigger(w, "view.center_data")
    qtbot.waitUntil(lambda: "dset[40:41, 1:2]" in view.toPlainText(), timeout=WAIT_MS)


def test_a_region_reference_click_selects_its_bounding_box_after_navigation(
    grid_window: GridWindow,
) -> None:
    """A link cell of ``/dtypes/region_refs`` followed with a click: the tree goes to
    ``/layouts/contiguous`` and its grid selects the region's bounding box ``[2:5, 3:4]``
    (7 #17); a later selection of another row drops nothing it should not."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/dtypes/region_refs")
    grid, c = panel.grid, panel.controller
    qtbot.waitUntil(lambda: c.reference(0, 0) is not None, timeout=WAIT_MS)  # located
    target = c.reference(0, 0)
    assert target is not None
    assert target[1:] == ("/layouts/contiguous", ((2, 5), (3, 4)))
    grid.scroll_to_row(0, where="top", select=False)
    rect = grid.cell_rect(0, 0)
    assert rect is not None
    point = QPoint(rect.left() + 3 * grid.metrics.pad_px + 8, rect.center().y())
    QTest.mouseClick(
        grid.cells.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier(0), point
    )
    gw.wait_shown(zoo, "/layouts/contiguous")
    c = w.grid_panel().controller
    qtbot.waitUntil(lambda: c.selection.bounding() == CellRange(2, 5, 3, 4), timeout=WAIT_MS)
    assert c.selection.current == (2, 3)
    assert w.center_tabs().tab() == "data"
    trigger(w, "go.back")
    gw.wait_shown(zoo, "/dtypes/region_refs")
    trigger(w, "go.forward")
    gw.wait_shown(zoo, "/layouts/contiguous")
    assert c.selection.bounding() == CellRange(2, 5, 3, 4)  # restored (GridState), not pending


def test_grid_state_restores_after_back(grid_window: GridWindow) -> None:
    """Back to a dataset restores its view (UX25): offsets, current cell and selection; Go to
    Row and scrolling never add history entries."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/layouts/contiguous")
    c = panel.controller
    nav = w.navigation()
    entries = len(nav.history)
    c.goto(GotoTarget(70, 4))
    c.selection.shift_click(72, 6)
    offset = c.rows.offset
    assert offset > 0
    assert len(nav.history) == entries
    gw.show(zoo, "/dtypes/int32")
    wait_enabled(qtbot, w, "go.back")
    trigger(w, "go.back")
    gw.wait_shown(zoo, "/layouts/contiguous")
    assert c.selection.current == (72, 6)  # Shift extended it: the current cell moved
    assert c.selection.bounding() == CellRange(70, 73, 4, 7)
    assert c.rows.offset == offset


def test_number_formats_and_the_pinned_index_are_persisted(
    grid_window: GridWindow, settings: Any, tmp_path: Path
) -> None:
    """``data.cycle_float`` and ``data.int_grouped`` (a Number Format radio) write the INI keys
    (a fresh ``Settings`` in another process reads them back), re-format the grid from what it
    read and check the radios; Pin Index Column does the same for ``grid/pin_index``."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/dtypes/int64")
    trigger(w, "data.cycle_float")
    trigger(w, "data.int_grouped")
    expected = NumberFormat("fixed", 6, "grouped", ",")
    assert settings.number_format() == expected
    assert panel.controller.number_format == expected
    registry = w.registry
    assert registry.action("data.float_fixed").isChecked()
    assert registry.action("data.int_grouped").isChecked()
    assert not registry.action("data.int_plain").isChecked()
    trigger(w, "data.pin_index")
    assert not registry.action("data.pin_index").isChecked()
    assert not panel.grid.index_pinned
    ini = tmp_path / "settings.ini"
    wait_written(qtbot, ini, "float_format=fixed", "int_format=grouped", "pin_index=false")
    got = read_settings_in_subprocess(ini)
    assert (got["float"], got["decimals"], got["int"], got["separator"]) == (
        "fixed",
        6,
        "grouped",
        ",",
    )
    assert got["pin"] is False
    trigger(w, "data.cycle_int")
    assert settings.number_format().int_mode == "hex"
    assert registry.action("data.int_hex").isChecked()
    trigger(w, "data.pin_index")
    assert panel.grid.index_pinned
    assert settings.pin_index() is True


def test_data_menu_actions_act_on_the_shown_grid(grid_window: GridWindow) -> None:
    """The Data menu (6.1) on ``/netcdf/temperature`` (slider on time, rows lat, columns lon):
    Next/Previous Slice, Swap, Play, Go to Row (⌘G opens the go bar with the focus in its
    field), the column commands; Show Full Value of an enum cell; Show Times as Numbers on a
    time column; the actions are disabled where they cannot act."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    registry = w.registry
    zoo = gw.open("zoo.h5")
    for action_id in ("data.next_slice", "data.goto_row", "data.swap_dims", "data.show_value"):
        assert not registry.action(action_id).isEnabled(), action_id
    panel = gw.show(zoo, "/netcdf/temperature")
    c = panel.controller
    wait_enabled(qtbot, w, "data.next_slice")
    assert c.spec is not None
    assert c.spec.sliders == (0,)
    assert registry.action("data.swap_dims").isEnabled()
    trigger(w, "data.next_slice")
    qtbot.waitUntil(lambda: c.spec.index[0] == 1, timeout=WAIT_MS)
    trigger(w, "data.prev_slice")
    qtbot.waitUntil(lambda: c.spec.index[0] == 0, timeout=WAIT_MS)
    trigger(w, "data.play")
    assert panel.playing
    assert registry.action("data.play").isChecked()
    trigger(w, "data.play")
    assert not panel.playing
    assert not registry.action("data.play").isChecked()
    trigger(w, "data.swap_dims")
    assert (c.spec.row_dim, c.spec.col_dim) == (2, 1)
    gw.settle()
    trigger(w, "data.goto_row")
    gobar = panel.gobar
    qtbot.waitUntil(gobar.field.hasFocus, timeout=10_000)
    QTest.keyClicks(gobar.field, "7")
    QTest.keyClick(gobar.field, Qt.Key.Key_Return)
    qtbot.waitUntil(panel.grid.cells.hasFocus, timeout=10_000)
    assert c.selection.current[0] == 7
    width = c.layout.width(c.layout.logical(c.selection.current[1]))
    trigger(w, "data.widen_column")
    assert c.layout.width(c.layout.logical(c.selection.current[1])) > width
    trigger(w, "data.narrow_column")
    assert c.layout.width(c.layout.logical(c.selection.current[1])) == width
    first = c.layout.logical(0)
    trigger(w, "data.move_column_right")
    assert c.layout.logical(1) == first
    trigger(w, "data.move_column_left")
    assert c.layout.logical(0) == first
    assert not registry.action("data.time_as_number").isEnabled()
    panel = gw.show(zoo, "/netcdf/time")  # a CF time axis ("hours since ...")
    c = panel.controller
    wait_enabled(qtbot, w, "data.time_as_number")
    assert not registry.action("data.swap_dims").isEnabled()
    trigger(w, "data.time_as_number")
    assert c.times_as_numbers == frozenset({0})
    assert registry.action("data.time_as_number").isChecked()
    trigger(w, "data.time_as_number")
    assert c.times_as_numbers == frozenset()
    panel = gw.show(zoo, "/dtypes/enum_i1")
    wait_enabled(qtbot, w, "data.show_value")
    trigger(w, "data.show_value")
    popup = panel.popup
    qtbot.waitUntil(lambda: popup.isVisible() and "RED = 0" in popup.text(), timeout=WAIT_MS)
    popup.close()


def test_release_releases_the_grid_panel(
    grid_window: GridWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``MainWindow.release()`` calls ``GridPanel.release()`` (3.9, 4.7): the stored tiles'
    leases and the grid's reservations are back before the services shut down."""
    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    panel = gw.show(zoo, "/layouts/contiguous")
    budget = w.services.budget
    assert budget.used(READ_SCRATCH) > 0  # the stored tiles' read leases
    calls: list[bool] = []
    real = panel.release

    def release() -> None:
        calls.append(True)
        real()

    monkeypatch.setattr(panel, "release", release)
    w.release()
    assert calls == [True]
    assert panel.current() is None
    assert budget.used(READ_SCRATCH) == 0
    w.services.browse.close_file(zoo)
    qtbot.waitUntil(lambda: budget.used(DECODED_STRINGS) == 0, timeout=WAIT_MS)


def test_a_deleted_window_leaves_no_live_qobject_to_the_cyclic_gc(
    grid_window: GridWindow,
) -> None:
    """Rule [C3]: no QObject may be destroyed on a foreign thread. A window that showed an N-D
    grid (slice bar), a compound, a scalar's value card, a popover and the go bar is released,
    closed and deleted on the UI thread: none of its QObjects may be left alive in cyclic
    garbage, where the next GC pass, on whichever thread allocates (the I/O thread too),
    would destroy it. The grid's accessible table model and the NavigationController were
    parentless with a timer's slot in a reference cycle; one destroyed on the I/O thread
    deadlocked with the UI thread (wave-3b gate)."""
    import gc

    from PySide6.QtCore import QCoreApplication, QEvent, QObject

    gw = grid_window
    w, qtbot = gw.window, gw.qtbot
    zoo = gw.open("zoo.h5")
    for path in ("/netcdf/temperature", "/dtypes/compound_simple", "/shapes/scalar_compound"):
        gw.show(zoo, path)
    panel = gw.show(zoo, "/dtypes/enum_i1")
    panel.open_goto()
    qtbot.waitUntil(panel.gobar.field.hasFocus, timeout=10_000)
    panel.grid.valueRequested.emit((0, 0))
    qtbot.waitUntil(panel.popup.isVisible, timeout=WAIT_MS)
    model = panel.grid.cells.model()
    nav = w.navigation()
    assert model is not None
    assert (model.parent(), nav.parent()) == (panel.grid, w)  # Qt children, not Python-owned
    w.release()
    w.close()
    shiboken6.delete(w)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(model)  # destroyed with the window, on this thread
    assert not shiboken6.isValid(nav)
    # Earlier tests' garbage was collected when this test's I/O thread started
    # (tests/conftest.py): what is found now is this test's.
    gc.set_debug(gc.DEBUG_SAVEALL)
    try:
        gc.collect()
        live = sorted(
            type(o).__qualname__
            for o in gc.garbage
            if isinstance(o, QObject) and shiboken6.isValid(o)
        )
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.collect()
    assert live == []


# ---------------------------------------------------------------------------------------------
# the plot (M4 4.5.5, 8.2 "test_main_window.py")
# ---------------------------------------------------------------------------------------------
VALUE = ColumnRef("/table", ("value",))
IDENT = ColumnRef("/table", ("id",))
KIND = ColumnRef("/table", ("kind",))


def big_table_id(pw: PlotWindow) -> int:
    return pw.open("big_table.h5")


def open_menu(qtbot: QtBot, widget: QWidget, point: QPoint) -> QMenu:
    """Right-click ``widget`` at ``point``: the context menu that opens."""
    QTest.mousePress(widget, Qt.MouseButton.RightButton, Qt.KeyboardModifier(0), point)
    QTest.mouseRelease(widget, Qt.MouseButton.RightButton, Qt.KeyboardModifier(0), point)
    qtbot.waitUntil(lambda: isinstance(QApplication.activePopupWidget(), QMenu), timeout=10_000)
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    return menu


def menu_entries(menu: QMenu) -> dict[str, QAction]:
    return {a.objectName(): a for a in menu.actions() if not a.isSeparator()}


def choose(qtbot: QtBot, menu: QMenu, action_id: str) -> None:
    """Choose ``action_id`` in ``menu`` as a click does: the menu hides, then the action
    triggers."""
    action = menu_entries(menu)[action_id]
    assert action.isEnabled(), action_id
    menu.hide()
    action.trigger()
    if shiboken6.isValid(menu):
        menu.close()


def index_point(grid: Any, row: int) -> QPoint:
    """A point on the row number of ``row`` (index coordinates)."""
    rect = grid.cell_rect(row, grid.controller.selection.current[1])
    assert rect is not None, f"row {row} is not visible"
    viewport = grid.cells.viewport()
    point = grid.index.mapFromGlobal(viewport.mapToGlobal(QPoint(0, rect.center().y())))
    return QPoint(grid.index.width() // 2, point.y())


def test_the_plot_tab_plots_the_dataset_and_keeps_it_across_tabs(
    plot_window: PlotWindow, settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4.5.1, 4.5.5, 7 #1, #3 [UX1]: Data | Plot | Summary; the Plot tab shows the dataset's
    default plot (5.2: the first float field of a compound), is remembered in
    ``center/dataset_tab``, keeps the grid and the plot open while the tabs of one dataset
    switch (no new open or plot), and leaving the dataset closes the plot."""
    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    plots = w.services.plot
    opens: list[Any] = []
    real_open = plots.open

    def record(request: Any) -> None:
        opens.append(request)
        real_open(request)

    monkeypatch.setattr(plots, "open", record)
    bt = big_table_id(pw)
    pw.show(bt, "/table")
    tabs = w.center_tabs()
    assert [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)] == [
        "Data",
        "Plot",
        "Summary",
    ]
    tabs.setCurrentIndex(1)  # a click or an arrow key on the bar: tabChosen("plot")
    panel = pw.wait_plotted(bt, "/table")
    assert w.center().page() == "plot"
    assert settings.dataset_tab() == "plot"
    assert pw.plot.phase == "ready"
    assert pw.plot.spec.ys == (VALUE,)
    assert panel.status_text() == "262,144 rows"
    assert pw.view is not None
    assert pw.view.isVisible()
    assert len(opens) == 1
    grid = w.grid_panel()
    trigger(w, "view.center_data")
    assert w.center().page() == "data"
    assert grid.current() == (bt, "/table")
    assert panel.current() == (bt, "/table")  # kept, hidden (its scans too, 7 #3)
    trigger(w, "view.center_plot")
    assert w.center().page() == "plot"
    assert len(opens) == 1  # no new open
    assert grid.current() == (bt, "/table")  # the grid stays open behind the Plot tab
    zoo = pw.open("zoo.h5")  # selecting another file's row: the plot of /table closes
    qtbot.waitUntil(lambda: panel.current() is None, timeout=WAIT_MS)
    pw.go(zoo, "/dtypes/float64")  # the next dataset opens on the Plot tab
    pw.wait_plotted(zoo, "/dtypes/float64")
    assert tabs.tab() == "plot"
    assert grid.current() is None
    pw.go(zoo, "/dtypes")
    qtbot.waitUntil(lambda: w.center().page() == "summary", timeout=WAIT_MS)
    assert panel.current() is None
    assert tabs.isHidden()


def test_plot_plot_selected_plot_row_and_use_as_x_from_the_grid_menus(
    plot_window: PlotWindow,
) -> None:
    """4.5.4, 4.5.5, 7 #2 [UX5][UX6]: the header menu's Plot plots the clicked column; Plot
    Selected plots the selected plottable columns in file order and says how many text
    columns it left out, or refuses more than 8 with the notice; the index menu's Plot Row
    plots one row of a matrix along its columns; Use Column as X Axis while the Plot tab is
    not shown says so, and the next plot is against that column."""
    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    bt = big_table_id(pw)
    grid = pw.show(bt, "/table").grid
    c = grid.controller
    menu = open_menu(qtbot, grid.header, header_point(grid, 0))
    assert menu.objectName() == "gridContextMenu"
    entries = menu_entries(menu)
    # M5a 6.2: Export Data… follows Plot Selected
    assert list(entries)[:4] == ["plot.plot", "plot.plot_selected", "data.export", "plot.use_as_x"]
    assert c.selection.current[1] == 0
    choose(qtbot, menu, "plot.plot")
    pw.wait_plotted(bt, "/table")
    assert pw.plot.spec.ys == (IDENT,)
    assert pw.plot.spec.x is None
    # Plot Selected of every column: the five plottable fields, two text fields left out
    trigger(w, "view.center_data")
    c.select_all()
    wait_enabled(qtbot, w, "plot.plot_selected")
    trigger(w, "plot.plot_selected")
    pw.wait_plotted(bt, "/table")
    names = [ref.member[0] for ref in pw.plot.spec.ys]
    assert names == ["id", "value", "flag", "kind", "ts"]
    assert w.status().notice_text() == (
        "2 selected columns hold text or other values that cannot be plotted; they were left out."
    )
    # Use Column as X Axis from the header menu, the Plot tab not shown: the notice
    trigger(w, "view.center_data")
    menu = open_menu(qtbot, grid.header, header_point(grid, 3))
    choose(qtbot, menu, "plot.use_as_x")
    wait_notice(qtbot, w, "'kind' is the X axis of this dataset's plots.")
    assert w.center().page() == "data"
    menu = open_menu(qtbot, grid.header, header_point(grid, 1))
    choose(qtbot, menu, "plot.plot")
    pw.wait_plotted(bt, "/table")
    spec = pw.plot.spec
    assert (spec.ys, spec.x) == ((VALUE,), KIND)
    # a matrix: more than 8 columns selected, then Plot Row from the index menu
    zoo = pw.open("zoo.h5")
    pw.go(zoo, "/layouts/contiguous")  # on the Plot tab, chosen last
    trigger(w, "view.center_data")
    matrix = pw.wait_shown(zoo, "/layouts/contiguous")
    matrix.controller.select_all()
    wait_enabled(qtbot, w, "plot.plot_selected")
    trigger(w, "plot.plot_selected")
    wait_notice(qtbot, w, "Plot at most 8 series at once (100 columns are selected).")
    assert w.center().page() == "data"
    matrix.controller.goto(GotoTarget(3, 7))
    menu = open_menu(qtbot, matrix.grid.index, index_point(matrix.grid, 3))
    assert "plot.plot_row" in menu_entries(menu)
    choose(qtbot, menu, "plot.plot_row")
    pw.wait_plotted(zoo, "/layouts/contiguous")
    assert pw.plot.spec.ys == (ColumnRef("/layouts/contiguous", (), 1, (3, 0)),)
    assert pw.plot.opened.n == 100
    # a cell's menu: Plot of that column, along the rows
    trigger(w, "view.center_data")
    rect = matrix.grid.cell_rect(2, 5)
    assert rect is not None
    menu = open_menu(qtbot, matrix.grid.cells.viewport(), rect.center())
    ids = list(menu_entries(menu))
    assert ids[ids.index("data.show_value") + 1 :][:2] == ["plot.plot", "plot.plot_selected"]
    choose(qtbot, menu, "plot.plot")
    pw.wait_plotted(zoo, "/layouts/contiguous")
    assert pw.plot.spec.ys == (ColumnRef("/layouts/contiguous", (), 0, (0, 5)),)


def test_use_as_x_replots_the_shown_plot_and_add_dataset_opens_its_dialog(
    plot_window: PlotWindow,
) -> None:
    """Use Column as X Axis while the Plot tab shows the dataset (the grid below it) re-plots
    at once; Plot > Add Dataset… opens the non-modal dialog of the shown plot (4.6)."""
    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    bt = big_table_id(pw)
    pw.show_plot(bt, "/table")
    trigger(w, "view.data_below")
    grid = w.grid_panel()
    qtbot.waitUntil(lambda: grid.isVisible() and grid.controller.phase == "ready", timeout=WAIT_MS)
    assert pw.plot_panel.grid_host().isAncestorOf(grid)
    grid.controller.goto(GotoTarget(0, 0))
    wait_enabled(qtbot, w, "plot.use_as_x")
    notice = w.status().notice_text()
    trigger(w, "plot.use_as_x")
    qtbot.waitUntil(lambda: pw.plot.spec.x == IDENT, timeout=WAIT_MS)
    assert w.status().notice_text() == notice  # re-plotted: no notice
    pw.wait_plotted(bt, "/table")
    wait_enabled(qtbot, w, "plot.add_dataset")
    trigger(w, "plot.add_dataset")
    dialog = pw.plot_panel.findChild(QWidget, "plotAddDataset")
    assert dialog is not None
    qtbot.waitUntil(dialog.isVisible, timeout=10_000)
    assert dialog.windowTitle() == "Add Dataset"
    assert not dialog.isModal() or dialog.windowModality() != Qt.WindowModality.ApplicationModal
    dialog.close()


COMPOUND = "/dtypes/compound_simple"


def point_pos(pw: PlotWindow, row: int, series: int = 0) -> Any:
    """The viewport position of the drawn point of ``row`` (the plot shows every row)."""
    from tests.ui import plotdriver

    def drawn_exact() -> bool:
        d = pw.plot.drawn(series)
        return d is not None and pw.plot.drawn_exact(series) and bool((d.rows == row).any())

    pw.qtbot.waitUntil(drawn_exact, timeout=WAIT_MS)  # the view at screen resolution
    drawn = pw.plot.drawn(series)
    k = int(np.flatnonzero(drawn.rows == row)[0])
    return plotdriver.viewport_pos(pw.view, float(drawn.x[k]), float(drawn.y[k]))


def double_click_interval(qtbot: QtBot) -> None:
    """Let the double-click interval pass (a negative check: nothing more may arrive)."""
    qtbot.wait(QGuiApplication.styleHints().mouseDoubleClickInterval() + 150)


def test_the_linked_cursor_moves_the_grid_hidden_below_and_after_show_row_in_data(
    plot_window: PlotWindow,
) -> None:
    """4.5.5, 6.3, 7 #23 [UX7][UX8]: a clicked point's row (and its compound field) becomes the
    grid's current cell once the double-click interval passed: at once on the hidden grid of
    the plotted dataset, and on the grid below the plot; a double-click resets the view and
    leaves the grid's row as it was; with the grid closed the point waits, and Show Row in
    Data brings the Data tab at its row. The grid's current row is the plot's row marker."""
    from tests.ui import plotdriver

    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    zoo = pw.open("zoo.h5")
    grid = pw.show(zoo, COMPOUND)  # the grid opens on the Data tab
    gc = grid.controller
    trigger(w, "view.center_plot")
    pw.wait_plotted(zoo, COMPOUND)
    assert pw.plot.spec.ys == (ColumnRef(COMPOUND, ("x",)),)  # 5.2: the first float field
    view = pw.view
    marker = view._row_marker
    with plotdriver.plot_events():
        plotdriver.send_click(view, point_pos(pw, 4))
    selected = pw.plot.selected
    assert isinstance(selected, PlotPoint)
    assert selected.row == 4  # at once: the readout
    assert gc.selection.current == (0, 0)  # the grid waits for the double-click interval
    qtbot.waitUntil(lambda: gc.selection.current == (4, 1), timeout=WAIT_MS)
    assert w.center().page() == "plot"  # the grid moved hidden
    qtbot.waitUntil(lambda: marker.isVisible() and marker.value() == 4.0, timeout=WAIT_MS)
    # a double-click elsewhere resets the view; the grid's row and the selection stay
    pw.plot.zoom(4.0)
    zoomed = pw.plot.ranges[0]
    with plotdriver.plot_events():
        plotdriver.send_double_click(view, point_pos(pw, 2))
    double_click_interval(qtbot)
    assert gc.selection.current == (4, 1)
    assert pw.plot.selected is not None
    assert pw.plot.selected.row == 4
    assert pw.plot.ranges[0] != zoomed
    # the grid below the plot: the click moves the visible grid
    trigger(w, "view.data_below")
    qtbot.waitUntil(lambda: grid.isVisible() and pw.plot_panel.data_below_shown(), timeout=WAIT_MS)
    with plotdriver.plot_events():
        plotdriver.send_click(view, point_pos(pw, 2))
    qtbot.waitUntil(lambda: gc.selection.current == (2, 1), timeout=WAIT_MS)
    qtbot.waitUntil(lambda: marker.value() == 2.0, timeout=WAIT_MS)
    gc.goto(GotoTarget(5, None))  # the grid's current row is the plot's row marker
    qtbot.waitUntil(lambda: marker.value() == 5.0, timeout=WAIT_MS)
    trigger(w, "view.data_below")
    qtbot.waitUntil(lambda: not grid.isVisible(), timeout=WAIT_MS)
    # another dataset on the Plot tab: its grid is closed; the point waits for the Data tab
    pw.go(zoo, "/dtypes/uint8")
    pw.wait_plotted(zoo, "/dtypes/uint8")
    assert grid.current() is None
    assert not marker.isVisible()
    with plotdriver.plot_events():
        plotdriver.send_click(pw.view, point_pos(pw, 3))
    double_click_interval(qtbot)
    assert grid.current() is None
    wait_enabled(qtbot, w, "plot.show_in_data")
    trigger(w, "plot.show_in_data")
    assert w.center().page() == "data"
    assert w.center_tabs().tab() == "data"
    qtbot.waitUntil(
        lambda: grid.current() == (zoo, "/dtypes/uint8") and gc.phase == "ready",
        timeout=WAIT_MS,
    )
    qtbot.waitUntil(lambda: gc.selection.current[0] == 3, timeout=WAIT_MS)


def test_the_grid_below_the_plot_answers_copy_go_to_row_and_plot_selected(
    plot_window: PlotWindow, settings: Any
) -> None:
    """4.5.5, 7 #4 [UX8]: Show Data Below Plot moves the live grid under the plot without a
    reopen and is persisted; there Copy, Go to Row and Plot Selected act on it as on the Data
    tab; turning it off moves the grid back."""
    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    bt = big_table_id(pw)
    pw.show(bt, "/table")
    grid = w.grid_panel()
    gc = grid.controller
    opened = gc.opened_payload
    pw.go(bt, "/table")
    trigger(w, "view.center_plot")
    pw.wait_plotted(bt, "/table")
    assert not grid.isVisible()
    trigger(w, "view.data_below")
    assert w.registry.action("view.data_below").isChecked()
    assert settings.data_below() is True
    qtbot.waitUntil(lambda: grid.isVisible() and pw.plot_panel.data_below_shown(), timeout=WAIT_MS)
    assert gc.opened_payload is opened  # moved, not reopened
    assert w.center().page() == "plot"
    gc.goto(GotoTarget(2, 0))
    cells = grid.grid.cells
    focus_on(qtbot, cells)
    with allow_direct_reads(), h5py.File(gw_fixture(pw, "big_table.h5"), "r") as f:
        ident = int(f["/table"]["id"][2])
    with qtbot.waitSignal(gc.copyFinished, timeout=WAIT_MS):
        trigger(w, "edit.copy")
    assert clipboard_text() == str(ident)
    wait_enabled(qtbot, w, "data.goto_row")
    trigger(w, "data.goto_row")
    qtbot.waitUntil(grid.gobar.field.hasFocus, timeout=10_000)
    qtbot.keyClick(grid.gobar.field, Qt.Key.Key_Escape)
    gc.selection.click(0, 0)
    gc.selection.shift_click(9, 1)
    wait_enabled(qtbot, w, "plot.plot_selected")
    trigger(w, "plot.plot_selected")
    qtbot.waitUntil(lambda: pw.plot.spec.ys == (IDENT, VALUE), timeout=WAIT_MS)
    assert pw.plot.spec.rows == (0, 10)  # some rows selected: the plot zooms X to them
    trigger(w, "view.data_below")
    qtbot.waitUntil(lambda: not grid.isVisible(), timeout=WAIT_MS)
    assert settings.data_below() is False
    assert w.center().data_page.isAncestorOf(grid)
    trigger(w, "view.center_data")
    assert grid.isVisible()
    assert gc.opened_payload is opened


def gw_fixture(pw: PlotWindow, name: str) -> Path:
    return pw.fixture_path(name)


def test_copy_focus_context_menu_and_the_panels_buttons_on_the_plot_tab(
    plot_window: PlotWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4.5.5, 7 #20: Focus Center focuses the plot; Copy with the plot focused copies the
    selected point's stored values ``row\\tx\\ty``, from the tree the path (M2); the plot's
    context menu holds registry actions only and acts on the plot; the panel's Restart
    Background Worker and Show Data reach the window."""
    from tests.ui import plotdriver

    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    zoo = pw.open("zoo.h5")
    pw.show_plot(zoo, "/dtypes/uint8")
    view = pw.view
    focus_on(qtbot, w.tree_view())
    trigger(w, "view.focus_center")
    qtbot.waitUntil(view.hasFocus, timeout=10_000)
    with plotdriver.plot_events():
        plotdriver.send_click(view, point_pos(pw, 3))
    qtbot.waitUntil(
        lambda: (point := pw.plot.selected) is not None and point.yv is not None,
        timeout=WAIT_MS,
    )  # the stored values of the row arrived
    focus_on(qtbot, view)
    wait_enabled(qtbot, w, "edit.copy")
    trigger(w, "edit.copy")
    assert clipboard_text() == pw.plot.copy_text()
    assert clipboard_text().split("\t") == ["3", "3", "254"]
    focus_on(qtbot, w.tree_view())
    trigger(w, "edit.copy")
    assert clipboard_text() == "/dtypes/uint8"
    # the context menu (right-click, Menu, Shift+F10 on the plot)
    focus_on(qtbot, view)
    x_range = pw.plot.ranges[0]
    pw.plot_panel.contextMenuRequested.emit(view.mapToGlobal(QPoint(40, 40)))
    qtbot.waitUntil(lambda: isinstance(QApplication.activePopupWidget(), QMenu), timeout=10_000)
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    assert menu.objectName() == "plotContextMenu"
    entries = menu_entries(menu)
    assert list(entries) == [
        "plot.reset_zoom",
        "plot.zoom_in",
        "plot.zoom_out",
        "plot.show_in_data",
        "edit.copy",
        "plot.log_x",
        "plot.log_y",
        "plot.grid_lines",
        "plot.legend",
        "plot.add_dataset",
        "plot.export_png",
        "plot.export_svg",
        "plot.export_csv",
    ]
    assert all(entries[i] is w.registry.action(i) for i in entries)
    choose(qtbot, menu, "plot.zoom_in")
    assert pw.plot.ranges[0] != x_range
    # the panel's buttons
    restarts: list[bool] = []
    monkeypatch.setattr(w.services.browse, "restart_worker", lambda: restarts.append(True))
    pw.plot_panel.restartWorkerRequested.emit()
    assert restarts == [True]
    pw.plot_panel.showDataRequested.emit()
    assert w.center().page() == "data"
    assert w.center_tabs().tab() == "data"


def test_clear_plot_cache_asks_first_with_a_non_modal_box(
    plot_window: PlotWindow, app_paths: Any
) -> None:
    """4.6, 7 #17: Plot > Clear Plot Cache… asks the cache's size off the UI thread, then
    shows the question with ``open()``; Cancel keeps the files, Clear Cache deletes them and
    says how much was freed; the action is disabled until a scan writes a file again."""
    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    root = app_paths.cache_dir / "pyramids"
    root.mkdir(parents=True, exist_ok=True)
    entry = root / f"{'0' * 16}-{'0' * 24}.pyr"
    entry.write_bytes(b"\0" * (3 * 1024 * 1024))

    def ask() -> QMessageBox:
        trigger(w, "plot.clear_cache")
        qtbot.waitUntil(
            lambda: (
                (b := w.findChild(QMessageBox, "clearPlotCacheDialog")) is not None
                and b.isVisible()
            ),
            timeout=WAIT_MS,
        )
        box = w.findChild(QMessageBox, "clearPlotCacheDialog")
        assert isinstance(box, QMessageBox)
        return box

    box = ask()
    assert box.text() == "Clear the plot cache?"
    if sys.platform != "darwin":  # a macOS message box has no title (Qt ignores it there)
        assert box.windowTitle() == "Clear the plot cache?"
    assert box.informativeText() == (
        "The cache holds 3.0 MB of plot overviews. Plots of large datasets are built again when "
        "shown."
    )
    assert box.windowModality() != Qt.WindowModality.ApplicationModal
    texts = [b.text().replace("&", "") for b in box.buttons()]
    assert "Clear Cache" in texts
    box.button(QMessageBox.StandardButton.Cancel).click()
    qtbot.waitUntil(
        lambda: w.findChild(QMessageBox, "clearPlotCacheDialog") is None, timeout=10_000
    )
    assert entry.exists()
    box = ask()
    clear = next(b for b in box.buttons() if b.text().replace("&", "") == "Clear Cache")
    clear.click()
    wait_notice(qtbot, w, "Plot cache cleared (3.0 MB freed).")
    assert not entry.exists()
    wait_enabled(qtbot, w, "plot.clear_cache", False)


def test_release_releases_the_plot_panel(
    plot_window: PlotWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3.11, 4.5.5: ``MainWindow.release()`` calls ``PlotPanel.release()`` before the services
    shut down: the plot's ``plot_buffers`` leases are back and its saved states dropped; the
    plot's paint trace leaves the watchdog and the overlay."""
    from tinyh5.core.budget import PLOT_BUFFERS

    pw = plot_window
    w = pw.window
    bt = big_table_id(pw)
    pw.show_plot(bt, "/table")
    trigger(w, "view.data_below")
    budget = w.services.budget
    assert budget.used(PLOT_BUFFERS) > 0
    panel = pw.plot_panel
    calls: list[bool] = []
    real = panel.release

    def release() -> None:
        calls.append(True)
        real()

    monkeypatch.setattr(panel, "release", release)
    sources = list(w.watchdog()._ui_traces)
    assert len(sources) == 3  # the grid's, the plot's and the image's paint traces (M5a)
    w.release()
    assert calls == [True]
    assert panel.current() is None
    assert budget.used(PLOT_BUFFERS) == 0
    assert w.watchdog()._ui_traces == []
    assert w.center().data_page.isAncestorOf(w.grid_panel())  # the grid went home first
    w.release()  # idempotent
    assert calls == [True]


def test_the_plot_runtime_starts_after_the_first_show(
    qtbot: QtBot, make_main_window: Callable[..., MainWindow], ci_fixture_path: Any
) -> None:
    """4.4.1, 7 #18: pyqtgraph is imported on ``tinyh5-pgimport`` after the window's first show
    (not at construction); the Plot tab shows its loading state until the runtime is ready,
    then the plot."""
    w = make_main_window(plot_ready=False, show=False)
    runtime = w.plot_runtime()
    assert not runtime.is_ready
    assert runtime.parent() is w
    w.show()
    qtbot.waitExposed(w)
    qtbot.waitUntil(lambda: runtime.is_ready, timeout=WAIT_MS)
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes/uint8")
    trigger(w, "view.center_plot")
    panel = w.plot_panel()
    qtbot.waitUntil(
        lambda: panel.controller.phase == "ready" and panel.view is not None, timeout=WAIT_MS
    )
    assert panel.state.state() == "content"
    view = panel.view
    assert view is not None
    assert view.accessibleName() == "Plot of uint8"


def test_the_tab_order_and_the_menu_follow_the_view_built_after_the_show(
    qtbot: QtBot,
    make_main_window: Callable[..., MainWindow],
    ci_fixture_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Choosing the Plot tab does not build the plot's view (CI runs 30 and 42: one 160-180 ms
    freeze on macOS). Built last, after the plot's data came, it still gets its place right after
    the tab bar and turns the Plot menu on."""
    monkeypatch.setattr(PlotRuntime, "start", lambda _self: None)  # pyqtgraph is late
    w = make_main_window(plot_ready=False)
    zoo = open_file(qtbot, w, ci_fixture_path("zoo.h5"))
    go(qtbot, w, zoo, "/dtypes/uint8")
    trigger(w, "view.center_plot")
    panel = w.plot_panel()
    export = w.registry.action("plot.export_png")
    assert w.center().page() == "plot"
    qtbot.waitUntil(
        lambda: panel.controller.phase == "ready" and not panel.sync_pending(), timeout=WAIT_MS
    )
    qtbot.wait(50)  # what the phase changes started has run
    assert panel.view is None
    assert not export.isEnabled()

    def after_the_tab_bar() -> QWidget | None:
        widget = w._center_tabs.nextInFocusChain()
        while widget is not None and not (
            widget.focusPolicy() & Qt.FocusPolicy.TabFocus
            and widget.focusProxy() is None
            and widget.isVisible()
        ):
            widget = widget.nextInFocusChain()
        return widget

    # both updates are already due: they run before the build, and only the build's own signal
    # brings them back
    w._sync_tab_order_soon()
    w._update_actions_soon()
    w.plot_runtime().ensure_ready()
    assert panel.view is None  # one pass later
    qtbot.waitUntil(lambda: panel.view is not None, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: after_the_tab_bar() is panel.view, timeout=WAIT_MS)
    qtbot.waitUntil(export.isEnabled, timeout=WAIT_MS)


def test_plot_from_the_keyboard_alone(plot_window: PlotWindow) -> None:
    """PROMPT 4.5 / WCAG 2.1.1 (6.1, 6.2): plot a column with the Plot shortcut from the
    grid's cells, reach the plot with Focus Center, zoom with its key, select a point with
    ⌘/Ctrl+Right, Show Row in Data with Return (the grid's row follows), back to the plot and
    open the PNG export dialog with its shortcut; no mouse."""
    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    zoo = pw.open("zoo.h5")
    grid = pw.show(zoo, COMPOUND)
    gc = grid.controller
    cells = grid.grid.cells
    focus_on(qtbot, cells)
    registry = w.registry

    def press(target: QWidget, action_id: str) -> None:
        action = registry.action(action_id)
        qtbot.waitUntil(action.isEnabled, timeout=WAIT_MS)
        sequence = action.shortcut()
        assert not sequence.isEmpty(), action_id
        QTest.keySequence(target, sequence)

    qtbot.keyClick(cells, Qt.Key.Key_Right)
    qtbot.keyClick(cells, Qt.Key.Key_Right)
    assert gc.selection.current == (0, 2)  # the field "y"
    press(cells, "plot.plot")
    pw.wait_plotted(zoo, COMPOUND)
    assert pw.plot.spec.ys == (ColumnRef(COMPOUND, ("y",)),)
    view = pw.view
    press(w.tree_view(), "view.focus_center")
    qtbot.waitUntil(view.hasFocus, timeout=10_000)
    x_range = pw.plot.ranges[0]
    qtbot.keyClick(view, Qt.Key.Key_Plus)
    qtbot.waitUntil(lambda: pw.plot.ranges[0] != x_range, timeout=WAIT_MS)
    qtbot.keyClick(view, Qt.Key.Key_R)  # reset
    point_pos(pw, 0)  # the exact view is drawn
    qtbot.keyClick(view, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
    qtbot.keyClick(view, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
    selected = pw.plot.selected
    assert isinstance(selected, PlotPoint)
    row = selected.row
    qtbot.keyClick(view, Qt.Key.Key_Return)
    assert w.center().page() == "data"
    qtbot.waitUntil(lambda: gc.selection.current == (row, 2), timeout=WAIT_MS)
    qtbot.waitUntil(cells.hasFocus, timeout=10_000)  # the keyboard user lands on the grid
    press(cells, "view.center_plot")
    assert w.center().page() == "plot"
    press(w.tree_view(), "view.focus_center")
    qtbot.waitUntil(view.hasFocus, timeout=10_000)
    press(view, "plot.export_png")
    qtbot.waitUntil(
        lambda: isinstance(QApplication.activeModalWidget(), QFileDialog), timeout=WAIT_MS
    )
    dialog = QApplication.activeModalWidget()
    assert isinstance(dialog, QFileDialog)
    assert dialog.windowTitle() == "Export Plot as PNG"
    dialog.reject()


def test_leaving_a_plotted_dataset_and_closing_while_its_overview_scans(
    plot_window: PlotWindow,
) -> None:
    """7 #3, 3.11: leaving a dataset while its overview is built in the worker closes its plot
    (requests and scans cancelled, leases released); coming back plots it again; releasing the
    window while a scan runs leaves nothing held (the ``services`` fixture checks the clean
    shutdown and that every ``plot_buffers`` lease is back)."""
    from tinyh5.core.budget import PLOT_BUFFERS

    pw = plot_window
    w, qtbot = pw.window, pw.qtbot
    budget = w.services.budget
    sparse = pw.open("huge_sparse.h5")
    busy = ("coarse", "scanning", "ready")
    pw.show_plot(sparse, "/series_1e9", phases=busy)
    assert pw.plot.opened.n == 10**9
    assert pw.plot.opened.flow in ("worker_scan", "cached")
    pw.go(sparse, "/")
    qtbot.waitUntil(lambda: w.center().page() == "summary", timeout=WAIT_MS)
    assert pw.plot_panel.current() is None
    assert pw.plot.phase == "idle"
    assert budget.used(PLOT_BUFFERS) == 0
    pw.go(sparse, "/series_1e9")  # the Plot tab, chosen last
    pw.wait_plotted(sparse, "/series_1e9", phases=busy)
    assert budget.used(PLOT_BUFFERS) > 0
    w.release()
    assert budget.used(PLOT_BUFFERS) == 0


# ---------------------------------------------------------------------------------------------
# Milestone 5a: the image, the statistics pane and the export (contract 4.5 #6, 5.3, 6.3, 8.2)
# ---------------------------------------------------------------------------------------------
#: zoo datasets: each with whether it has an Image tab (``image_shape(info) is not None``).
IMAGE_WALK: tuple[tuple[str, bool], ...] = (
    ("/images/gray", True),
    ("/dtypes/enum_i1", False),
    ("/images/rgb", True),
    ("/netcdf/temperature", False),
    ("/images/stack", True),
    ("/shapes/five_d", False),
    ("/images/large", True),
    ("/vds/good", False),
    ("/layouts/contiguous", True),
)


def wait_tabs(qtbot: QtBot, w: MainWindow, *, image: bool) -> None:
    """Wait until the selection's NodeInfo decided the Image tab: offered or not."""
    tabs = w.center_tabs()
    expected = ("data", "plot", "summary", "image") if image else ("data", "plot", "summary")
    qtbot.waitUntil(lambda: w.inspector().info() is not None, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: tabs.tabs() == expected, timeout=WAIT_MS)
    wait_enabled(qtbot, w, "view.center_image", image)


def test_the_image_tab_is_offered_only_for_images(image_window: Any, tmp_path: Path) -> None:
    """4.5 #6, 7 #1: walking zoo datasets, the fourth tab, Image, is shown exactly for the
    datasets ``image_shape`` gives a tab (images, a stack, a 2-D matrix of 64 or more a side)
    and hidden for the others; View > Show Image is enabled with it. A ``CLASS="IMAGE"``
    dataset that cannot be shown gets the tab with its designed empty state (5.1)."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    zoo = iw.open("zoo.h5")
    tabs = w.center_tabs()
    for path, image in IMAGE_WALK:
        iw.go(zoo, path)
        wait_tabs(qtbot, w, image=image)
        assert w.center().page() == "data", path  # a fresh INI: datasets open on Data
        assert tabs.tab() == "data"
    marked = tmp_path / "marked.h5"
    with h5py.File(marked, "w") as f:
        ds = f.create_dataset("four", data=np.zeros((2, 3, 64, 64), "u1"))
        ds.attrs["CLASS"] = np.bytes_(b"IMAGE")
    other = iw.open(str(marked))
    iw.go(other, "/four")
    wait_tabs(qtbot, w, image=True)
    panel = iw.show_image(other, "/four")
    assert iw.image.phase == "empty"
    assert panel.state.state() == "empty"
    assert panel.empty_state.message() == (
        "This dataset is marked as an image (CLASS=IMAGE) but has 4 dimensions; images need 2 or 3."
    )
    iw.go(zoo, "/dtypes/enum_i1")  # not an image: back on Data, the Image tab hidden
    wait_tabs(qtbot, w, image=False)
    assert w.center().page() == "data"


def test_a_remembered_image_tab_falls_back_to_data_and_returns(image_window: Any) -> None:
    """4.5 #6: the Image tab chosen for one image is remembered (``center/dataset_tab``); a
    dataset without one shows Data and keeps the setting; the next image shows its Image tab
    again (once its NodeInfo is known when it was not cached); a tab chosen while the info is
    on its way wins."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    settings = w._settings
    zoo = iw.open("zoo.h5")
    iw.show_image(zoo, "/images/gray")
    assert settings.dataset_tab() == "image"
    assert w.center_tabs().tab() == "image"
    iw.go(zoo, "/dtypes/enum_i1")
    qtbot.waitUntil(lambda: w.center().page() == "data", timeout=WAIT_MS)
    wait_tabs(qtbot, w, image=False)
    assert settings.dataset_tab() == "image"  # kept
    assert w.center_tabs().tab() == "data"
    assert iw.image_panel.current() is None  # the image of another dataset was closed
    iw.go(zoo, "/images/large")  # not inspected before: Data until its NodeInfo arrives
    iw.wait_image(zoo, "/images/large")
    assert w.center_tabs().tab() == "image"
    assert settings.dataset_tab() == "image"
    iw.go(zoo, "/images/gray")  # inspected before (the Inspector's cache): Image at once
    qtbot.waitUntil(lambda: w.center().page() == "image", timeout=WAIT_MS)
    iw.wait_image(zoo, "/images/gray")
    iw.go(zoo, "/images/rgb")
    w.registry.action("view.center_summary").trigger()  # chosen before the info decides
    qtbot.waitUntil(lambda: w.inspector().info() is not None, timeout=WAIT_MS)
    wait_tabs(qtbot, w, image=True)
    assert w.center().page() == "summary"
    assert settings.dataset_tab() == "summary"


def stored_value(path: Path, dataset: str, index: tuple[int, ...]) -> Any:
    with allow_direct_reads(), h5py.File(path, "r") as f:
        return f[dataset][index]


def test_zoom_slice_and_copy_route_by_tab_and_focus(
    image_window: Any, ci_fixture_path: Callable[[str], Path]
) -> None:
    """6.3, 4.5 #6: on the Image tab Zoom In / Zoom Out / Reset Zoom act on the image,
    Previous / Next Slice and Play Slices on its stack (not the grid's slider), and Copy with
    the canvas focused copies the selected pixel's ``row\\tcolumn\\tvalue``; with the tree
    focused Copy copies the dataset's path; on the Data tab the slice actions move the grid's
    slider again."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    zoo = iw.open("zoo.h5")
    iw.show_image(zoo, "/images/stack")
    c, canvas = iw.image, iw.canvas
    assert c.shape.kind == "stack"
    assert c.index[0] == 0
    fit = canvas.view_rect()
    for action_id in ("plot.zoom_in", "plot.zoom_out", "plot.reset_zoom", "data.next_slice"):
        wait_enabled(qtbot, w, action_id)
    trigger(w, "plot.zoom_in")
    zoomed = canvas.view_rect()
    assert zoomed.height < fit.height
    trigger(w, "plot.zoom_out")
    trigger(w, "plot.zoom_out")
    trigger(w, "plot.reset_zoom")
    qtbot.waitUntil(lambda: canvas.view_rect() == fit, timeout=WAIT_MS)
    trigger(w, "data.next_slice")
    trigger(w, "data.next_slice")
    qtbot.waitUntil(lambda: c.index[0] == 2, timeout=WAIT_MS)
    iw.wait_image(zoo, "/images/stack")
    trigger(w, "data.prev_slice")
    qtbot.waitUntil(lambda: c.index[0] == 1, timeout=WAIT_MS)
    iw.wait_image(zoo, "/images/stack")
    canvas.pixelClicked.emit((3, 4))
    qtbot.waitUntil(lambda: c.selected == (3, 4), timeout=WAIT_MS)
    want = stored_value(ci_fixture_path("zoo.h5"), "/images/stack", (1, 3, 4))
    focus_on(qtbot, canvas)
    wait_enabled(qtbot, w, "edit.copy")
    wait_enabled(qtbot, w, "image.show_in_data")
    QGuiApplication.clipboard().setText("")
    qtbot.waitUntil(lambda: (c.copy_text() or "").endswith(f"\t{int(want)}"), timeout=WAIT_MS)
    trigger(w, "edit.copy")
    assert clipboard_text() == f"3\t4\t{int(want)}"
    focus_on(qtbot, w.tree_view())
    trigger(w, "edit.copy")
    assert clipboard_text() == "/images/stack"
    # Play Slices plays the image's stack; its check follows
    focus_on(qtbot, canvas)
    play = w.registry.action("data.play")
    play.trigger()
    qtbot.waitUntil(lambda: c.index[0] >= 3, timeout=WAIT_MS)
    assert play.isChecked()
    play.trigger()
    qtbot.waitUntil(lambda: not iw.image_panel.controls.slice_bar.playing, timeout=WAIT_MS)
    # the Data tab: the slice actions move the grid's slider (M3), not the image's
    plane = c.index[0]
    trigger(w, "view.center_data")
    grid = iw.wait_shown(zoo, "/images/stack")
    gc = grid.controller
    first = gc.spec.index
    wait_enabled(qtbot, w, "data.next_slice")
    trigger(w, "data.next_slice")
    qtbot.waitUntil(lambda: gc.spec.index != first, timeout=WAIT_MS)
    assert c.index[0] == plane  # the image (hidden, kept) did not move


def test_show_pixel_in_data_on_a_stack_moves_the_sliders(
    image_window: Any, ci_fixture_path: Callable[[str], Path]
) -> None:
    """4.5 #6 (the linked pixel): Show Pixel in Data on the plane 5 of ``/images/stack`` shows
    the Data tab with the grid's slider on plane 5 and the pixel's cell current, whether the
    grid opens for it or already holds the dataset (hidden behind the Image tab); Return on the
    canvas does the same and the keyboard user lands on the grid."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    zoo = iw.open("zoo.h5")
    iw.show_image(zoo, "/images/stack")
    iw.go(zoo, "/images/gray")  # the remembered Image tab (Data first: not inspected yet)
    iw.wait_image(zoo, "/images/gray")
    iw.go(zoo, "/images/stack")  # inspected before: the Image tab at once, no grid opens
    iw.wait_image(zoo, "/images/stack")
    assert iw.panel.current() is None  # the grid of /images/gray closed; none of this one
    c, canvas = iw.image, iw.canvas
    iw.image_panel.controls.slice_bar.step(5)
    qtbot.waitUntil(lambda: c.index[0] == 5, timeout=WAIT_MS)
    iw.wait_image(zoo, "/images/stack")
    canvas.pixelClicked.emit((17, 42))
    qtbot.waitUntil(lambda: c.selected == (17, 42), timeout=WAIT_MS)
    wait_enabled(qtbot, w, "image.show_in_data")
    trigger(w, "image.show_in_data")
    grid = iw.wait_shown(zoo, "/images/stack")
    gc = grid.controller
    spec = gc.spec
    assert (spec.row_dim, spec.col_dim) == (1, 2)
    qtbot.waitUntil(lambda: gc.spec.index[0] == 5, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: gc.selection.current == (17, 42), timeout=WAIT_MS)
    assert grid.slicebar is not None
    # the grid holds the dataset now: from the Image tab with another plane and pixel
    trigger(w, "view.center_image")
    iw.wait_image(zoo, "/images/stack")
    iw.image_panel.controls.slice_bar.step(-3)
    qtbot.waitUntil(lambda: c.index[0] == 2, timeout=WAIT_MS)
    iw.wait_image(zoo, "/images/stack")
    canvas.pixelClicked.emit((100, 7))
    qtbot.waitUntil(lambda: c.selected == (100, 7), timeout=WAIT_MS)
    focus_on(qtbot, canvas)
    qtbot.keyClick(canvas, Qt.Key.Key_Return)  # Show Pixel in Data on the canvas (6.4)
    qtbot.waitUntil(lambda: w.center().page() == "data", timeout=WAIT_MS)
    qtbot.waitUntil(lambda: gc.spec.index[0] == 2, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: gc.selection.current == (100, 7), timeout=WAIT_MS)
    qtbot.waitUntil(grid.grid.cells.hasFocus, timeout=WAIT_MS)
    assert stored_value(ci_fixture_path("zoo.h5"), "/images/stack", (2, 100, 7)) is not None


def wait_stats_exact(qtbot: QtBot, w: MainWindow, labels: list[str]) -> None:
    ctl = w.stats_controller()
    qtbot.waitUntil(
        lambda: (
            [row.label for row in ctl.rows] == labels
            and all(row.phase == "exact" for row in ctl.rows)
        ),
        timeout=WAIT_MS,
    )


def test_the_stats_pane_in_the_window(image_window: Any, settings: Any) -> None:
    """4.5 #6, 7 #9, #17: View > Show Column Statistics shows the pane below the grid
    (persisted); it computes the current column, then the selected columns; it runs only while
    shown (the Summary or Image tab makes it inactive), also below the plot; Copy with the pane
    focused copies its table as TSV; the number format reaches it; hiding it again is
    persisted."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    pane, ctl = w.stats_pane(), w.stats_controller()
    bt = iw.open("big_table.h5")
    grid = iw.show(bt, "/table")
    gc = grid.controller
    assert not pane.isVisible()
    assert not ctl.active
    assert grid.stats_host().indexOf(pane) == 1
    action = w.registry.action("view.column_stats")
    assert action.isEnabled()
    assert not action.isChecked()
    action.trigger()
    assert settings.stats_pane()
    qtbot.waitUntil(pane.isVisible, timeout=WAIT_MS)
    qtbot.waitUntil(lambda: ctl.active, timeout=WAIT_MS)
    wait_stats_exact(qtbot, w, ["id"])
    assert ctl.rows[0].stats is not None
    assert ctl.rows[0].stats.n_finite == 262_144
    gc.selection.click(0, 1)
    gc.selection.shift_click(5, 3)
    wait_stats_exact(qtbot, w, ["value", "flag", "kind"])
    focus_on(qtbot, pane.table)
    wait_enabled(qtbot, w, "edit.copy")
    trigger(w, "edit.copy")
    lines = clipboard_text().split("\n")
    assert lines[0] == "Column\tValues\tNaN\tMin\tMax\tMean\tStd\tStatus"
    assert [line.split("\t")[0] for line in lines[1:]] == ["value", "flag", "kind"]
    assert all(line.endswith("\tExact") for line in lines[1:])
    # the number format reaches the pane's texts
    fmt = NumberFormat("scientific", 3, "plain", ",")
    w._apply_number_format(fmt)
    assert ctl.number_format == fmt
    # hidden behind another tab: nothing runs
    trigger(w, "view.center_summary")
    qtbot.waitUntil(lambda: not ctl.active, timeout=WAIT_MS)
    trigger(w, "view.center_data")
    qtbot.waitUntil(lambda: ctl.active, timeout=WAIT_MS)
    # below the plot: the pane travels with the grid and stays active
    trigger(w, "view.center_plot")
    iw.wait_plotted(bt, "/table")
    qtbot.waitUntil(lambda: not ctl.active, timeout=WAIT_MS)
    trigger(w, "view.data_below")
    qtbot.waitUntil(lambda: grid.isVisible() and pane.isVisible(), timeout=WAIT_MS)
    qtbot.waitUntil(lambda: ctl.active, timeout=WAIT_MS)
    assert iw.plot_panel.grid_host().isAncestorOf(pane)
    gc.selection.click(0, 0)
    wait_stats_exact(qtbot, w, ["id"])
    trigger(w, "view.data_below")
    trigger(w, "view.center_data")
    action.trigger()
    assert not settings.stats_pane()
    qtbot.waitUntil(lambda: not pane.isVisible() and not ctl.active, timeout=WAIT_MS)


def cell_point(grid: Any, row: int, visual: int) -> QPoint:
    rect = grid.cell_rect(row, visual)
    assert rect is not None, f"cell ({row}, {visual}) is not visible"
    return rect.center()


def wait_dialog(qtbot: QtBot, w: MainWindow) -> Any:
    qtbot.waitUntil(lambda: (d := w.export_dialog()) is not None and d.isVisible(), timeout=WAIT_MS)
    dialog = w.export_dialog()
    assert dialog is not None
    return dialog


def test_export_from_the_menu_the_copy_banner_and_the_context_menu(
    image_window: Any, tmp_path: Path, opened_urls: list[QUrl]
) -> None:
    """5.3, 6.2: Data > Export Data… opens the dialog on the grid's context (the selection by
    default); its export runs in the worker and ends with the done notice and its Show in
    Finder button; the copy banner's Export Selection… and the cell menu's Export Data… open it
    too; Export Data… is disabled without an open grid."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    bt = iw.open("big_table.h5")
    iw.go(bt, "/")
    wait_enabled(qtbot, w, "data.export", False)
    grid = iw.show(bt, "/table")
    gc = grid.controller
    gc.selection.click(10, 0)
    gc.selection.shift_click(19, 2)
    wait_enabled(qtbot, w, "data.export")
    trigger(w, "data.export")
    dialog = wait_dialog(qtbot, w)
    assert dialog.windowTitle() == "Export Data"
    assert dialog.scope() == "selection"
    ctx = dialog.context
    assert (ctx.kind, ctx.ncols, ctx.hidden, ctx.row_label) == ("record", 7, 0, "row")
    assert ctx.selection is not None
    assert ctx.selection.cells == 30
    assert ctx.open_paths == (os.path.abspath(iw.fixture_path("big_table.h5")),)
    dialog.format_buttons["csv"].click()
    dialog.row_numbers_box.setChecked(True)
    dialog.column_names_box.setChecked(True)
    out = tmp_path / "sel.csv"
    assert dialog.export_to(str(out))
    qtbot.waitUntil(
        lambda: (w.status().notice_text() or "").startswith("Exported "), timeout=WAIT_MS
    )
    size = out.stat().st_size
    from tinyh5.core.util import fmt_bytes

    assert w.status().notice_text() == f"Exported 10 rows to 'sel.csv' ({fmt_bytes(size)})."
    button = w.status().notice_button()
    assert button is not None
    expected = {"darwin": "Show in Finder", "win32": "Show in Explorer"}
    assert button.text() == expected.get(sys.platform, "Show in File Manager")
    button.click()
    assert opened_urls[-1] == QUrl.fromLocalFile(str(tmp_path))
    lines = out.read_text("utf-8").splitlines()
    assert lines[0] == "row,id,value,flag"
    assert len(lines) == 11
    assert not list(tmp_path.glob("*.tinyh5-part"))
    qtbot.waitUntil(lambda: w.export_dialog() is None, timeout=WAIT_MS)
    activate(qtbot, w)  # the window-modal dialog closed: the window is active again
    # the copy banner's Export Selection… (more than 100,000 cells)
    gc.select_all()
    focus_on(qtbot, grid.grid.cells)
    trigger(w, "edit.copy")
    qtbot.waitUntil(lambda: grid.late_banner("copy") is not None, timeout=WAIT_MS)
    banner = grid.late_banner("copy")
    export_button = [b for b in banner.buttons() if b.text() == "Export Selection…"]
    assert len(export_button) == 1
    export_button[0].click()
    dialog = wait_dialog(qtbot, w)
    assert dialog.scope() == "selection"
    assert dialog.context.selection is not None
    assert dialog.context.selection.cells == 262_144 * 7
    dialog.close()
    qtbot.waitUntil(lambda: w.export_dialog() is None, timeout=WAIT_MS)
    activate(qtbot, w)
    # the cell menu's Export Data… (the clicked cell becomes current)
    gc.selection.click(0, 0)
    menu = open_menu(qtbot, grid.grid.cells.viewport(), cell_point(grid.grid, 2, 1))
    choose(qtbot, menu, "data.export")
    dialog = wait_dialog(qtbot, w)
    assert dialog.scopes() == ("rows", "dataset")  # one cell selected: no Selection scope
    assert dialog.scope() == "dataset"
    dialog.close()


def test_export_notices_cancel_and_the_failure_box(
    image_window: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5.3: a finished export with missing VDS sources appends its sentence; a cancelled one
    says so; a ``DataExportDone`` that wins a cancel race is the done notice; a failure opens
    the non-modal warning box ("Could not export '{file}'", the presented message, hint and
    details, [Copy] [Close]) and a budget refusal adds the raise button, which starts the same
    export again with that allowance."""
    from tinyh5.core.errors import BudgetExceededError
    from tinyh5.core.util import MiB
    from tinyh5.services.errorinfo import error_info, plain_error
    from tinyh5.services.export_types import DataExportDone, DataExportFailed
    from tinyh5.ui.errors import budget_raise

    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    export = w.services.export
    started: list[tuple[int, Any, str]] = []

    def fake_start(file_id: int, spec: Any, *, label: str) -> int:
        started.append((file_id, spec, label))
        return int(spec.export_id)

    monkeypatch.setattr(export, "start", fake_start)
    bt = iw.open("big_table.h5")
    iw.show(bt, "/table")
    trigger(w, "data.export")
    dialog = wait_dialog(qtbot, w)
    dialog.set_scope("dataset")
    out = tmp_path / "whole.csv"
    assert dialog.export_to(str(out))
    ((file_id, spec, label),) = started
    assert file_id == bt
    assert label == "Exporting 'table' to CSV"
    assert spec.out_path == str(out)
    assert spec.row_spans == ((0, 262_144),)
    assert spec.part_path == f"{out}.{os.getpid()}-{spec.export_id}.tinyh5-part"
    # done, with the missing-sources sentence
    missing = "VDS sources missing: their values are fill values."
    done = DataExportDone(spec.export_id, str(out), 262_144, 2 * 1024 * 1024, 12.0, (missing,))
    export.finished.emit(done)
    wait_notice(
        qtbot,
        w,
        "Exported 262,144 rows to 'whole.csv' (2.0 MB). Some source files were missing; their "
        "values were exported as fill values.",
    )
    # cancelled (the final reply was Cancelled)
    cancelled = plain_error("Cancelled", "Cancelled")
    export.failed.emit(DataExportFailed(spec.export_id, str(out), cancelled, True))
    wait_notice(qtbot, w, "Export of 'whole.csv' cancelled.")
    # a failure: the warning box shown with open(), Copy copies the presented text
    disk = plain_error(
        "TinyH5Error",
        "The export needs about 2.0 GB and the disk has 900 MB free.",
        hint="Choose another folder or export fewer rows.",
    )
    export.failed.emit(DataExportFailed(spec.export_id, str(out), disk, False))
    qtbot.waitUntil(lambda: len(w.export_boxes()) == 1, timeout=WAIT_MS)
    box = w.export_boxes()[0]
    qtbot.waitUntil(box.isVisible, timeout=WAIT_MS)
    assert box.objectName() == "exportFailedBox"
    assert box.icon() == QMessageBox.Icon.Warning
    if sys.platform != "darwin":  # a macOS message box has no title (Qt ignores it there)
        assert box.windowTitle() == "Could not export 'whole.csv'"
    assert box.text() == "The export needs about 2.0 GB and the disk has 900 MB free."
    assert box.informativeText() == "Choose another folder or export fewer rows."
    assert box.windowModality() != Qt.WindowModality.ApplicationModal
    texts = [b.text().replace("&", "") for b in box.buttons()]
    assert "Copy" in texts
    assert not any("raise" in t for t in texts)
    copy = next(b for b in box.buttons() if b.text().replace("&", "") == "Copy")
    QGuiApplication.clipboard().setText("")
    copy.click()
    qtbot.waitUntil(lambda: w.export_boxes() == [], timeout=WAIT_MS)
    assert clipboard_text().startswith("The export needs about 2.0 GB")
    # a budget refusal of an export this window started: the raise starts it again
    trigger(w, "data.export")
    dialog = wait_dialog(qtbot, w)
    dialog.set_scope("dataset")
    out2 = tmp_path / "again.csv"
    assert dialog.export_to(str(out2))
    first = started[-1][1]
    exc = BudgetExceededError(110 * MiB, 40 * MiB, account=READ_SCRATCH)
    exc.required_raise = 70 * MiB
    refusal = error_info(exc)
    assert budget_raise(refusal) == 70 * MiB
    export.failed.emit(DataExportFailed(first.export_id, str(out2), refusal, False))
    qtbot.waitUntil(lambda: len(w.export_boxes()) == 1, timeout=WAIT_MS)
    box = w.export_boxes()[0]
    raise_button = next(b for b in box.buttons() if "raise" in b.text())
    assert raise_button.text() == "Export with a temporary 70.0 MB raise"
    raise_button.click()
    qtbot.waitUntil(lambda: len(started) == 3, timeout=WAIT_MS)
    file_id, again, label = started[-1]
    assert (file_id, label) == (bt, "Exporting 'table' to CSV")
    assert again.allow_temporary_budget == 70 * MiB
    assert again.export_id != first.export_id
    assert again.part_path == f"{out2}.{os.getpid()}-{again.export_id}.tinyh5-part"
    assert (again.out_path, again.row_spans, again.columns) == (
        first.out_path,
        first.row_spans,
        first.columns,
    )


def test_export_data_on_a_million_column_grid_under_the_5_ms_watchdog(
    image_window: Any, record_property: Callable[[str, object], None]
) -> None:
    """8.2 (review M7): Data > Export Data… on ``/grid_1e10x1e6``'s grid with every cell
    selected and its columns moved and hidden builds the context and the dialog in O(runs):
    under the 5 ms watchdog no gap over 50 ms; the context holds column runs, never one entry
    per column."""
    from tinyh5.ui.watchdog import TEST_INTERVAL_MS, EventLoopWatchdog

    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    huge = iw.open("huge_sparse.h5")
    grid = iw.show(huge, "/grid_1e10x1e6")
    gc = grid.controller
    gc.goto(GotoTarget(0, 500_000))
    grid.grid.hide_current_column()
    gc.goto(GotoTarget(0, 10))
    grid.grid.move_current_column(1)
    gc.select_all()
    wait_enabled(qtbot, w, "data.export")
    dog = EventLoopWatchdog(TEST_INTERVAL_MS, stall_ms=50.0, io=w.services.io)
    dog.add_ui_trace(gc.paint_trace.entries)
    dog.start()
    try:
        qtbot.waitUntil(lambda: dog.report().ticks >= 40, timeout=WAIT_MS)
        t0 = time.perf_counter()
        trigger(w, "data.export")
        opened_ms = (time.perf_counter() - t0) * 1e3
        dialog = wait_dialog(qtbot, w)
        qtbot.waitUntil(lambda: dog.report().ticks >= 240, timeout=WAIT_MS)
    finally:
        dog.stop()
    report = dog.report()
    ctx = dialog.context
    record_property(
        "export_dialog_1e6",
        {
            "opened_ms": round(opened_ms, 2),
            "max_gap_ms": round(report.max_gap_ms, 2),
            "p99_corrected_ms": round(report.p99_corrected_ms, 2),
            "ticks": report.ticks,
            "runs": len(ctx.col_runs),
        },
    )
    assert (ctx.kind, ctx.ncols, ctx.hidden) == ("matrix", 999_999, 1)
    assert len(ctx.col_runs) <= 5
    assert len(ctx.columns) == 1
    assert ctx.header_texts == ()
    assert ctx.selection is not None
    assert ctx.selection.cells == 10**10 * 999_999
    assert len(ctx.selection.col_runs) <= 5
    assert dialog.scope() == "selection"
    assert report.max_gap_ms <= 50.0, report
    dialog.close()


def test_the_image_menu_follows_a_canvas_built_after_the_image_was_ready(
    qtbot: QtBot,
    make_main_window: Callable[..., MainWindow],
    ci_fixture_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Image menu needs the image's canvas, which the panel builds on ``PlotRuntime.ready``:
    an image ready before pyqtgraph was kept the menu disabled until something else refreshed
    it (a screenshot run whose pyqtgraph import came 600 ms late waited 60 s for Viridis)."""
    from tests.ui.conftest import ImageWindow
    from tinyh5.ui.plot.runtime import PlotRuntime

    monkeypatch.setattr(PlotRuntime, "start", lambda _self: None)  # pyqtgraph later, by hand
    w = make_main_window(plot_ready=False)
    runtime = w.plot_runtime()
    iw = ImageWindow(qtbot, w, ci_fixture_path)
    zoo = iw.open("zoo.h5")
    iw.go(zoo, "/images/large")
    iw.wait_image_offered()
    trigger(w, "view.center_image")
    c = iw.image
    qtbot.waitUntil(lambda: c.phase == "ready", timeout=WAIT_MS)
    # The worker's start refreshes every action: let it pass first, or it would hide the bug.
    qtbot.waitUntil(w.services.browse.worker_available, timeout=WAIT_MS)
    assert not runtime.is_ready
    before = iw.canvas  # a local: mypy would keep ``iw.canvas`` narrowed past ensure_ready()
    assert before is None
    magma = w.registry.action("image.cmap_magma")
    qtbot.wait(50)  # the actions' coalesced update has run
    assert not magma.isEnabled()
    runtime.ensure_ready()
    assert iw.canvas is not None
    qtbot.waitUntil(magma.isEnabled, timeout=WAIT_MS)


def test_the_image_menu_acts_on_the_shown_image_and_follows_it(
    image_window: Any, tmp_path: Path
) -> None:
    """6.1-6.3: the Image menu's radios, Cycle Colormap / Contrast, Fit Contrast to Visible
    Area, Show Color Bar, Square Pixels, Actual Pixels and Cycle Complex Part act on the shown
    image, and their checks follow it (another image restores its own); the image's context
    menu holds registry actions only; RGB disables the colour actions."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    a = w.registry.action
    zoo = iw.open("zoo.h5")
    iw.show_image(zoo, "/images/large")
    c = iw.image
    assert c.colormap == "gray"  # CLASS="IMAGE" and uint8: Gray (7 #4)
    qtbot.waitUntil(lambda: a("image.cmap_gray").isChecked(), timeout=WAIT_MS)
    for action_id in ("image.cmap_magma", "image.cycle_colormap", "image.contrast_minmax"):
        wait_enabled(qtbot, w, action_id)
    trigger(w, "image.cmap_magma")
    assert c.colormap == "magma"
    trigger(w, "image.cycle_colormap")
    assert c.colormap == "gray"
    assert a("image.cmap_gray").isChecked()
    trigger(w, "image.contrast_minmax")
    assert c.contrast == "minmax"
    trigger(w, "image.cycle_contrast")
    assert c.contrast == "visible"
    assert a("image.contrast_visible").isChecked()
    trigger(w, "image.auto_contrast_visible")
    assert c.contrast == "visible"
    assert c.square
    assert a("image.square_pixels").isChecked()
    a("image.square_pixels").trigger()
    assert not c.square
    assert not iw.canvas.square
    a("image.colorbar").trigger()
    assert not c.colorbar
    a("image.colorbar").trigger()
    assert c.colorbar
    wait_enabled(qtbot, w, "image.actual_pixels")
    fit = iw.canvas.view_rect()
    trigger(w, "image.actual_pixels")
    assert iw.canvas.view_rect() != fit
    assert not a("image.cycle_complex").isEnabled()
    # the canvas' context menu: the registry's image menu
    iw.canvas.contextMenuRequested.emit(iw.canvas.mapToGlobal(QPoint(20, 20)))
    qtbot.waitUntil(lambda: isinstance(QApplication.activePopupWidget(), QMenu), timeout=WAIT_MS)
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu)
    assert menu.objectName() == "imageContextMenu"
    entries = menu_entries(menu)
    assert set(entries) <= set(w.registry.all()) | {""}
    assert "image.export_png" in entries
    choose(qtbot, menu, "plot.reset_zoom")
    qtbot.waitUntil(lambda: iw.canvas.view_rect() == fit or not iw.image.square, timeout=WAIT_MS)
    # another image restores its own checks; RGB disables the colour actions
    iw.go(zoo, "/images/rgb")
    iw.wait_image(zoo, "/images/rgb")
    assert iw.image.rgb
    wait_enabled(qtbot, w, "image.cmap_magma", False)
    wait_enabled(qtbot, w, "image.export_png")
    assert a("image.square_pixels").isChecked()  # this image's default
    iw.go(zoo, "/images/large")  # its session state: Visible Area, stretched
    iw.wait_image(zoo, "/images/large")
    qtbot.waitUntil(lambda: a("image.contrast_visible").isChecked(), timeout=WAIT_MS)
    assert not a("image.square_pixels").isChecked()
    # a complex image: Cycle Complex Part
    path = tmp_path / "complex.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("z", data=(np.arange(128 * 128).reshape(128, 128) * (1 + 2j)).astype("c8"))
    other = iw.open(str(path))
    iw.show_image(other, "/z")
    wait_enabled(qtbot, w, "image.cycle_complex")
    part = iw.image.part
    trigger(w, "image.cycle_complex")
    qtbot.waitUntil(lambda: iw.image.part != part, timeout=WAIT_MS)


def test_release_releases_the_image_panel_and_the_stats_pane(
    image_window: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3.9, 4.5 #6: ``MainWindow.release()`` calls ``ImagePanel.release()`` and
    ``StatsController.release()`` before the services shut down: the image's ``plot_buffers``
    leases are back, the statistics request cancelled, the image's paint trace leaves the
    watchdog and the overlay, an open export dialog closes."""
    from tinyh5.core.budget import PLOT_BUFFERS

    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    budget = w.services.budget
    zoo = iw.open("zoo.h5")
    bt = iw.open("big_table.h5")
    iw.show(bt, "/table")
    w.registry.action("view.column_stats").trigger()
    qtbot.waitUntil(lambda: w.stats_controller().active, timeout=WAIT_MS)
    iw.show_image(zoo, "/images/large")
    assert budget.used(PLOT_BUFFERS) > 0
    entries = iw.image_panel.paint_trace.entries
    assert entries in w.watchdog()._ui_traces
    assert w.overlay()._image_trace == entries
    calls: list[str] = []
    for name, obj in (("image", iw.image_panel), ("stats", w.stats_controller())):
        real = obj.release

        def release(_real: Any = real, _name: str = name) -> None:
            calls.append(_name)
            _real()

        monkeypatch.setattr(obj, "release", release)
    iw.go(zoo, "/images/gray")
    qtbot.waitUntil(lambda: w.center().page() in ("data", "image"), timeout=WAIT_MS)
    w.release()
    assert sorted(calls) == ["image", "stats"]
    assert iw.image_panel.current() is None
    assert budget.used(PLOT_BUFFERS) == 0
    assert w.watchdog()._ui_traces == []
    assert w.overlay()._image_trace is None


#: (dataset, the dialog's whole-dataset text, its scopes, rows written) of the window's context
#: (the same texts as the dialog's own context tests, 5.3).
EXPORT_KINDS: tuple[tuple[str, str, tuple[str, ...], int], ...] = (
    ("/dtypes/float64", "Whole dataset (10 values)", ("rows", "dataset"), 10),
    ("/dtypes/compound_simple", "Whole dataset (6 rows × 5 columns)", ("rows", "dataset"), 6),
    ("/shapes/five_d", "Whole slice (6 rows × 7 columns)", ("rows", "dataset"), 6),
    ("/netcdf/temperature", "Whole slice (10 rows × 20 columns)", ("rows", "dataset"), 10),
    ("/shapes/compound_2d", "Whole slice (1,000 rows × 3 columns)", ("rows", "dataset"), 1000),
    ("/shapes/scalar_f8", "The value", ("dataset",), 1),
    ("/shapes/scalar_compound", "The value", ("dataset",), 1),
    ("/shapes/null_f4", "Whole dataset (0 values)", ("dataset",), 0),
    ("/shapes/zero_1d", "Whole dataset (0 values)", ("dataset",), 0),
    ("/shapes/zero_cols", "Whole dataset (5 rows × 0 columns)", ("rows", "dataset"), 5),
)


def test_the_export_context_of_every_kind_of_grid(image_window: Any, tmp_path: Path) -> None:
    """4.4.4, 5.3: the window's ``ExportContext`` of a vector, a compound, N-D slices (the row
    scale's name as the row label), a 2-D compound, scalars, a null dataspace and zero-size
    datasets gives the dialog's texts and scopes, and each whole export runs in the worker to
    its done notice, the file in place and no part file left."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    zoo = iw.open("zoo.h5")
    for n, (dataset, whole, scopes, rows) in enumerate(EXPORT_KINDS):
        iw.show(zoo, dataset)
        activate(qtbot, w)
        wait_enabled(qtbot, w, "data.export")
        trigger(w, "data.export")
        dialog = wait_dialog(qtbot, w)
        ctx = dialog.context
        assert dialog.scope_buttons["dataset"].text() == whole, dataset
        assert dialog.scopes() == scopes, dataset
        if dataset == "/netcdf/temperature":
            assert ctx.row_label == "lat"  # the row dimension's scale (Copy with Headers)
        dialog.set_scope("dataset")
        dialog.format_buttons["csv"].click()
        out = tmp_path / f"{n}.csv"
        assert dialog.export_to(str(out)), (dataset, dialog.problem(), dialog.refusal_text())
        qtbot.waitUntil(
            lambda o=out.name: (
                (w.status().notice_text() or "").startswith("Exported ")
                and f"'{o}'" in (w.status().notice_text() or "")
            ),
            timeout=WAIT_MS,
        )
        assert w.status().notice_text().startswith(f"Exported {rows:,} rows to '{out.name}'")
        assert out.is_file()
        qtbot.waitUntil(lambda: w.export_dialog() is None, timeout=WAIT_MS)
    assert not list(tmp_path.glob("*.tinyh5-part"))


def test_the_export_dialog_follows_the_worker_and_its_file(
    image_window: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5.3, 4.5 #6: the open dialog's worker-down note and Export… follow the worker's state;
    refreshing or closing its file closes it (the window keeps no reference)."""
    from tinyh5.ui.export.dialog import WORKER_DOWN_TEXT

    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    export = w.services.export
    zoo = iw.open("zoo.h5")
    iw.show(zoo, "/dtypes/float64")
    trigger(w, "data.export")
    dialog = wait_dialog(qtbot, w)
    assert dialog.problem() is None
    monkeypatch.setattr(export, "worker_available", lambda: False)
    w._on_worker_state("unavailable")
    assert dialog.problem() == WORKER_DOWN_TEXT
    assert not dialog.export_button.isEnabled()
    monkeypatch.setattr(export, "worker_available", lambda: True)
    w._on_worker_state("ready")
    assert dialog.problem() is None
    assert dialog.export_button.isEnabled()
    w.services.browse.refresh_file(zoo)
    qtbot.waitUntil(lambda: w.export_dialog() is None, timeout=WAIT_MS)
    assert not shiboken6.isValid(dialog) or not dialog.isVisible()
    activate(qtbot, w)
    iw.show(zoo, "/dtypes/float64")
    trigger(w, "data.export")
    dialog = wait_dialog(qtbot, w)
    w.services.browse.close_file(zoo)
    qtbot.waitUntil(lambda: w.export_dialog() is None, timeout=WAIT_MS)
    assert w._export_dialog is None


def test_the_image_controls_and_stats_pane_sizes_are_saved_with_the_layout(
    image_window: Any, settings: Any
) -> None:
    """4.6 (W1-D's note for W4-A): ``image/controls_width`` / ``image/controls_collapsed`` and
    ``grid/stats_sizes`` are written with the window's layout (``save_layout``, on close)."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    zoo = iw.open("zoo.h5")
    iw.show_image(zoo, "/images/gray")
    side = iw.image_panel.side_splitter
    qtbot.waitUntil(lambda: side.isVisible() and sum(side.sizes()) > 400, timeout=WAIT_MS)
    total = sum(side.sizes())
    side.setSizes([total - 300, 300])
    qtbot.waitUntil(lambda: side.sizes()[1] == 300, timeout=WAIT_MS)
    w.save_layout()
    assert settings.image_controls() == (300, False)
    side.setSizes([total, 0])
    qtbot.waitUntil(lambda: side.sizes()[1] == 0, timeout=WAIT_MS)
    w.save_layout()
    assert settings.image_controls() == (300, True)
    trigger(w, "view.center_data")
    grid = iw.wait_shown(zoo, "/images/gray")
    w.registry.action("view.column_stats").trigger()
    host = grid.stats_host()
    qtbot.waitUntil(lambda: w.stats_pane().isVisible(), timeout=WAIT_MS)
    height = sum(host.sizes())
    host.setSizes([height - 150, 150])
    qtbot.waitUntil(lambda: host.sizes()[1] == 150, timeout=WAIT_MS)
    w.save_layout()
    assert settings.stats_sizes() == (height - 150, 150)
    assert settings.stats_pane()


def test_a_followed_reference_into_an_image_stays_on_data(image_window: Any) -> None:
    """4.5 #6 with M3 4.7: a region reference followed while the Image tab is remembered shows
    its target's data with the region selected (the setting becomes Data, as for any followed
    reference), and the target's NodeInfo arriving later does not move it to the Image tab."""
    iw = image_window
    w, qtbot = iw.window, iw.qtbot
    zoo = iw.open("zoo.h5")
    iw.show_image(zoo, "/images/gray")
    assert w._settings.dataset_tab() == "image"
    w.grid_panel().referenceActivated.emit((zoo, "/images/large", ((10, 12), (20, 23))))
    grid = iw.wait_shown(zoo, "/images/large")
    gc = grid.controller
    qtbot.waitUntil(lambda: gc.selection.current == (10, 20), timeout=WAIT_MS)
    wait_tabs(qtbot, w, image=True)  # the info arrived: Image offered, Data kept
    assert w.center().page() == "data"
    assert w.center_tabs().tab() == "data"
    assert w._settings.dataset_tab() == "data"


# ---------------------------------------------------------------------------------------------
# Milestone 5b (8.2 "additions to test_main_window.py", W3-A)
# ---------------------------------------------------------------------------------------------
FIXED = "/fixed"
BLOCKS = "/variants/blocks_table"


def nul_strings(value: object, where: str = "", depth: int = 0) -> list[str]:
    """Every string (or bytes) holding a NUL inside ``value`` (dataclass fields, tuples, lists,
    dicts and partials walked; arrays skipped), with where it was found."""
    import dataclasses as dc
    import functools as ft

    if depth > 12:
        return []
    if isinstance(value, str):
        return [f"{where}={value!r}"] if "\x00" in value else []
    if isinstance(value, bytes):
        return [f"{where}={value!r}"] if b"\x00" in value else []
    if isinstance(value, np.ndarray):
        return []
    found: list[str] = []
    if isinstance(value, ft.partial):
        found += nul_strings(value.args, f"{where}.args", depth + 1)
        found += nul_strings(value.keywords, f"{where}.keywords", depth + 1)
    elif dc.is_dataclass(value) and not isinstance(value, type):
        for f in dc.fields(value):
            found += nul_strings(getattr(value, f.name, None), f"{where}.{f.name}", depth + 1)
    elif isinstance(value, dict):
        for k, v in value.items():
            found += nul_strings(k, f"{where}[key]", depth + 1)
            found += nul_strings(v, f"{where}[{k!r}]", depth + 1)
    elif isinstance(value, tuple | list | frozenset | set):
        for i, v in enumerate(value):
            found += nul_strings(v, f"{where}[{i}]", depth + 1)
    return found


def logical_of(controller: Any, name: str) -> int:
    """The logical column of the grid column named ``name``."""
    names = [spec.name for spec in controller.columns]
    assert name in names, names
    return names.index(name)


def current_column(qtbot: QtBot, grid: Any, logical: int) -> None:
    """Make ``logical`` the current column of row 0 and focus the cells (Plot acts on it)."""
    c = grid.controller
    c.goto(GotoTarget(0, logical))
    qtbot.waitUntil(lambda: c.selection.current == (0, logical), timeout=WAIT_MS)
    focus_on(qtbot, grid.grid.cells)


def test_a_pandas_key_opens_on_its_table_and_its_raw_children_stay(
    search_window: Any, settings: Any
) -> None:
    """4.5 #6, rule 66, 7 #12: a group whose inspected NodeInfo carries ``table_kind`` shows its
    table on the table target (Data | Plot | Summary, no Image; a remembered Image tab reads as
    Data and stays remembered); the tree, the breadcrumb, the window title and the history keep
    the group's path; its raw children stay in the tree and show their own datasets; a group
    that is not a pandas key keeps its summary; Back returns to the table."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    fid = sw.open("pandas_store.h5")
    settings.set_dataset_tab("image")
    panel = sw.table(fid, FIXED)
    target = table_target(FIXED)
    assert panel.current() == (fid, target)
    assert w.table_shown() == (fid, FIXED)
    # the Inspector's Table row counts rows and columns from the grid's open (5.4; gate 3)
    counted = "pandas DataFrame (fixed format) · 10,000 rows × 6 columns"
    qtbot.waitUntil(lambda: w.inspector().overview.value_text("Table") == counted, timeout=WAIT_MS)
    tabs = w.center_tabs()
    assert tabs.isVisible()
    assert tabs.tabs() == ("data", "plot", "summary")
    assert tabs.tab() == "data"
    assert settings.dataset_tab() == "image"  # kept for the next image
    ref = w.tree_view().current_ref()
    assert ref is not None
    assert (ref.kind, ref.path) == (Kind.GROUP, FIXED)
    assert w.breadcrumb().location() == (fid, FIXED)
    location = w.navigation().location()
    assert location is not None
    assert location.path == FIXED
    assert "\x00" not in w.windowTitle()
    assert not w.registry.action("view.center_image").isEnabled()
    assert w.registry.action("view.center_plot").isEnabled()
    # the table's Summary tab, then Data again (the choice is remembered)
    trigger(w, "view.center_summary")
    qtbot.waitUntil(lambda: w.center().page() == "summary", timeout=WAIT_MS)
    assert settings.dataset_tab() == "summary"
    trigger(w, "view.center_data")
    sw.wait_shown(fid, target)
    # a raw child of the key: its own dataset, as before (rule 66)
    sw.show(fid, f"{FIXED}/axis0")
    assert w.table_shown() is None
    assert w.grid_panel().current() == (fid, f"{FIXED}/axis0")
    # a group that is not a pandas key keeps its summary
    sw.go(fid, "/variants")
    qtbot.waitUntil(lambda: w.center().page() == "summary", timeout=WAIT_MS)
    qtbot.waitUntil(lambda: w.inspector().info() is not None, timeout=WAIT_MS)
    assert w.table_shown() is None
    assert not w.center_tabs().isVisible()
    # a table-format key, then Back to the fixed one
    sw.table(fid, "/table")
    assert w.grid_panel().current() == (fid, table_target("/table"))
    sw.go(fid, FIXED)
    qtbot.waitUntil(lambda: w.table_shown() == (fid, FIXED), timeout=WAIT_MS)
    wait_enabled(qtbot, w, "go.back")
    trigger(w, "go.back")
    qtbot.waitUntil(lambda: w.table_shown() == (fid, "/table"), timeout=WAIT_MS)
    sw.wait_shown(fid, table_target("/table"))


def test_plot_commands_on_a_table_never_send_a_table_target(
    search_window: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule 65 (8.2 W3-A, the NUL spy): on ``/fixed`` and ``/variants/blocks_table`` Plot with
    the grid focused, Use Column as X Axis, Plot Selected and the statistics pane build every
    ``ColumnRef`` through ``GridController.column_ref`` and ``services.tables.scale_ref``: the
    series carry the table's column names, a values-block column is an element of its member,
    the X is the frame's index; no ``"\\x00"`` reaches a ``PlotRequest``, a ``StatsRequest`` or
    any ``ScanSpec`` built in this process; Plot Row stays disabled on a table."""
    from tinyh5.services.plot_types import ScanSpec

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    services = w.services
    built: list[object] = []
    real_post_init = ScanSpec.__post_init__

    def recording_post_init(self: ScanSpec) -> None:
        real_post_init(self)
        built.append(self)

    monkeypatch.setattr(ScanSpec, "__post_init__", recording_post_init)
    requests: list[object] = []
    for service, name in ((services.plot, "open"), (services.stats, "request")):
        real = getattr(service, name)

        def record(request: object, _real: Any = real) -> None:
            requests.append(request)
            _real(request)

        monkeypatch.setattr(service, name, record)
    routed: list[tuple[int, str]] = []
    gc = w.grid_panel().controller
    real_column_ref = gc.column_ref

    def column_ref(logical: int, path: str) -> ColumnRef | None:
        routed.append((logical, path))
        return real_column_ref(logical, path)

    monkeypatch.setattr(gc, "column_ref", column_ref)
    scales: list[object] = []
    real_scale_ref = tables_module.scale_ref

    def scale_ref(scale: Any) -> ColumnRef | None:
        scales.append(scale)
        return real_scale_ref(scale)

    monkeypatch.setattr(main_window_module, "scale_ref", scale_ref)

    fid = sw.open("pandas_store.h5")
    target = table_target(FIXED)
    grid = sw.table(fid, FIXED)
    # Plot (the grid focused): the column "value" against the frame's index
    current_column(qtbot, grid, logical_of(gc, "value"))
    wait_enabled(qtbot, w, "plot.plot")
    assert not w.registry.action("plot.plot_row").isEnabled()
    trigger(w, "plot.plot")
    sw.wait_plotted(fid, target)
    spec = sw.plot.spec
    assert [ref.name for ref in spec.ys] == ["value"]
    assert all(TABLE_SEP not in ref.path for ref in spec.ys)
    assert spec.x is not None
    assert TABLE_SEP not in spec.x.path
    assert (fid, target) in {(fid, p) for _, p in routed}
    assert scales, "the X was not built through services.tables.scale_ref"
    # Use Column as X Axis while the Plot tab is not shown: the notice names the column
    trigger(w, "view.center_data")
    grid = sw.wait_shown(fid, target)
    current_column(qtbot, grid, logical_of(gc, "id"))
    wait_enabled(qtbot, w, "plot.use_as_x")
    trigger(w, "plot.use_as_x")
    wait_notice(qtbot, w, "'id' is the X axis of this dataset's plots.")
    current_column(qtbot, grid, logical_of(gc, "value"))
    trigger(w, "plot.plot")
    sw.wait_plotted(fid, target)
    x = sw.plot.spec.x
    assert x is not None
    assert x.name == "id"
    assert TABLE_SEP not in x.path
    # Plot Selected: every plottable column (the X left out, the pickled columns skipped)
    trigger(w, "view.center_data")
    grid = sw.wait_shown(fid, target)
    gc.select_all()
    wait_enabled(qtbot, w, "plot.plot_selected")
    trigger(w, "plot.plot_selected")
    sw.wait_plotted(fid, target)
    names = [ref.name for ref in sw.plot.spec.ys]
    assert "value" in names, names
    assert "id" not in names, names
    assert not {"label", "obj"} & set(names), names
    w._plot_row()  # refused on a table even when called directly
    assert [ref.name for ref in sw.plot.spec.ys] == names
    # the statistics pane on the table's current column
    trigger(w, "view.center_data")
    grid = sw.wait_shown(fid, target)
    current_column(qtbot, grid, logical_of(gc, "value"))
    w.registry.action("view.column_stats").trigger()
    qtbot.waitUntil(
        lambda: any(type(r).__name__ == "StatsRequest" for r in requests), timeout=WAIT_MS
    )
    # a values-block column of a table-format frame: an element of its member
    blocks = sw.table(fid, BLOCKS)
    current_column(qtbot, blocks, logical_of(gc, "b2"))
    trigger(w, "plot.plot")
    sw.wait_plotted(fid, table_target(BLOCKS))
    (b2,) = sw.plot.spec.ys
    assert (b2.path, b2.member, b2.element, b2.name) == (
        f"{BLOCKS}/table",
        ("values_block_1",),
        1,
        "b2",
    )
    x = sw.plot.spec.x
    assert x is not None
    assert (x.path, x.member) == (f"{BLOCKS}/table", ("index",))
    assert built, "no ScanSpec was built"
    bad = nul_strings(requests, "request") + nul_strings(built, "ScanSpec")
    assert bad == [], bad


def test_the_command_palette_runs_commands_and_objects_also_from_text_fields(
    search_window: Any,
) -> None:
    """3.4, 6.4, 8.2: ⌘K / Ctrl+K opens the in-window palette from the tree, runs a command
    after it closed, opens it from the focused tree filter too (``PaletteShortcutFilter`` on the
    focused field: one that takes every ``ShortcutOverride`` still lets the palette's sequence
    through) and closes it again; an object pick navigates and focuses the tree; the toolbar's
    button toggles it. ``release()`` removes the filter from the field."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QLineEdit

    from tinyh5.services.palette_types import CommandEntry
    from tinyh5.ui.palette.sources import ObjectHit

    class Greedy(QLineEdit):
        """Takes every ShortcutOverride (as Linux's line edits take Ctrl+K)."""

        def event(self, e: QEvent) -> bool:
            if e.type() == QEvent.Type.ShortcutOverride:
                e.accept()
                return True
            return super().event(e)

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    zoo = sw.open("zoo.h5")
    go(qtbot, w, zoo, "/dtypes/int32")
    palette = w.command_palette()
    action = w.registry.action("view.command_palette")
    sequence = action.shortcut()
    assert not sequence.isEmpty()
    assert palette.parentWidget() is w
    assert not palette.isWindow()
    focus_on(qtbot, w.tree_view())
    QTest.keySequence(w.tree_view(), sequence)
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    field = palette.field()
    qtbot.waitUntil(field.hasFocus, timeout=WAIT_MS)
    QTest.keyClicks(field, "toggle inspector")

    def first_is(action_id: str) -> bool:
        results = palette.results()
        first = results[0] if results else None
        return (
            not palette.scanning()
            and isinstance(first, CommandEntry)
            and first.action_id == action_id
        )

    qtbot.waitUntil(lambda: first_is("view.inspector"), timeout=WAIT_MS)
    QTest.keyClick(field, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: not w.pane_visible("inspector"), timeout=WAIT_MS)
    assert not palette.is_open()
    # from the focused tree filter
    edit = w.tree_panel().filter_edit
    focus_on(qtbot, edit)
    QTest.keySequence(edit, sequence)
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    QTest.keySequence(palette.field(), sequence)  # the same keys close it
    qtbot.waitUntil(lambda: not palette.is_open(), timeout=WAIT_MS)
    qtbot.waitUntil(edit.hasFocus, timeout=WAIT_MS)
    greedy = Greedy(w)
    greedy.show()
    try:
        focus_on(qtbot, greedy)
        combo = sequence[0]
        override = QKeyEvent(QEvent.Type.ShortcutOverride, combo.key(), combo.keyboardModifiers())
        override.ignore()
        QApplication.sendEvent(greedy, override)
        assert not override.isAccepted()  # the filter let the window's shortcut have it
        focus_on(qtbot, edit)
        # an object: a loaded name navigates and the tree takes the focus
        QTest.keySequence(edit, sequence)
        qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
        QTest.keyClicks(palette.field(), "uint16")

        def object_row() -> int | None:
            if palette.scanning():
                return None
            for i, item in enumerate(palette.results()):
                if isinstance(item, ObjectHit) and item.entry.path == "/dtypes/uint16":
                    return i
            return None

        qtbot.waitUntil(lambda: object_row() is not None, timeout=WAIT_MS)
        row = object_row()
        assert row is not None
        palette.run_row(row)
        wait_current(qtbot, w, zoo, "/dtypes/uint16")
        qtbot.waitUntil(w.tree_view().hasFocus, timeout=WAIT_MS)
        assert not palette.is_open()
        # the toolbar's button toggles it
        button = w.palette_button()
        assert button.parent() is w.toolbar()
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: not palette.is_open(), timeout=WAIT_MS)
        focus_on(qtbot, greedy)
        w.release()
        override = QKeyEvent(QEvent.Type.ShortcutOverride, combo.key(), combo.keyboardModifiers())
        override.ignore()
        QApplication.sendEvent(greedy, override)
        assert override.isAccepted()  # released: the filter is gone
        assert w.palette_objects().lease_bytes == 0
    finally:
        shiboken6.delete(greedy)


def test_no_python_event_filter_sees_every_event(main_window: MainWindow) -> None:
    """An event filter on the application is a call into Python for every event of every object:
    two of them took a fifth of the UI thread's time while CI's slowest Linux runners showed a
    plot (P4). The palette's own, while it is open, is the one exception."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QLabel

    filters: list[str] = []

    def profile(frame: Any, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code.co_name == "eventFilter":
            filters.append(frame.f_code.co_qualname)

    label = QLabel("any object", main_window)
    sys.setprofile(profile)
    try:
        QApplication.sendEvent(label, QEvent(QEvent.Type.User))
    finally:
        sys.setprofile(None)
    assert filters == []


def context_root(qtbot: QtBot, services: Any) -> Path | None:
    """The I/O context's cache root (a job on the I/O thread, where the context lives)."""
    from tinyh5.services.requests import Outcome, Priority

    got: list[Outcome] = []
    services.io.submit(
        Priority.VISIBLE, ("w3a-test", 0), lambda ctx, _t: ctx.cache_root, got.append, label="root"
    )
    qtbot.waitUntil(lambda: bool(got), timeout=WAIT_MS)
    assert got[0].ok, got[0].error
    value = got[0].value
    assert value is None or isinstance(value, Path), value
    return value


@pytest.mark.parametrize("case", ["accepted", "missing", "no answer"])
def test_a_stored_cache_folder_is_checked_before_it_is_used(  # noqa: PLR0917
    qtbot: QtBot,
    app_paths: Any,
    icons_theme: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    app_runtime: None,
    case: str,
) -> None:
    """3.5.3, 5.3, 8.2: with a stored ``cache/dir`` the I/O context starts without a cache
    folder and the window checks the folder on the I/O thread (no parent created): accepted,
    the plot and statistics services move there (no former root, no notice); a folder whose
    parent is missing (an unmounted volume), or a check that does not answer within
    ``CACHE_CHECK_TIMEOUT_MS``, gives the default folder for the session with 5.3's notice, the
    stored value kept and nothing created; a late answer moves nothing."""
    from tinyh5.app import build_services
    from tinyh5.core.budget import MemoryBudget
    from tinyh5.core.util import MiB
    from tinyh5.services import plot_jobs as plot_jobs_module
    from tinyh5.services import plot_service as plot_service_module
    from tinyh5.services.plot_cache import CACHE_SUBDIR
    from tinyh5.services.preferences import CACHE_FALLBACK_TEXT
    from tinyh5.services.settings import Settings
    from tinyh5.ui.theme.fonts import fallback_data_font

    stored = Settings(app_paths.settings_file)
    folder = tmp_path / "chosen" if case == "accepted" else tmp_path / "unmounted" / "cache"
    if case == "accepted":
        folder.mkdir()
    if case == "no answer":
        monkeypatch.setattr(main_window_module, "CACHE_CHECK_TIMEOUT_MS", 150)
        real_check = plot_jobs_module.job_cache_dir_check

        def slow_check(ctx: Any, token: Any, **kwargs: Any) -> Any:
            time.sleep(1.0)  # a hung volume (I/O thread)
            return real_check(ctx, token, **kwargs)

        monkeypatch.setattr(plot_service_module, "job_cache_dir_check", slow_check)
    stored.set_cache_dir(str(folder))
    services = build_services(
        MemoryBudget(512 * MiB), app_paths, start_worker=False, check_payloads=True, settings=stored
    )
    assert services.cache_check == str(folder)
    window = MainWindow(
        services, icons_theme.theme, icons_theme.icons, stored, fallback_data_font()
    )
    default_root = app_paths.cache_dir / CACHE_SUBDIR
    try:
        if case == "accepted":
            want = Path(os.path.realpath(folder)) / CACHE_SUBDIR
            qtbot.waitUntil(lambda: context_root(qtbot, services) == want, timeout=WAIT_MS)
            assert window.status().notice_text() is None
        else:
            notice = CACHE_FALLBACK_TEXT.format(path=str(folder))
            qtbot.waitUntil(lambda: window.status().notice_text() == notice, timeout=WAIT_MS)
            assert window.status().notice_severity() == "warning"
            qtbot.waitUntil(lambda: context_root(qtbot, services) == default_root, timeout=WAIT_MS)
            if case == "no answer":
                time.sleep(1.2)  # the late answer arrives: it moves nothing
                qtbot.wait(100)
                assert context_root(qtbot, services) == default_root
            assert not folder.exists()
            assert not folder.parent.exists()
        assert stored.cache_dir() == str(folder)  # the stored value stays
        assert services.plot.former_roots() == ()
        assert services.stats.former_roots() == ()
    finally:
        window.release()
        window.close()
        shiboken6.delete(window)
        assert services.shutdown(2.0)


def test_search_from_the_tree_and_the_shortcut_streams_stops_and_shows_results(
    search_window: Any,
) -> None:
    """4.5 #6, 3.3, 6.3, 8.2: the tree filter's "Search whole file for “q”" shows the hidden
    results pane and searches the selection's file; results stream into the list; Return on a
    result selects it in the tree (a ``/wide`` child far beyond the first page, paged in
    lazily) while the focus stays in the list; Copy with the list focused copies the selected
    paths; Edit > Search Whole File… searches the filter's text, else focuses the pane's field;
    Escape stops a running search; the pane's close button hides it."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    pane = sw.search_pane
    assert not w.registry.action("edit.search_file").isEnabled()  # no file open (6.3)
    for action_id in ("view.command_palette", "view.search_results", "edit.settings"):
        assert w.registry.action(action_id).isEnabled(), action_id
    wide = sw.open("wide_group.h5")
    wait_enabled(qtbot, w, "edit.search_file")
    assert pane.isHidden()
    # the tree's button
    edit = w.tree_panel().filter_edit
    focus_on(qtbot, edit)
    QTest.keyClicks(edit, "c00195")
    button = w.tree_panel().search_button
    qtbot.waitUntil(button.isVisible, timeout=WAIT_MS)
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(pane.isVisible, timeout=WAIT_MS)
    assert w.registry.action("view.search_results").isChecked()
    state = sw.wait_search()
    assert (state.phase, state.matches) == ("done", 100), state
    paths = [hit.path for hit in sw.results.hits()]
    assert paths == [f"/wide/c00195{i:02d}" for i in range(100)]
    # Return on a result: the tree selects it, the list keeps the focus
    row = paths.index("/wide/c0019577")
    view = pane.list
    focus_on(qtbot, view)
    view.setCurrentIndex(sw.results.index(row))
    QTest.keyClick(view, Qt.Key.Key_Return)
    wait_current(qtbot, w, wide, "/wide/c0019577")
    assert view.hasFocus()
    # Copy with the list focused: the selected results' paths
    view.selectionModel().clearSelection()
    view.setCurrentIndex(sw.results.index(row))
    wait_enabled(qtbot, w, "edit.copy")
    trigger(w, "edit.copy")
    assert clipboard_text() == "/wide/c0019577"
    # Edit > Search Whole File… without filter text: the field takes the focus
    edit.clear()
    trigger(w, "edit.search_file")
    qtbot.waitUntil(pane.field.hasFocus, timeout=WAIT_MS)
    # … with filter text: it searches for it
    edit.setText("ü-c")
    trigger(w, "edit.search_file")
    state = sw.wait_search()
    assert (state.phase, [h.path for h in sw.results.hits()]) == ("done", ["/wide/ü-c"])
    # Escape in the field stops a running search
    pane.field.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(pane.field.hasFocus, timeout=WAIT_MS)
    pane.start("no such name anywhere")
    assert sw.search.state().phase == "running"
    QTest.keyClick(pane.field, Qt.Key.Key_Escape)
    assert sw.search.state().phase == "stopped"
    # the pane's close button hides it and clears it
    qtbot.mouseClick(pane.close_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(pane.isHidden, timeout=WAIT_MS)
    assert not w.registry.action("view.search_results").isChecked()
    assert sw.results.rowCount() == 0
    assert sw.results.nbytes == 0


def test_the_results_pane_is_persisted_with_the_layout(
    qtbot: QtBot, make_main_window: Callable[..., MainWindow], settings: Any
) -> None:
    """``sidebar/search_shown`` and ``sidebar/search_sizes`` (4.6): View > Show Search Results
    shows the pane under the tree at the stored heights; the layout saves both; a window made
    afterwards shows it again."""
    w = make_main_window()
    roomy(qtbot, w)
    assert w.search_pane().isHidden()
    trigger(w, "view.search_results")
    qtbot.waitUntil(w.search_pane().isVisible, timeout=WAIT_MS)
    assert settings.search_shown()
    sidebar = w.sidebar()
    total = sum(sidebar.sizes())
    sidebar.setSizes([total - 300, 300])
    qtbot.waitUntil(lambda: sidebar.sizes()[1] == 300, timeout=WAIT_MS)
    w.save_layout()
    assert settings.search_sizes() == (total - 300, 300)
    again = make_main_window(settings=settings)
    roomy(qtbot, again)
    qtbot.waitUntil(again.search_pane().isVisible, timeout=WAIT_MS)
    assert again.registry.action("view.search_results").isChecked()
    trigger(again, "view.search_results")
    qtbot.waitUntil(again.search_pane().isHidden, timeout=WAIT_MS)
    assert not settings.search_shown()


def test_settings_is_one_non_modal_dialog_whose_values_apply_live(
    qtbot: QtBot,
    main_window: MainWindow,
    settings: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3.5.1, 3.5.2, rule 73, 8.2: Edit > Settings… shows one non-modal dialog (a second ⌘,
    raises the same one); a budget change is ``MemoryBudget.set_total`` on the UI thread, the
    gauge shows the new total and the worker's PING its share; Automatic is
    ``default_total()``; the theme, the prefetch margin and number formats apply live; the Data
    menu's number formats and the View menu's theme reach an open dialog
    (``SettingsApplier.changed``)."""
    from tinyh5.core.budget import WORKER, default_total
    from tinyh5.core.util import MiB
    from tinyh5.services.worker_protocol import WOp, WReply
    from tinyh5.ui.settings.apply import KEY_BUDGET, KEY_PREFETCH, KEY_THEME, NUMBER_FORMAT_KEYS
    from tinyh5.ui.settings.dialog import SettingsDialog

    w = main_window
    activate(qtbot, w)
    services = w.services
    budget = services.budget
    trigger(w, "edit.settings")
    dialog = w.settings_dialog()
    assert dialog is not None
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    assert not dialog.isModal()
    assert dialog.objectName() == "settingsDialog"
    trigger(w, "edit.settings")
    assert w.settings_dialog() is dialog
    assert len(w.findChildren(SettingsDialog)) == 1
    role = w.registry.action("edit.settings").menuRole()
    assert role == (
        QAction.MenuRole.PreferencesRole if sys.platform == "darwin" else QAction.MenuRole.NoRole
    )
    applier = w.settings_applier()
    changed: list[str] = []
    applier.changed.connect(changed.append)
    # the memory budget
    worker = services.worker
    qtbot.waitUntil(lambda: getattr(worker, "state", "ready") == "ready", timeout=WAIT_MS)

    def worker_total() -> int:
        got: list[WReply] = []
        worker.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got.append)
        qtbot.waitUntil(lambda: bool(got), timeout=WAIT_MS)
        value = got[-1].value
        assert isinstance(value, dict)
        return int(value["budget_total"])

    gauge = w.status().gauge()
    assert applier.apply(KEY_BUDGET, 256 * MiB) is None
    assert budget.total == 256 * MiB
    assert settings.budget_bytes() == 256 * MiB
    qtbot.waitUntil(
        lambda: (snap := gauge.snapshot()) is not None and snap.total == 256 * MiB,
        timeout=WAIT_MS,
    )
    qtbot.waitUntil(lambda: worker_total() == budget.limit(WORKER), timeout=WAIT_MS)
    assert applier.apply(KEY_BUDGET, 0) is None  # Automatic
    assert budget.total == default_total()
    assert settings.budget_bytes() == 0
    assert applier.apply(KEY_BUDGET, 512 * MiB) is None
    # the theme: the View menu's radios follow, and the View menu reaches the dialog
    assert applier.apply(KEY_THEME, "dark") is None
    assert w._theme.preference() == "dark"
    assert w.registry.action("view.theme_dark").isChecked()
    changed.clear()
    trigger(w, "view.theme_light")
    assert KEY_THEME in changed
    # the grid's prefetch margin (GridPanel.set_prefetch_screens)
    margins: list[int] = []
    monkeypatch.setattr(w.grid_panel(), "set_prefetch_screens", margins.append, raising=False)
    assert applier.apply(KEY_PREFETCH, 2) is None
    assert margins == [2]
    assert settings.prefetch_screens() == 2
    # the Data menu's number formats reach the dialog
    changed.clear()
    trigger(w, "data.cycle_float")
    assert set(NUMBER_FORMAT_KEYS) <= set(changed)
    # Escape closes it; ⌘, shows the same one again
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not dialog.isVisible(), timeout=WAIT_MS)
    trigger(w, "edit.settings")
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    assert w.settings_dialog() is dialog


def test_a_cache_move_through_settings(
    qtbot: QtBot, main_window: MainWindow, settings: Any, app_paths: Any, tmp_path: Path
) -> None:
    """3.5.3, rule 72, 8.2: a folder committed on the Cache page is checked on the I/O thread,
    stored, and both caches move there (``<folder>/pyramids``); the default folder becomes a
    former root of both and is cleared; Use Default moves them back."""
    from tinyh5.services.plot_cache import CACHE_SUBDIR
    from tinyh5.ui.settings.apply import KEY_CACHE_DIR

    w = main_window
    services = w.services
    applier = w.settings_applier()
    checks: list[object] = []
    applier.cacheDirChecked.connect(checks.append)
    default_root = app_paths.cache_dir / CACHE_SUBDIR
    folder = tmp_path / "moved here"
    with qtbot.waitSignal(
        services.plot.cacheInfo, timeout=WAIT_MS, check_params_cb=lambda i: i.op == "clear_root"
    ):
        assert applier.apply(KEY_CACHE_DIR, str(folder)) is None
    assert checks
    assert getattr(checks[-1], "ok", False)
    assert settings.cache_dir() == str(folder)
    new_root = Path(os.path.realpath(folder)) / CACHE_SUBDIR
    assert context_root(qtbot, services) == new_root
    assert services.plot.former_roots() == (default_root,)
    assert services.stats.former_roots() == (default_root,)
    with qtbot.waitSignal(
        services.plot.cacheInfo, timeout=WAIT_MS, check_params_cb=lambda i: i.op == "clear_root"
    ):
        assert applier.apply(KEY_CACHE_DIR, "") is None
    assert settings.cache_dir() == ""
    assert context_root(qtbot, services) == default_root
    assert services.plot.former_roots() == (new_root,)


def test_shutdown_during_a_search(search_window: Any) -> None:
    """3.9, 4.5 #6: the window's release cancels a running search and gives its results'
    lease back; ``AppServices.shutdown`` stops the search service first: in time, its task
    finished, nothing emitted afterwards."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    services = w.services
    sw.open("wide_group.h5")
    sw.start_search("no such name anywhere")
    assert sw.search.state().phase == "running"
    emitted: list[object] = []
    for signal in (services.search.partReady, services.search.finished, services.search.failed):
        signal.connect(emitted.append)
    w.release()
    assert sw.results.nbytes == 0
    assert services.search.current() is None
    assert services.shutdown(2.0)
    assert services.tasks.tasks() == []
    emitted.clear()
    qtbot.wait(300)
    assert emitted == []


# ---------------------------------------------------------------- fallback fonts (CI run 24)
def test_the_main_window_warms_the_fallback_fonts(
    monkeypatch: pytest.MonkeyPatch, make_main_window: Callable[..., Any]
) -> None:
    """The window finds the fallback fonts for CJK, Hangul and emoji while it is built (in the
    data font and its own), not in the first paint that shows such text."""
    calls: list[tuple[Any, ...]] = []

    def spy(*fonts: Any) -> float:
        calls.append(fonts)
        return 0.0

    monkeypatch.setattr(main_window_module, "warm_fallback_fonts", spy)
    window = make_main_window(show=False)
    assert len(calls) == 1
    data, ui = calls[0]
    assert data == window._data_font
    assert ui == window.font()


#: A fresh process times its first draw of text in the scripts of ``FALLBACK_SAMPLE`` (other
#: characters of them), after ``warm_fallback_fonts`` when argv[1] is "warm".
_FALLBACK_CHILD = """
import json, sys, time
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication
app = QApplication(sys.argv[:1])
from tinyh5.ui.theme.fonts import data_font, warm_fallback_fonts
font = data_font()
warmed = warm_fallback_fonts(font, app.font()) if sys.argv[1] == "warm" else 0.0
image = QImage(400, 32, QImage.Format.Format_ARGB32_Premultiplied)
image.fill(0)
painter = QPainter(image)
painter.setFont(font)
t0 = time.perf_counter()
painter.drawText(QRectF(image.rect()), Qt.AlignmentFlag.AlignLeft, "漢字 カタカナ 한글 🌍")
first = (time.perf_counter() - t0) * 1000.0
painter.end()
print(json.dumps({"warm_ms": warmed, "first_ms": first}))
"""


def _first_cjk_draw(mode: str) -> dict[str, float]:
    from tests.ui import plotdriver

    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    done = subprocess.run(
        [sys.executable, "-c", _FALLBACK_CHILD, mode],
        cwd=plotdriver.REPO,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    result: dict[str, float] = json.loads(done.stdout.strip().splitlines()[-1])
    return result


def test_the_fallback_warm_up_spares_the_first_cjk_paint() -> None:
    """CI runs 21 and 24: the memory session's largest stall was the first paint of CJK text in
    a process (235-258 ms on CI's macOS runner, 31-93 ms on the development Mac). After the
    warm-up, a first draw of other characters of the same scripts costs at most a third of a
    cold one (or 5 ms where the cold one is cheap, as where no CJK font is installed)."""
    cold = _first_cjk_draw("cold")
    warm = _first_cjk_draw("warm")
    assert warm["first_ms"] <= max(cold["first_ms"] / 3.0, 5.0), (cold, warm)


#: A fresh process warms the fallback fonts with argv[1] as the sample (the app's own when it
#: is empty), then draws the texts of standard input in the data font and the window's, and
#: prints how many font families Qt looked up in each part (its log category
#: ``qt.text.font.match`` has one line per family it matches and loads).
_LOOKUP_CHILD = """
import json, sys, time
from PySide6.QtCore import QLoggingCategory, QPointF, qInstallMessageHandler
from PySide6.QtGui import QFontDatabase, QFontInfo, QImage, QPainter
from PySide6.QtWidgets import QApplication
app = QApplication(sys.argv[:1])
from tinyh5.ui.theme import fonts
texts = json.loads(sys.stdin.buffer.read().decode("utf-8"))
used = (fonts.data_font(), app.font())
fonts.FALLBACK_SAMPLE = sys.argv[1] or fonts.FALLBACK_SAMPLE
looked_up = []
def handler(mode, context, text):
    if text.startswith("Family name match pass"):
        looked_up.append(text.split("'")[1])
qInstallMessageHandler(handler)
QLoggingCategory.setFilterRules("qt.text.font.match=true")
warm_ms = fonts.warm_fallback_fonts(*used)
warm = list(looked_up)
looked_up.clear()
image = QImage(400, 32, QImage.Format.Format_ARGB32_Premultiplied)
image.fill(0)
painter = QPainter(image)
t0 = time.perf_counter()
for font in used:
    painter.setFont(font)
    for text in texts:
        painter.drawText(QPointF(4.0, 24.0), text)
after_ms = (time.perf_counter() - t0) * 1000.0
painter.end()
print(json.dumps({
    "data_font": QFontInfo(used[0]).family(), "families": len(QFontDatabase.families()),
    "warm_lookups": len(warm), "warm_ms": round(warm_ms, 1),
    "after_lookups": len(looked_up), "after_ms": round(after_ms, 1), "after": looked_up,
}))
"""
#: Each symbol as text of each script of big_table's notes, and Cyrillic.
_SYMBOL_TEXTS = [before + symbol for before in "aσж語モ한" for symbol in "→★✓€£🌍😀🚀"]
#: The sample until CI run 40: its symbols follow Hangul only.
_OLD_SAMPLE = "Ωж 日本語のメモ・東京 中文 한국어 → ★ ✓ € 😀🚀"


def test_the_fallback_warm_up_leaves_no_font_to_look_up(
    record_property: Callable[[str, object], None],
) -> None:
    """CI run 40: the Windows memory session stalled for 151.1 ms, most of it one paint of
    big_table's notes. Qt lists the fallback fonts per script (on Windows every installed font
    for Latin text) and gives a symbol the script of the text before it, so the old sample,
    with symbols after Hangul only, left fonts to search in the first paint of others. Counted,
    not timed: after the warm-up no symbol in any script of the notes makes Qt look up another
    font. The old sample's counts are recorded beside it (CI run 41: 5 on macOS, 2 on Windows).
    """
    from tests.ui import plotdriver

    seen: dict[str, dict[str, Any]] = {}
    for name, sample in (("old_sample", _OLD_SAMPLE), ("sample", "")):
        done = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", _LOOKUP_CHILD, sample],
            cwd=plotdriver.REPO,
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            input=json.dumps(_SYMBOL_TEXTS).encode("utf-8"),
            capture_output=True,
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-4000:]
        seen[name] = json.loads(done.stdout.decode("utf-8").strip().splitlines()[-1])
        for key, value in seen[name].items():
            record_property(f"fallback_{name}_{key}", value)
    assert seen["sample"]["warm_lookups"] > 0, f"Qt logged no lookup at all: {seen}"
    assert seen["sample"]["after_lookups"] == 0, seen

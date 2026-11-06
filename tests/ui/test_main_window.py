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
from PySide6.QtGui import QContextMenuEvent, QGuiApplication, QPalette, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QMenu,
    QSplitter,
    QToolButton,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.guard import allow_direct_reads
from tests.timing import ui_limit
from tests.ui.conftest import GridWindow
from tinyh5.core.budget import DECODED_STRINGS, READ_SCRATCH
from tinyh5.core.filehandle import NOTICE_SWMR
from tinyh5.core.util import library_versions
from tinyh5.services.cells import NumberFormat
from tinyh5.services.cli import CliArgs, OpenRequest
from tinyh5.services.goto import GotoTarget
from tinyh5.services.gridgeom import CellRange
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
    assert isinstance(panes[0], TreePanel)
    assert panes[0].objectName() == "treePanel"
    assert panes[1].findChild(CenterStack, "centerStack") is w.center()
    assert isinstance(panes[2], InspectorPanel)
    assert panes[2].objectName() == "inspectorPanel"
    assert panes[0].minimumWidth() == TREE_MIN_WIDTH == 200
    assert panes[2].minimumWidth() == INSPECTOR_MIN_WIDTH == 260
    assert [splitter.isCollapsible(i) for i in range(3)] == [True, False, True]
    status = w.statusBar()
    assert isinstance(status, MainStatusBar)
    assert status.objectName() == "statusBar"
    assert w.tree_view() is panes[0].view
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
    env = {**os.environ, "QT_QPA_PLATFORM": f"offscreen:configfile={config}"}
    done = subprocess.run(
        [sys.executable, "-c", _FIRST_START_CHILD, str(tmp_path)],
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
    file anew at the object last selected (7.5)."""
    w = main_window
    copy = tmp_path / "copy.h5"
    shutil.copyfile(ci_fixture_path("zoo.h5"), copy)
    gone = open_file(qtbot, w, copy)
    go(qtbot, w, gone, "/dtypes")
    copy.unlink()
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
    shutil.copyfile(ci_fixture_path("zoo.h5"), copy)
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
    opens it in SWMR read mode with the SWMR notice."""
    path = tmp_path / "swmr.h5"
    with h5py.File(path, "w", libver="latest") as f:
        f.create_dataset("data", data=np.arange(10), maxshape=(None,), chunks=(10,))
    child = (
        "import os, sys, h5py\n"
        "f = h5py.File(sys.argv[1], 'a', libver='latest')\n"
        "f.swmr_mode = True\n"
        "os._exit(0)\n"
    )
    subprocess.run([sys.executable, "-c", child, str(path)], check=True, timeout=60)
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
    assert info.notice == NOTICE_SWMR
    qtbot.waitUntil(lambda: len(w.banners()) == 1, timeout=WAIT_MS)
    (banner,) = w.banners()
    assert banner.severity == "info"
    assert banner.message() == NOTICE_SWMR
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
    qtbot.waitUntil(lambda: w.inspector().snippet() is not None, timeout=WAIT_MS)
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
    qtbot.waitUntil(lambda: w.inspector().snippet() is not None, timeout=WAIT_MS)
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
    removals: list[int] = []
    model.rowsRemoved.connect(lambda *_args: removals.append(1))
    t0 = time.perf_counter()
    w._close_all()
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert elapsed_ms <= ui_limit(50), f"Close All took {elapsed_ms:.1f} ms"
    assert model.files() == []
    assert len(removals) == 1  # one run of 200 adjacent file rows
    qtbot.waitUntil(lambda: w.center().page() == "welcome", timeout=WAIT_MS)
    qtbot.waitUntil(lambda: not w.registry.action("file.close_all").isEnabled(), timeout=WAIT_MS)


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
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Data", "Summary"]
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
    tabs.setCurrentIndex(1)  # a click or an arrow key on the bar: tabChosen("summary")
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

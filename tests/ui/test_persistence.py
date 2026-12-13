"""Window persistence across two window instances on one INI file (contract 4.13, 4.17, 8.2
"test_persistence.py"): geometry, toolbar state, pane sizes, pane visibility with each pane's
last non-zero width, tree column widths, theme and recent files; a hidden inspector comes back
at its previous width after a restart; unreadable values fall back to the default layout."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QByteArray, QPoint, QSettings, Qt
from pytestqt.qtbot import QtBot

from tests.ui.test_main_window import expected_default_size, open_file, trigger
from tinyh5.services.recent import RecentFiles
from tinyh5.services.settings import DEFAULT_LAST_WIDTHS, SETTINGS_VERSION, Settings
from tinyh5.ui.main_window import MainWindow

pytestmark = pytest.mark.gui


#: A window size that fits the offscreen screen (800 x 800): ``restoreGeometry`` shrinks a
#: saved geometry to the screen, so a larger window would not come back at its size.
FIT = (760, 560)


def fit(qtbot: QtBot, window: MainWindow) -> None:
    window.resize(*FIT)
    qtbot.waitUntil(lambda: (window.width(), window.height()) == FIT, timeout=10_000)
    qtbot.waitUntil(lambda: window.splitter().width() == FIT[0], timeout=10_000)


def restart(window: MainWindow, path: Path, make: Callable[..., MainWindow]) -> MainWindow:
    """Close ``window`` (it saves), delete it, and build a new one on a fresh ``Settings`` of
    the same INI file, as the next start of the app would."""
    window.release()
    window.close()
    shiboken6.delete(window)
    return make(settings=Settings(path))


def test_layout_survives_a_restart(
    qtbot: QtBot,
    make_main_window: Callable[..., MainWindow],
    settings: Settings,
    ci_fixture_path: Callable[[str], Path],
) -> None:
    first = make_main_window()
    fit(qtbot, first)
    first.move(QPoint(20, 60))
    first.splitter().setSizes([220, 268, 270])
    header = first.tree_view().horizontalHeader()
    header.resizeSection(1, 200)
    header.resizeSection(2, 96)
    trigger(first, "view.theme_dark")
    zoo = str(ci_fixture_path("zoo.h5"))
    open_file(qtbot, first, zoo)
    geometry = first.geometry()
    sizes = first.splitter().sizes()
    second = restart(first, settings.path, make_main_window)
    assert (second.width(), second.height()) == FIT
    assert second.geometry() == geometry
    assert second.splitter().sizes() == sizes
    header = second.tree_view().horizontalHeader()
    assert (header.sectionSize(1), header.sectionSize(2)) == (200, 96)
    assert second.toolbar().isVisible()
    assert second.toolBarArea(second.toolbar()) == Qt.ToolBarArea.TopToolBarArea
    fresh = Settings(settings.path)
    assert fresh.window_state() is not None
    assert fresh.theme() == "dark"
    assert fresh.recent() == [zoo]
    assert RecentFiles(fresh.recent()).paths() == [zoo]
    assert fresh.panel_visible("sidebar")
    assert fresh.panel_visible("inspector")


def test_hidden_inspector_comes_back_at_its_width(
    qtbot: QtBot, make_main_window: Callable[..., MainWindow], settings: Settings
) -> None:
    """Collapse the inspector, restart, toggle it back: the previous width returns."""
    first = make_main_window()
    fit(qtbot, first)
    first.splitter().setSizes([210, 268, 280])
    assert first.pane_widths()[2] == 280
    trigger(first, "view.inspector")
    assert not first.pane_visible("inspector")
    second = restart(first, settings.path, make_main_window)
    assert not second.pane_visible("inspector")
    assert second.inspector().isHidden()
    assert not second.registry.action("view.inspector").isChecked()
    assert second.last_widths() == (210, 280)
    trigger(second, "view.inspector")
    assert second.pane_visible("inspector")
    assert second.pane_widths()[2] == 280
    assert second.registry.action("view.inspector").isChecked()


def test_hidden_sidebar_and_a_dragged_pane_survive(
    qtbot: QtBot, make_main_window: Callable[..., MainWindow], settings: Settings
) -> None:
    first = make_main_window()
    fit(qtbot, first)
    first.splitter().setSizes([215, 270, 273])
    trigger(first, "view.sidebar")
    first.splitter().setSizes([0, 758, 0])  # the inspector dragged to the edge
    qtbot.mouseRelease(first.splitter().handle(2), Qt.MouseButton.LeftButton, pos=QPoint(1, 5))
    qtbot.waitUntil(first.inspector().isHidden, timeout=10_000)
    second = restart(first, settings.path, make_main_window)
    assert not second.pane_visible("sidebar")
    assert not second.pane_visible("inspector")
    assert second.last_widths() == (215, 273)
    trigger(second, "view.sidebar")
    assert second.pane_widths()[0] == 215
    trigger(second, "view.inspector")
    assert second.pane_widths()[2] == 273


@pytest.mark.parametrize("damage", ["garbage", "empty_state", "old_state_version"])
def test_unreadable_layout_falls_back_to_the_default(
    make_main_window: Callable[..., MainWindow], settings: Settings, damage: str
) -> None:
    raw = QSettings(str(settings.path), QSettings.Format.IniFormat)
    if damage == "garbage":
        raw.setValue("window/geometry", QByteArray(b"\x01not a geometry"))
        raw.setValue("splitter/main", QByteArray(b"\x02not a splitter state"))
        raw.setValue("window/state", QByteArray(b"\x03not a window state"))
        raw.setValue("window/state_version", SETTINGS_VERSION)
        raw.setValue("tree/column_widths", ["x", "-5"])
    elif damage == "empty_state":
        raw.setValue("splitter/main", QByteArray())
        raw.setValue("panels/inspector", "maybe")
    else:
        raw.setValue("window/state", QByteArray(b"\x00\x00\x00\xff"))
        raw.setValue("window/state_version", SETTINGS_VERSION + 1)
    raw.sync()
    window = make_main_window(settings=Settings(settings.path))
    assert (window.width(), window.height()) == expected_default_size(window)
    tree, _center, inspector = window.pane_widths()
    assert (tree, inspector) == (280, 320)
    assert window.pane_visible("inspector")
    assert window.toolbar().isVisible()


def test_corrupt_ini_gives_the_default_layout(
    make_main_window: Callable[..., MainWindow], tmp_path: Path
) -> None:
    path = tmp_path / "broken.ini"
    path.write_bytes(b"[window\ngeometry=@ByteArray(\xff\xfe\n[[[\n")
    damaged = Settings(path)
    assert not damaged.status_ok()
    window = make_main_window(settings=damaged)
    assert (window.width(), window.height()) == expected_default_size(window)
    assert window.pane_widths()[0] == 280


def test_close_writes_everything_once(main_window: MainWindow, settings: Settings) -> None:
    keys_before = set(QSettings(str(settings.path), QSettings.Format.IniFormat).allKeys())
    assert keys_before == set()
    main_window.close()
    keys = set(QSettings(str(settings.path), QSettings.Format.IniFormat).allKeys())
    expected = {
        "window/geometry",
        "window/state",
        "window/state_version",
        "splitter/main",
        "splitter/last_widths",
        "panels/sidebar",
        "panels/inspector",
        "tree/column_widths",
        "ui/theme",
    }
    assert expected <= keys


def test_save_layout_keeps_last_widths_of_hidden_panes(
    make_main_window: Callable[..., MainWindow], settings: Settings
) -> None:
    window = make_main_window()
    window.splitter().setSizes([333, 444, 288])
    window.set_pane_visible("inspector", False)
    window.save_layout()
    fresh = Settings(settings.path)
    assert fresh.last_widths() == (333, 288)
    assert fresh.panel_visible("inspector") is False
    assert fresh.panel_visible("sidebar") is True


def test_last_widths_wider_than_the_screen_fall_back(
    make_main_window: Callable[..., MainWindow], settings: Settings
) -> None:
    """Widths saved on a large monitor (2,000 px is plausible, below the 8,000 px damage
    limit) would crowd a smaller screen: above 60 % of its width they fall back."""
    settings.set_last_widths((2_000, 1_500))
    settings.set_panel_visible("sidebar", False)  # hidden: last_widths() reports the restored
    settings.set_panel_visible("inspector", False)
    window = make_main_window(settings=settings)
    assert window.screen().availableGeometry().width() * 0.6 < 1_500
    assert window.last_widths() == DEFAULT_LAST_WIDTHS

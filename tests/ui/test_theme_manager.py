"""ThemeManager: manual override, OS following, complete palette, icon tint follows the theme,
preference cycling and persistence, tooltip palette, widget style sheets, switch cost."""

from __future__ import annotations

import functools
import logging
import statistics
import time
from collections.abc import Iterator

import pytest
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QToolTip,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)
from pytestqt.qtbot import QtBot

from tests.timing import limit
from tinyh5.ui.theme.chrome_qss import SPLITTER, STATUSBAR, TOOLBAR
from tinyh5.ui.theme.fonts import data_font, fallback_data_font, ui_font, ui_numeric_font
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import Preference, ThemeManager
from tinyh5.ui.theme.style import TinyStyle
from tinyh5.ui.theme.tokens import DARK, LIGHT

pytestmark = pytest.mark.gui

_R = QPalette.ColorRole
_G = QPalette.ColorGroup
ROLES = [r for r in _R if r not in (_R.NoRole, _R.NColorRoles)]


@pytest.fixture
def restore_app(qapp: QApplication) -> Iterator[QApplication]:
    """Put the application's style, palette, tooltip palette and scheme request back."""
    old_style, old_palette = qapp.style().name(), QPalette(qapp.palette())
    old_tooltip = QPalette(QToolTip.palette())
    yield qapp
    QGuiApplication.styleHints().unsetColorScheme()
    qapp.setStyle(old_style)
    qapp.setPalette(old_palette)
    QToolTip.setPalette(old_tooltip)


@pytest.fixture
def saved() -> list[Preference]:
    return []


@pytest.fixture
def manager(restore_app: QApplication, saved: list[Preference]) -> Iterator[ThemeManager]:
    mgr = ThemeManager(restore_app, IconSet(), preference="light", preference_changed=saved.append)
    yield mgr
    QApplication.styleHints().colorSchemeChanged.disconnect(mgr.on_os_scheme)


def test_style_is_fusion_with_tiny_overrides(qapp: QApplication, manager: ThemeManager) -> None:
    assert isinstance(qapp.style(), TinyStyle)
    assert qapp.style() is manager.style
    assert manager.style.baseStyle().name().lower() == "fusion"


def test_manual_override_sets_every_role(qapp: QApplication, manager: ThemeManager) -> None:
    manager.set_preference("dark")
    pal = qapp.palette()
    assert pal.color(_R.Window).name() == DARK.window
    assert pal.color(_R.Base).name() == DARK.base
    assert pal.color(_G.Inactive, _R.Highlight).name() == DARK.selection_inactive
    assert all(pal.isBrushSet(g, r) for g in (_G.Active, _G.Inactive, _G.Disabled) for r in ROLES)
    assert manager.tokens is DARK
    assert manager.style.tokens is DARK
    assert manager.icons.tokens is DARK


@pytest.mark.parametrize("pref", ["light", "dark"])
def test_override_survives_ten_os_flips(
    qapp: QApplication, manager: ThemeManager, pref: Preference
) -> None:
    manager.set_preference(pref)
    expected = DARK if pref == "dark" else LIGHT
    for i in range(10):
        manager.on_os_scheme(Qt.ColorScheme.Dark if i % 2 == 0 else Qt.ColorScheme.Light)
        assert manager.current == pref
        assert qapp.palette().color(_R.Window).name() == expected.window
        assert qapp.palette().color(_G.Disabled, _R.Text).name() == expected.disabled_text


def test_system_preference_follows_os_scheme(qapp: QApplication, manager: ThemeManager) -> None:
    manager.set_preference("system")
    seen: list[object] = []
    manager.changed.connect(seen.append)
    manager.on_os_scheme(Qt.ColorScheme.Dark)
    assert manager.effective() == "dark"
    assert qapp.palette().color(_R.Window).name() == DARK.window
    manager.on_os_scheme(Qt.ColorScheme.Unknown)  # offscreen, generic X11, Windows high contrast
    assert manager.effective() == "light"
    assert qapp.palette().color(_R.Window).name() == LIGHT.window
    assert seen == [DARK, LIGHT]
    manager.on_os_scheme(Qt.ColorScheme.Light)  # no change of effective theme: no signal
    assert seen == [DARK, LIGHT]


def test_system_preference_follows_ten_os_flips(qapp: QApplication, manager: ThemeManager) -> None:
    manager.set_preference("system")
    for i in range(10):
        dark = i % 2 == 0
        manager.on_os_scheme(Qt.ColorScheme.Dark if dark else Qt.ColorScheme.Light)
        expected = DARK if dark else LIGHT
        assert qapp.palette().color(_R.Base).name() == expected.base
        assert all(qapp.palette().isBrushSet(_G.Active, r) for r in ROLES)


def test_explicit_preference_ignores_os_changes(manager: ThemeManager) -> None:
    manager.set_preference("light")
    manager.on_os_scheme(Qt.ColorScheme.Dark)
    assert manager.current == "light"


def test_cycle_preference_order(manager: ThemeManager, saved: list[Preference]) -> None:
    manager.set_preference("system")
    assert manager.preference() == "system"
    assert manager.cycle_preference() == "light"
    assert manager.preference() == "light"
    assert manager.cycle_preference() == "dark"
    assert manager.current == "dark"
    assert manager.cycle_preference() == "system"
    assert saved == ["system", "light", "dark", "system"]


def test_persistence_callback_only_on_change(
    restore_app: QApplication, saved: list[Preference]
) -> None:
    mgr = ThemeManager(restore_app, IconSet(), preference="dark", preference_changed=saved.append)
    try:
        assert saved == []  # construction applies, it does not persist
        mgr.set_preference("dark")
        assert saved == []
        mgr.set_preference("light")
        assert saved == ["light"]
    finally:
        QApplication.styleHints().colorSchemeChanged.disconnect(mgr.on_os_scheme)


@pytest.mark.allow_logged_errors
def test_failing_persistence_callback_is_logged_not_raised(
    restore_app: QApplication, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(_pref: Preference) -> None:
        raise OSError("disk full")

    mgr = ThemeManager(restore_app, IconSet(), preference="light", preference_changed=broken)
    try:
        with caplog.at_level(logging.ERROR, logger="tinyh5"):
            mgr.set_preference("dark")
        assert mgr.current == "dark"
        assert any("disk full" in (r.exc_text or "") for r in caplog.records)
    finally:
        QApplication.styleHints().colorSchemeChanged.disconnect(mgr.on_os_scheme)


def test_invalid_preference(restore_app: QApplication, manager: ThemeManager) -> None:
    with pytest.raises(ValueError, match="theme preference"):
        manager.set_preference("sepia")  # type: ignore[arg-type]
    assert manager.preference() == "light"
    mgr = ThemeManager(restore_app, IconSet(), preference="sepia")  # type: ignore[arg-type]
    try:
        assert mgr.preference() == "system"
    finally:
        QApplication.styleHints().colorSchemeChanged.disconnect(mgr.on_os_scheme)


def test_tooltip_palette_follows_theme(manager: ThemeManager) -> None:
    manager.set_preference("dark")
    assert QToolTip.palette().color(_R.ToolTipBase).name() == DARK.tooltip_bg
    assert QToolTip.palette().color(_R.ToolTipText).name() == DARK.tooltip_text
    manager.set_preference("light")
    assert QToolTip.palette().color(_R.ToolTipBase).name() == LIGHT.tooltip_bg


def test_icons_retint_without_new_qicons(manager: ThemeManager) -> None:
    icon = manager.icons.icon("group")
    light = icon.pixmap(QSize(16, 16), 2.0).toImage()
    manager.set_preference("dark")
    dark = icon.pixmap(QSize(16, 16), 2.0).toImage()
    opaque = {
        (img.pixelColor(x, y).name(), tag)
        for img, tag in ((light, "l"), (dark, "d"))
        for x in range(img.width())
        for y in range(img.height())
        if img.pixelColor(x, y).alpha() == 255
    }
    assert opaque == {(LIGHT.icon, "l"), (DARK.icon, "d")}


def test_register_qss_applies_and_follows(qtbot: QtBot, manager: ThemeManager) -> None:
    w = QWidget()
    qtbot.addWidget(w)
    manager.register_qss(w, SPLITTER)
    assert LIGHT.border in w.styleSheet()
    manager.set_preference("dark")
    assert DARK.border in w.styleSheet()
    for template in (TOOLBAR, STATUSBAR):
        other = QWidget()
        qtbot.addWidget(other)
        manager.register_qss(other, template)
        assert "$" not in other.styleSheet()
    with pytest.raises(KeyError):
        manager.register_qss(QWidget(), "QWidget { color: $no_such_token; }")


def test_register_qss_drops_deleted_widgets(qtbot: QtBot, manager: ThemeManager) -> None:
    parent = QWidget()
    qtbot.addWidget(parent)
    child = QLabel(parent)
    manager.register_qss(child, "QLabel { color: $text; }")
    manager.register_qss(parent, "QWidget { background: $window; }")
    child.deleteLater()
    qtbot.waitUntil(lambda: parent.findChild(QLabel) is None, timeout=10_000)
    manager.set_preference("dark")  # must not touch the deleted label
    assert DARK.window in parent.styleSheet()
    assert len(manager._qss) == 1


def test_fonts(qapp: QApplication) -> None:
    ui = ui_font()
    num = ui_numeric_font()
    assert num.family() == ui.family()
    assert num.featureValue(num.Tag("tnum")) == 1
    data = data_font(ui)
    assert data.featureValue(data.Tag("tnum")) == 1
    assert data.styleHint() == data.StyleHint.Monospace
    fb = fallback_data_font()
    assert fb.featureValue(fb.Tag("tnum")) == 1


def _busy_window() -> QWidget:
    """About 100 widgets of the kinds the main window has (contract 8.4 theme switch)."""
    w = QWidget()
    grid = QGridLayout(w)
    for i in range(24):
        grid.addWidget(QLabel(f"Label {i}"), i, 0)
        grid.addWidget(QLineEdit(f"value {i}"), i, 1)
        grid.addWidget(QPushButton(f"Button {i}"), i, 2)
        grid.addWidget(QCheckBox(f"Check {i}") if i % 2 else QComboBox(), i, 3)
    tree = QTreeWidget()
    for i in range(30):
        QTreeWidgetItem(tree, [f"item {i}"])
    grid.addWidget(tree, 0, 4, 12, 1)
    table = QTableWidget(40, 6)
    grid.addWidget(table, 12, 4, 12, 1)
    w.resize(1200, 900)
    return w


def test_theme_switch_cost(qtbot: QtBot, manager: ThemeManager) -> None:
    """Apply + palette propagation + repaint of a ~100-widget window: 12.45 ms measured [H15].

    Existing widgets take the new application palette from posted events, so the repaint is
    measured in a zero-time timer queued behind them (and the test checks it saw the new
    palette). Limit ``limit(50, 250)`` ms (contract 8.4).
    """
    w = _busy_window()
    qtbot.addWidget(w)
    w.show()
    qtbot.waitExposed(w)
    w.grab()  # warm-up: fonts, style caches
    label = w.findChild(QLabel)
    assert label is not None
    times: list[float] = []
    for i in range(6):
        pref: Preference = "dark" if i % 2 == 0 else "light"
        expected = DARK if pref == "dark" else LIGHT
        done: list[str] = []

        def finish(t0: float, out: list[str] = done) -> None:
            w.grab()
            times.append((time.perf_counter() - t0) * 1000)
            out.append(label.palette().color(_R.Window).name())

        t0 = time.perf_counter()
        manager.set_preference(pref)
        QTimer.singleShot(0, functools.partial(finish, t0))
        qtbot.waitUntil(functools.partial(bool, done), timeout=10_000)
        assert done == [expected.window]
    median = statistics.median(times)
    assert median <= limit(50, 250), f"theme switch median {median:.1f} ms ({times})"

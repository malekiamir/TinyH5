"""Main status bar: layout, selection summary, notices (persistent worker notice with its
restart button), gauge fed by BudgetBridge (contract 4.12, 3.5, 8.2)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QPalette, QStatusTipEvent
from PySide6.QtWidgets import QApplication, QMainWindow
from pytestqt.qtbot import QtBot

from tests.ui.conftest import IconsTheme
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.util import GiB, MiB
from tinyh5.services.budget_bridge import BudgetBridge
from tinyh5.services.tasks import TaskRegistry
from tinyh5.ui import statusbar as statusbar_module
from tinyh5.ui.statusbar import WORKER_NOTICE, MainStatusBar
from tinyh5.ui.theme.tokens import DARK
from tinyh5.ui.widgets.gauge import MemoryGauge
from tinyh5.ui.widgets.tasks import TaskIndicator

pytestmark = pytest.mark.gui


@dataclass
class Bar:
    bar: MainStatusBar
    budget: MemoryBudget
    bridge: BudgetBridge
    tasks: TaskRegistry
    window: QMainWindow


@pytest.fixture
def sb(qtbot: QtBot, icons_theme: IconsTheme) -> Iterator[Bar]:
    budget = MemoryBudget(2 * GiB)
    bridge = BudgetBridge(budget)
    tasks = TaskRegistry()
    window = QMainWindow()
    qtbot.addWidget(window)
    bar = MainStatusBar(bridge, tasks, icons_theme.theme, icons_theme.icons)
    window.setStatusBar(bar)
    window.resize(1100, 300)
    window.show()
    yield Bar(bar, budget, bridge, tasks, window)
    bridge.close()
    window.close()


def _restart_action(parent: QMainWindow) -> tuple[QAction, list[int]]:
    triggered: list[int] = []
    action = QAction("Restart Background Worker", parent)
    action.triggered.connect(lambda: triggered.append(1))
    return action, triggered


def test_object_name_and_left_to_right_layout(qtbot: QtBot, sb: Bar) -> None:
    bar = sb.bar
    assert bar.objectName() == "statusBar"
    assert isinstance(bar.gauge(), MemoryGauge)
    assert isinstance(bar.task_indicator(), TaskIndicator)
    bar.show_notice("Opened 2 files.")
    bar.set_selection("float32 · 4,096 × 4,096 × 300", 1_234_567)
    sb.tasks.add("Counting links in /wide", lambda: None, show_after_ms=0)
    widgets = [
        bar.notice_widget(),
        bar.selection_label(),
        bar.file_size_label(),
        bar.task_indicator(),
        bar.gauge(),
    ]
    assert all(w is not None for w in widgets)

    def ordered() -> bool:
        if not all(w.isVisible() and w.width() > 0 for w in widgets):
            return False
        xs = [w.geometry().x() for w in widgets]
        return xs == sorted(xs) and len(set(xs)) == len(xs)

    qtbot.waitUntil(ordered, timeout=10_000)
    notice = bar.notice_widget()
    assert notice.width() > bar.gauge().width(), "the notice area takes the stretch"


def test_selection_summary_and_file_size(sb: Bar) -> None:
    bar = sb.bar
    bar.set_selection("float32 · 4,096 × 4,096 × 300", 1_234_567)
    assert bar.selection_text() == "float32 · 4,096 × 4,096 × 300"
    assert bar.file_size_text() == "1.2 MB"
    size_label = bar.file_size_label()
    assert size_label.toolTip() == "File size: 1,234,567 bytes"
    assert size_label.accessibleName() == "Size of the selected file"
    assert bar.selection_label().accessibleName() == "Selected object"
    bar.set_selection("name\udcff", 0)  # not valid UTF-8: shown escaped, never dropped
    assert bar.selection_text() == "name\\xff"
    assert bar.file_size_text() == "0 B"
    bar.set_selection(None, None)
    assert bar.selection_label().isHidden()
    assert bar.file_size_label().isHidden()
    long_badge = "compound · " + "field, " * 200
    bar.set_selection(long_badge, None)
    assert bar.selection_text().endswith("…")
    assert bar.selection_label().toolTip() == long_badge


def test_persistent_worker_notice_with_its_restart_button(
    qtbot: QtBot, sb: Bar, icons_theme: IconsTheme, monkeypatch: pytest.MonkeyPatch
) -> None:
    bar = sb.bar
    action, triggered = _restart_action(sb.window)
    bar.show_notice(WORKER_NOTICE, severity="warning", action=action, persistent=True)
    assert bar.notice_text() == "Background work stopped."
    assert bar.notice_severity() == "warning"
    button = bar.notice_button()
    assert button is not None
    assert button.text() == "Restart Background Worker"
    assert button.accessibleName() == "Restart Background Worker"
    assert bar.notice_widget().accessibleName() == "Warning: Background work stopped."
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    assert triggered == [1]
    # the button follows the action's state
    action.setEnabled(False)
    assert not button.isEnabled()
    action.setEnabled(True)
    assert button.isEnabled()
    # warning notices are drawn on warning_bg (colour plus the warning icon)
    notice = bar.notice_widget()
    qtbot.waitUntil(lambda: notice.isVisible() and notice.width() > 0, timeout=10_000)
    image = notice.grab().toImage()
    assert image.pixelColor(image.width() // 2, 1).name() == icons_theme.theme.tokens.warning_bg

    # a transient notice shows over it, then the persistent one comes back
    monkeypatch.setattr(statusbar_module, "NOTICE_TIMEOUT_MS", 50)
    bar.show_notice("Unknown option --frobnicate was ignored.")
    assert bar.notice_text() == "Unknown option --frobnicate was ignored."
    assert bar.notice_severity() == "info"
    assert bar.notice_button() is None
    qtbot.waitUntil(lambda: bar.notice_text() == WORKER_NOTICE, timeout=10_000)
    assert bar.notice_button() is button
    assert bar.notice_widget().fill_color() == icons_theme.theme.tokens.warning_bg

    bar.clear_notice()
    assert bar.notice_text() is None
    assert bar.notice_button() is None


def test_transient_notice_expires(qtbot: QtBot, sb: Bar, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(statusbar_module, "NOTICE_TIMEOUT_MS", 50)
    sb.bar.show_notice("Opened 'zoo.h5'.")
    assert sb.bar.notice_text() == "Opened 'zoo.h5'."
    assert sb.bar.notice_widget().fill_color() is None  # info: no fill
    qtbot.waitUntil(lambda: sb.bar.notice_text() is None, timeout=10_000)


def test_a_new_persistent_notice_replaces_the_old_one_and_its_action(sb: Bar) -> None:
    bar = sb.bar
    first, first_hits = _restart_action(sb.window)
    bar.show_notice(WORKER_NOTICE, severity="warning", action=first, persistent=True)
    bar.show_notice("File locking is off for this file.", persistent=True)
    assert bar.notice_text() == "File locking is off for this file."
    assert bar.notice_button() is None
    first.setText("Changed")  # the old action no longer drives the (hidden) button
    assert bar.notice_widget().button().text() != "Changed"
    with pytest.raises(ValueError, match="severity"):
        bar.show_notice("x", severity="error")  # type: ignore[arg-type]
    assert first_hits == []


def test_notice_survives_its_action_being_deleted(qtbot: QtBot, sb: Bar) -> None:
    bar = sb.bar
    action, triggered = _restart_action(sb.window)
    bar.show_notice(WORKER_NOTICE, severity="warning", action=action, persistent=True)
    button = bar.notice_button()
    assert button is not None
    destroyed: list[int] = []
    action.destroyed.connect(lambda: destroyed.append(1))
    action.deleteLater()
    qtbot.waitUntil(lambda: bool(destroyed), timeout=10_000)
    button.click()  # no crash, nothing triggered
    assert triggered == []
    bar.show_notice(WORKER_NOTICE, severity="warning", persistent=True)
    assert bar.notice_button() is None


def _hover_tip(sb: Bar, tip: str) -> None:
    """What hovering a widget with a status tip does: ``QMainWindow`` gets the
    ``QStatusTipEvent`` and shows ``tip`` with ``showMessage`` ("" when the pointer leaves)."""
    QApplication.sendEvent(sb.window, QStatusTipEvent(tip))


@pytest.mark.parametrize("tip_first", [False, True], ids=["notice-first", "tip-first"])
def test_a_shown_notice_keeps_the_message_area_from_hover_tips(sb: Bar, tip_first: bool) -> None:
    """A hover status tip never hides a notice, whichever comes first (a tip that arrived
    just after a fast export's notice used to hide it until the pointer moved; one that
    arrived just before was painted under it). With no notice shown the tips show."""
    bar = sb.bar
    _hover_tip(sb, "Open... (⌘O)")
    assert bar.currentMessage() == "Open... (⌘O)"  # no notice: the tip shows
    if not tip_first:
        _hover_tip(sb, "")
    bar.show_notice("Exported 0 rows to '8.csv' (12 B).")
    if not tip_first:
        _hover_tip(sb, "Open... (⌘O)")
    assert bar.notice_text() == "Exported 0 rows to '8.csv' (12 B)."
    assert bar.currentMessage() == ""
    _hover_tip(sb, "")
    _hover_tip(sb, "Save... (⌘S)")
    assert bar.notice_text() == "Exported 0 rows to '8.csv' (12 B)."
    assert bar.currentMessage() == ""
    bar.clear_notice()
    assert bar.notice_text() is None
    _hover_tip(sb, "Open... (⌘O)")
    assert bar.currentMessage() == "Open... (⌘O)"  # the tips show again
    assert bar.notice_text() is None
    _hover_tip(sb, "")
    assert bar.currentMessage() == ""
    assert bar.notice_text() is None  # an empty notice area is not shown again


def test_a_persistent_notice_also_keeps_the_area_and_comes_back_after_a_transient(
    qtbot: QtBot, sb: Bar, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(statusbar_module, "NOTICE_TIMEOUT_MS", 50)
    bar = sb.bar
    bar.show_notice(WORKER_NOTICE, severity="warning", persistent=True)
    _hover_tip(sb, "Open... (⌘O)")
    assert bar.notice_text() == WORKER_NOTICE
    bar.show_notice("Opened 'zoo.h5'.")
    _hover_tip(sb, "Open... (⌘O)")
    assert bar.notice_text() == "Opened 'zoo.h5'."
    qtbot.waitUntil(lambda: bar.notice_text() == WORKER_NOTICE, timeout=10_000)
    _hover_tip(sb, "Open... (⌘O)")
    assert bar.notice_text() == WORKER_NOTICE
    assert bar.currentMessage() == ""


def test_gauge_follows_budget_bridge_snapshots(qtbot: QtBot, sb: Bar) -> None:
    gauge = sb.bar.gauge()
    qtbot.waitUntil(lambda: gauge.label_text() == "0 B / 2.0 GB", timeout=10_000)
    lease = sb.budget.reserve(DECODED_STRINGS, 100 * MiB)
    qtbot.waitUntil(lambda: gauge.label_text() == "100 MB / 2.0 GB", timeout=10_000)
    lease.release()
    qtbot.waitUntil(lambda: gauge.label_text() == "0 B / 2.0 GB", timeout=10_000)


def test_labels_follow_the_theme(qtbot: QtBot, sb: Bar, icons_theme: IconsTheme) -> None:
    sb.bar.set_selection("int32 · 1,000", 10)
    label = sb.bar.selection_label()
    icons_theme.theme.set_preference("dark")

    def themed() -> bool:
        color = label.palette().color(QPalette.ColorGroup.Active, QPalette.ColorRole.WindowText)
        return color.name() == DARK.secondary_text

    qtbot.waitUntil(themed, timeout=10_000)

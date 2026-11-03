"""Background-task indicator and popup (contract 4.12, 8.2)."""

from __future__ import annotations

import time
from collections.abc import Iterator

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests.ui.conftest import IconsTheme
from tests.ui.test_gauge import (
    focus_in_window,
    grabs_without_and_with_focus,
    popup_warnings,
    ring_pixels,
)
from tinyh5.services.tasks import TaskRegistry
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets import tasks as tasks_module
from tinyh5.ui.widgets.tasks import (
    MAX_POPUP_TASKS,
    TaskIndicator,
    TaskPopup,
    format_elapsed,
    task_count_text,
)

pytestmark = pytest.mark.gui

S = 1_000_000_000


@pytest.fixture
def registry(qapp: object) -> TaskRegistry:
    return TaskRegistry()


@pytest.fixture
def indicator(
    qtbot: QtBot, icons_theme: IconsTheme, registry: TaskRegistry
) -> Iterator[TaskIndicator]:
    host = QWidget()
    qtbot.addWidget(host)
    layout = QHBoxLayout(host)
    layout.setContentsMargins(Space.S1, Space.S1, Space.S1, Space.S1)
    widget = TaskIndicator(registry, icons_theme.icons)
    layout.addWidget(widget)
    layout.addStretch(1)
    host.resize(400, 60)
    host.show()
    yield widget
    popup = widget.popup()
    if popup is not None:
        popup.close()
    host.close()


def test_format_elapsed_and_count_text() -> None:
    assert format_elapsed(-5) == "0 s"
    assert format_elapsed(0) == "0 s"
    assert format_elapsed(45 * S + 999_999_999) == "45 s"
    assert format_elapsed(125 * S) == "2 min 05 s"
    assert format_elapsed(3720 * S) == "1 h 02 min"
    assert format_elapsed(100 * 3600 * S) == "100 h 00 min"
    assert task_count_text(1) == "1 task"
    assert task_count_text(2) == "2 tasks"
    assert task_count_text(1234) == "1,234 tasks"


def test_hidden_until_a_task_is_300_ms_old(
    qtbot: QtBot, indicator: TaskIndicator, registry: TaskRegistry
) -> None:
    assert indicator.isHidden()
    assert indicator.accessibleName() == "Background tasks"
    started = time.monotonic()
    first = registry.add("Counting links in /wide", lambda: None)
    assert indicator.isHidden()  # younger than 300 ms
    assert indicator.task_count() == 0
    qtbot.waitUntil(lambda: not indicator.isHidden(), timeout=10_000)
    assert (time.monotonic() - started) * 1000 >= 295
    assert indicator.text() == "1 task"
    assert indicator.toolTip() == "Background tasks: Counting links in /wide"
    assert indicator.accessibleDescription() == "1 task: Counting links in /wide"

    second = registry.add("Finding c1500000 in /wide", None, show_after_ms=0)
    assert indicator.text() == "2 tasks"
    registry.finish(first)
    assert indicator.text() == "1 task"
    registry.finish(second)
    assert indicator.isHidden()


def test_a_task_that_finishes_quickly_is_never_shown(
    indicator: TaskIndicator, registry: TaskRegistry
) -> None:
    emitted: list[int] = []
    registry.changed.connect(lambda: emitted.append(1))
    task = registry.add("Listing links 1,001-2,000 of /wide", lambda: None)
    registry.finish(task)
    assert indicator.isHidden()
    assert emitted == []


@popup_warnings
def test_popup_cancel_calls_the_cancel_callable(
    qtbot: QtBot, indicator: TaskIndicator, registry: TaskRegistry
) -> None:
    cancelled: list[int] = []
    registry.add("Counting links in /wide", lambda: cancelled.append(1), show_after_ms=0)
    other = registry.add("Finding c1500000 in /wide", None, show_after_ms=0)
    qtbot.mouseClick(indicator, Qt.MouseButton.LeftButton)
    popup = indicator.popup()
    assert isinstance(popup, TaskPopup)
    qtbot.waitUntil(popup.isVisible, timeout=5_000)
    assert [t.label for t in popup.tasks_shown()] == [
        "Counting links in /wide",
        "Finding c1500000 in /wide",
    ]
    buttons = popup.cancel_buttons()
    assert [b.isEnabled() for b in buttons] == [True, False]
    assert buttons[0].accessibleName() == "Cancel Counting links in /wide"
    assert buttons[1].toolTip() == "This task cannot be cancelled."
    assert not popup.empty_visible()

    qtbot.mouseClick(buttons[0], Qt.MouseButton.LeftButton)
    assert cancelled == [1]
    qtbot.waitUntil(lambda: len(popup.tasks_shown()) == 1, timeout=5_000)
    assert indicator.text() == "1 task"
    registry.finish(other)
    assert popup.tasks_shown() == []
    assert popup.empty_visible()
    assert indicator.isHidden()
    qtbot.keyClick(popup, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not popup.isVisible(), timeout=5_000)


@popup_warnings
def test_popup_elapsed_time_refreshes_every_second(
    qtbot: QtBot, indicator: TaskIndicator, registry: TaskRegistry
) -> None:
    registry.add("Counting links in /wide", None, show_after_ms=0)
    indicator.show_popup()
    popup = indicator.popup()
    assert popup is not None
    qtbot.waitUntil(popup.isVisible, timeout=5_000)
    assert popup._timer.isActive()
    assert popup._timer.interval() == tasks_module.ELAPSED_REFRESH_MS == 1_000
    first = popup.elapsed_texts()
    assert first == ["0 s"]
    qtbot.waitUntil(lambda: popup.elapsed_texts() == ["1 s"], timeout=5_000)
    popup.close()
    qtbot.waitUntil(lambda: not popup._timer.isActive(), timeout=5_000)


@popup_warnings
def test_keyboard_opens_the_popup_and_the_list_is_bounded(
    qtbot: QtBot, indicator: TaskIndicator, registry: TaskRegistry
) -> None:
    for i in range(MAX_POPUP_TASKS + 10):
        registry.add(f"Counting links in /g{i}", lambda: None, show_after_ms=0)
    assert indicator.text() == f"{MAX_POPUP_TASKS + 10} tasks"
    assert indicator.toolTip().endswith(", and 55 more")
    focus_in_window(qtbot, indicator)
    qtbot.keyClick(indicator, Qt.Key.Key_Return)
    popup = indicator.popup()
    assert popup is not None
    qtbot.waitUntil(popup.isVisible, timeout=5_000)
    assert len(popup.tasks_shown()) == MAX_POPUP_TASKS
    assert popup._more.text() == "and 10 more"
    popup.close()
    qtbot.waitUntil(lambda: not popup.isVisible(), timeout=5_000)
    qtbot.keyClick(indicator, Qt.Key.Key_Space)
    qtbot.waitUntil(popup.isVisible, timeout=5_000)
    popup.close()


def test_indicator_paints_a_focus_ring(
    qtbot: QtBot, indicator: TaskIndicator, registry: TaskRegistry, icons_theme: IconsTheme
) -> None:
    registry.add("Counting links in /wide", None, show_after_ms=0)
    without, with_focus = grabs_without_and_with_focus(qtbot, indicator)
    assert ring_pixels(without, with_focus, icons_theme.theme.tokens.window) >= 20

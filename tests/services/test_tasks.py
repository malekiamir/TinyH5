"""TaskRegistry (contract 4.12): tasks show only after ``show_after_ms``, finish and cancel
remove them, and ``changed`` fires when the visible list changes."""

from __future__ import annotations

import time

import pytest
from pytestqt.qtbot import QtBot

from tinyh5.services.tasks import TaskRegistry

pytestmark = pytest.mark.gui


class Counter:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> None:
        self.n += 1


def _registry(qtbot: QtBot) -> tuple[TaskRegistry, Counter]:
    registry = TaskRegistry()
    changed = Counter()
    registry.changed.connect(changed)
    return registry, changed


def test_task_is_hidden_until_show_after_ms(qtbot: QtBot) -> None:
    registry, changed = _registry(qtbot)
    t0 = time.monotonic()
    task_id = registry.add("Counting links in /wide", None, show_after_ms=150)
    assert registry.tasks() == []
    assert len(registry) == 1
    assert changed.n == 0
    with qtbot.waitSignal(registry.changed, timeout=10_000):
        pass
    assert time.monotonic() - t0 >= 0.149
    shown = registry.tasks()
    assert [t.task_id for t in shown] == [task_id]
    assert shown[0].label == "Counting links in /wide"
    assert not shown[0].cancellable
    assert shown[0].started_ns <= time.monotonic_ns()
    assert changed.n == 1


def test_quick_task_never_shows(qtbot: QtBot) -> None:
    registry, changed = _registry(qtbot)
    task_id = registry.add("quick", None, show_after_ms=100)
    registry.finish(task_id)
    assert len(registry) == 0
    other = registry.add("slow", None, show_after_ms=150)
    qtbot.waitUntil(lambda: bool(registry.tasks()), timeout=10_000)
    assert changed.n >= 1
    assert [t.task_id for t in registry.tasks()] == [other]


def test_zero_delay_shows_at_once_and_finish_emits(qtbot: QtBot) -> None:
    registry, changed = _registry(qtbot)
    a = registry.add("A", None, show_after_ms=0)
    assert changed.n == 1
    b = registry.add("B", None, show_after_ms=0)
    assert changed.n == 2
    assert [t.label for t in registry.tasks()] == ["A", "B"]
    registry.finish(a)
    assert changed.n == 3
    assert [t.task_id for t in registry.tasks()] == [b]
    registry.finish(a)  # unknown/finished ids are ignored
    registry.finish(12345)
    assert changed.n == 3
    registry.finish(b)
    assert changed.n == 4
    assert registry.tasks() == []


def test_cancel_calls_the_callable_and_removes(qtbot: QtBot) -> None:
    registry, changed = _registry(qtbot)
    cancelled = Counter()
    task_id = registry.add("Listing links", cancelled, show_after_ms=0)
    assert registry.tasks()[0].cancellable
    registry.cancel(task_id)
    assert cancelled.n == 1
    assert registry.tasks() == []
    assert changed.n == 2  # add, cancel
    registry.cancel(task_id)  # already gone
    assert cancelled.n == 1


def test_cancel_hidden_task(qtbot: QtBot) -> None:
    registry, _ = _registry(qtbot)
    cancelled = Counter()
    task_id = registry.add("hidden", cancelled, show_after_ms=10_000)
    registry.cancel(task_id)
    assert cancelled.n == 1
    assert len(registry) == 0


def test_task_without_cancel_cannot_be_cancelled(qtbot: QtBot) -> None:
    registry, _ = _registry(qtbot)
    task_id = registry.add("Counting", None, show_after_ms=0)
    registry.cancel(task_id)
    assert [t.task_id for t in registry.tasks()] == [task_id]


@pytest.mark.allow_logged_errors
def test_failing_cancel_is_logged_and_task_removed(qtbot: QtBot) -> None:
    registry, _ = _registry(qtbot)

    def boom() -> None:
        raise RuntimeError("cancel failed")

    task_id = registry.add("x", boom, show_after_ms=0)
    registry.cancel(task_id)
    assert registry.tasks() == []


def test_several_delays_reveal_in_order(qtbot: QtBot) -> None:
    registry, changed = _registry(qtbot)
    t0 = time.monotonic()
    late = registry.add("late", None, show_after_ms=300)
    early = registry.add("early", None, show_after_ms=60)
    qtbot.waitUntil(lambda: early in {t.task_id for t in registry.tasks()}, timeout=10_000)
    if time.monotonic() - t0 < 0.29:  # unless the machine stalled, "late" is still hidden
        assert late not in {t.task_id for t in registry.tasks()}
    qtbot.waitUntil(lambda: len(registry.tasks()) == 2, timeout=10_000)
    assert time.monotonic() - t0 >= 0.299
    assert {t.task_id for t in registry.tasks()} == {early, late}
    qtbot.waitUntil(lambda: changed.n >= 2, timeout=10_000)
    ids = [registry.add(f"t{i}", None, show_after_ms=0) for i in range(3)]
    assert len({*ids, early, late}) == 5  # ids are unique

"""TaskRegistry (contract 4.12): tasks show only after ``show_after_ms``, finish and cancel
remove them, and ``changed`` fires when the visible list changes; progress (M3 contract 4.2.12)
shows in ``TaskInfo.progress`` with ``changed`` at most every 250 ms."""

from __future__ import annotations

import itertools
import time

import pytest
from PySide6.QtCore import QTimer
from pytestqt.qtbot import QtBot

from tinyh5.services.tasks import PROGRESS_INTERVAL_MS, TaskRegistry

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
    assert changed.n == 0  # it was never listed: no visible change
    other = registry.add("slow", None, show_after_ms=150)
    # Wait for the reveal's signal, not for tasks() to list the task: where time.monotonic ticks
    # in 15.6 ms steps (Windows, Python 3.12) the clock can pass the task's show time a few ms
    # before the reveal timer, which found it not yet due, fires again.
    with qtbot.waitSignal(registry.changed, timeout=10_000):
        pass
    assert changed.n == 1  # the slow task's reveal is the only change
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


# ------------------------------------------------------------------ progress (M3 4.2.12)
class Stamps:
    """``changed`` slot recording when each signal came and the progress it showed, by
    ``time.perf_counter`` (the progress throttle's clock): Python 3.12's ``time.monotonic``
    steps by 15.6 ms on Windows, so its gaps of 250 ms read 234 or 250 (CI run 18)."""

    def __init__(self, registry: TaskRegistry, task_id: int) -> None:
        self.registry = registry
        self.task_id = task_id
        self.items: list[tuple[float, float | None]] = []

    def __call__(self) -> None:
        shown = {t.task_id: t for t in self.registry.tasks()}
        task = shown.get(self.task_id)
        self.items.append((time.perf_counter(), None if task is None else task.progress))


def _progress(registry: TaskRegistry, task_id: int) -> float | None:
    return next(t.progress for t in registry.tasks() if t.task_id == task_id)


def test_progress_defaults_to_unknown(qtbot: QtBot) -> None:
    registry, _ = _registry(qtbot)
    task_id = registry.add("Copying 100,000 cells", None, show_after_ms=0)
    assert _progress(registry, task_id) is None


def test_first_progress_shows_at_once_then_at_most_every_250_ms(qtbot: QtBot) -> None:
    registry = TaskRegistry()
    task_id = registry.add("Copying 100,000 cells", None, show_after_ms=0)
    stamps = Stamps(registry, task_id)
    # The add's own signal was 0 ms ago, so wait until a progress change may show at once.
    qtbot.waitUntil(
        lambda: (
            time.perf_counter_ns() - (registry._last_emit_ns or 0) >= PROGRESS_INTERVAL_MS * 1e6
        ),
        timeout=10_000,
    )
    registry.changed.connect(stamps)
    t0 = time.perf_counter()
    registry.set_progress(task_id, 0.10)
    assert [p for _, p in stamps.items] == [0.10]  # synchronously
    assert _progress(registry, task_id) == 0.10
    for i in range(11, 40):  # a burst: stored, shown by one trailing signal
        registry.set_progress(task_id, i / 100)
    assert len(stamps.items) == 1
    assert _progress(registry, task_id) == 0.39  # TaskInfo follows at once
    qtbot.waitUntil(lambda: len(stamps.items) == 2, timeout=10_000)
    assert stamps.items[1][1] == 0.39  # the last value
    assert stamps.items[1][0] - t0 >= PROGRESS_INTERVAL_MS / 1000 - 0.002
    with qtbot.assertNotEmitted(registry.changed, wait=PROGRESS_INTERVAL_MS + 150):
        pass  # nothing more without a new value


def test_steady_progress_is_throttled(qtbot: QtBot) -> None:
    """A copy reports a slice every 20 ms (contract 3.2): ``changed`` comes at most every
    250 ms, and the final value always shows."""
    registry = TaskRegistry()
    task_id = registry.add("Copying 65,536 cells", None, show_after_ms=0)
    stamps = Stamps(registry, task_id)
    registry.changed.connect(stamps)
    steps = 60
    sent: list[float] = []
    timer = QTimer()
    timer.setInterval(20)

    def tick() -> None:
        value = (len(sent) + 1) / steps
        sent.append(value)
        registry.set_progress(task_id, value)
        if len(sent) == steps:
            timer.stop()

    timer.timeout.connect(tick)
    t0 = time.perf_counter()
    timer.start()
    qtbot.waitUntil(lambda: bool(stamps.items) and stamps.items[-1][1] == 1.0, timeout=20_000)
    elapsed = time.perf_counter() - t0
    times = [t for t, _ in stamps.items]
    gaps = [b - a for a, b in itertools.pairwise(times)]
    assert all(g >= PROGRESS_INTERVAL_MS / 1000 - 0.002 for g in gaps), gaps
    assert len(stamps.items) <= 1 + elapsed / (PROGRESS_INTERVAL_MS / 1000) + 1
    assert len(stamps.items) >= 2  # progress did show while the copy ran
    shown = [p for _, p in stamps.items if p is not None]
    assert len(shown) == len(stamps.items)
    assert shown == sorted(shown)
    assert _progress(registry, task_id) == 1.0


def test_hidden_task_progress_shows_when_revealed(qtbot: QtBot) -> None:
    registry, changed = _registry(qtbot)
    task_id = registry.add("Copying 200,000 cells", None, show_after_ms=150)
    registry.set_progress(task_id, 0.25)
    registry.set_progress(task_id, 0.5)
    assert changed.n == 0  # nothing is listed yet
    assert registry.tasks() == []
    with qtbot.waitSignal(registry.changed, timeout=10_000):
        pass
    assert changed.n == 1
    assert _progress(registry, task_id) == 0.5


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.37, 0.37),
        (0, 0.0),
        (1, 1.0),
        (1.7, 1.0),
        (-0.2, 0.0),
        (float("inf"), 1.0),
        (float("-inf"), 0.0),
        (float("nan"), None),
        (None, None),
    ],
)
def test_progress_is_clamped(qtbot: QtBot, value: float | None, expected: float | None) -> None:
    registry, _ = _registry(qtbot)
    task_id = registry.add("x", None, show_after_ms=0)
    registry.set_progress(task_id, 0.5)
    registry.set_progress(task_id, value)
    got = _progress(registry, task_id)
    assert got == expected
    assert got is None or isinstance(got, float)


def test_unchanged_progress_and_unknown_ids_emit_nothing(qtbot: QtBot) -> None:
    registry, changed = _registry(qtbot)
    task_id = registry.add("x", None, show_after_ms=0)
    qtbot.waitUntil(
        lambda: (
            time.perf_counter_ns() - (registry._last_emit_ns or 0) >= PROGRESS_INTERVAL_MS * 1e6
        ),
        timeout=10_000,
    )
    registry.set_progress(task_id, 0.5)
    assert changed.n == 2
    with qtbot.assertNotEmitted(registry.changed, wait=PROGRESS_INTERVAL_MS + 100):
        registry.set_progress(task_id, 0.5)
        registry.set_progress(12345, 0.9)
        registry.set_progress(task_id + 1, 0.9)
    assert changed.n == 2
    assert [t.task_id for t in registry.tasks()] == [task_id]


def test_finish_drops_a_pending_progress_signal(qtbot: QtBot) -> None:
    registry, changed = _registry(qtbot)
    task_id = registry.add("x", None, show_after_ms=0)
    registry.set_progress(task_id, 0.2)  # 0 ms after the add: waits for the trailing signal
    assert changed.n == 1
    registry.finish(task_id)
    assert changed.n == 2
    assert registry.tasks() == []
    with qtbot.assertNotEmitted(registry.changed, wait=PROGRESS_INTERVAL_MS + 150):
        pass
    registry.set_progress(task_id, 0.9)  # a finished task is unknown
    assert changed.n == 2


def test_progress_of_one_task_does_not_delay_another_tasks_signals(qtbot: QtBot) -> None:
    registry, changed = _registry(qtbot)
    a = registry.add("A", None, show_after_ms=0)
    registry.set_progress(a, 0.5)
    b = registry.add("B", None, show_after_ms=0)  # add, finish and cancel signal at once
    assert changed.n == 2
    registry.finish(b)
    assert changed.n == 3
    assert _progress(registry, a) == 0.5
    assert [(t.task_id, t.progress) for t in registry.tasks()] == [(a, 0.5)]

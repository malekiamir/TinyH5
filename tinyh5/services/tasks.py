"""Background tasks shown in the status bar (UI thread only).

A task is something the user may wait for that runs elsewhere (a worker count, a deep page, a
locate, a copy). Tasks that finish quickly are never shown: :meth:`TaskRegistry.tasks` lists
only tasks older than their ``show_after_ms`` (300 ms by default), and ``changed`` fires when a
task becomes visible, when a visible task ends, and when a task is cancelled.

A task may report how far it got (:meth:`TaskRegistry.set_progress`, M3 contract 4.2.12
[UX24]); ``TaskInfo.progress`` carries it. Progress of a visible task makes ``changed`` fire at
most once every :data:`PROGRESS_INTERVAL_MS` (a copy reports every 20 ms slice): the first
change at once, later ones on a trailing timer, so the last value always shows.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from tinyh5.services.types import TaskInfo

__all__ = ["PROGRESS_INTERVAL_MS", "TaskRegistry"]

log = logging.getLogger(__name__)

#: Shortest interval between two ``changed`` signals caused by progress (contract 4.2.12).
PROGRESS_INTERVAL_MS: Final = 250
_PROGRESS_INTERVAL_NS: Final = PROGRESS_INTERVAL_MS * 1_000_000


@dataclass(slots=True)
class _Task:
    task_id: int
    label: str
    cancel: Callable[[], None] | None
    started_ns: int
    show_at_ns: int
    shown: bool
    progress: float | None = None


def _fraction(value: float | None) -> float | None:
    """``value`` clamped to 0..1; ``None`` (unknown) for ``None`` and NaN."""
    if value is None:
        return None
    fraction = float(value)
    if math.isnan(fraction):
        return None
    return min(1.0, max(0.0, fraction))


class TaskRegistry(QObject):
    """Registry of background tasks. Thread: UI (every method and signal)."""

    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._tasks: dict[int, _Task] = {}
        self._next_id = 1
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._reveal_due)
        #: Trailing ``changed`` for progress that arrived within the interval.
        self._progress_timer = QTimer(self)
        self._progress_timer.setSingleShot(True)
        self._progress_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._progress_timer.timeout.connect(self._progress_due)
        #: ``time.perf_counter_ns()`` of the last ``changed`` (any cause); None before the
        #: first. Not ``monotonic``: Python 3.12's steps by 15.6 ms on Windows, which let a
        #: progress signal come one step early (234 ms apart; CI run 18).
        self._last_emit_ns: int | None = None

    # ------------------------------------------------------------------ API
    def add(
        self, label: str, cancel: Callable[[], None] | None, *, show_after_ms: int = 300
    ) -> int:
        """Register a task; returns its id. ``cancel`` (optional) is called by
        :meth:`cancel`. The task is listed once it is ``show_after_ms`` old."""
        task_id = self._next_id
        self._next_id += 1
        now = time.monotonic_ns()
        delay_ns = max(0, int(show_after_ms)) * 1_000_000
        task = _Task(task_id, label, cancel, now, now + delay_ns, shown=delay_ns == 0)
        self._tasks[task_id] = task
        if task.shown:
            self._emit_changed()
        else:
            self._schedule()
        return task_id

    def set_progress(self, task_id: int, fraction: float | None) -> None:
        """Record how far the task got: ``fraction`` 0..1 (clamped), or ``None`` when unknown
        (NaN reads as unknown). Unknown ids are ignored. A hidden task only stores it (its
        reveal shows it); for a visible one ``changed`` fires at once when the last
        ``changed`` is :data:`PROGRESS_INTERVAL_MS` old, else when it becomes that old."""
        task = self._tasks.get(task_id)
        if task is None:
            return
        value = _fraction(fraction)
        if value == task.progress:
            return
        task.progress = value
        if not (task.shown or task.show_at_ns <= time.monotonic_ns()):
            return
        if self._progress_timer.isActive():
            return  # the trailing signal shows this value too
        now = time.perf_counter_ns()
        last = self._last_emit_ns
        if last is None or now - last >= _PROGRESS_INTERVAL_NS:
            self._emit_changed()
            return
        wait_ms = -(-(last + _PROGRESS_INTERVAL_NS - now) // 1_000_000)
        self._progress_timer.start(max(1, int(wait_ms)))

    def finish(self, task_id: int) -> None:
        """The task ended (done, failed or cancelled elsewhere). Unknown ids are ignored."""
        task = self._tasks.pop(task_id, None)
        if task is None:
            return
        visible = task.shown or task.show_at_ns <= time.monotonic_ns()
        self._schedule()
        if visible:
            self._emit_changed()

    def cancel(self, task_id: int) -> None:
        """Call the task's cancel callable and remove the task. A task without one cannot be
        cancelled and stays listed."""
        task = self._tasks.get(task_id)
        if task is None or task.cancel is None:
            return
        del self._tasks[task_id]
        try:
            task.cancel()
        except Exception:
            log.exception("cancelling task %r failed", task.label)
        self._schedule()
        self._emit_changed()

    def tasks(self) -> list[TaskInfo]:
        """Tasks old enough to show, oldest first."""
        now = time.monotonic_ns()
        return [
            TaskInfo(t.task_id, t.label, t.started_ns, t.cancel is not None, t.progress)
            for t in self._tasks.values()
            if t.shown or t.show_at_ns <= now
        ]

    def __len__(self) -> int:
        """All registered tasks, shown or not."""
        return len(self._tasks)

    # ------------------------------------------------------------------ internals
    def _emit_changed(self) -> None:
        """Emit ``changed``; it shows every progress recorded so far, so a pending trailing
        progress signal is dropped."""
        self._progress_timer.stop()
        self._last_emit_ns = time.perf_counter_ns()
        self.changed.emit()

    def _progress_due(self) -> None:
        try:
            self._emit_changed()
        except Exception:
            log.exception("reporting task progress failed")

    def _schedule(self) -> None:
        pending = [t.show_at_ns for t in self._tasks.values() if not t.shown]
        if not pending:
            self._timer.stop()
            return
        wait_ms = max(0, -(-(min(pending) - time.monotonic_ns()) // 1_000_000))
        self._timer.start(int(wait_ms))

    def _reveal_due(self) -> None:
        try:
            now = time.monotonic_ns()
            revealed = False
            for task in self._tasks.values():
                if not task.shown and task.show_at_ns <= now:
                    task.shown = True
                    revealed = True
            self._schedule()
            if revealed:
                self._emit_changed()
        except Exception:
            log.exception("revealing background tasks failed")

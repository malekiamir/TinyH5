"""Background tasks shown in the status bar (UI thread only).

A task is something the user may wait for that runs elsewhere (a worker count, a deep page, a
locate). Tasks that finish quickly are never shown: :meth:`TaskRegistry.tasks` lists only
tasks older than their ``show_after_ms`` (300 ms by default), and ``changed`` fires when a
task becomes visible, when a visible task ends, and when a task is cancelled.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from tinyh5.services.types import TaskInfo

__all__ = ["TaskRegistry"]

log = logging.getLogger(__name__)


@dataclass(slots=True)
class _Task:
    task_id: int
    label: str
    cancel: Callable[[], None] | None
    started_ns: int
    show_at_ns: int
    shown: bool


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
            self.changed.emit()
        else:
            self._schedule()
        return task_id

    def finish(self, task_id: int) -> None:
        """The task ended (done, failed or cancelled elsewhere). Unknown ids are ignored."""
        task = self._tasks.pop(task_id, None)
        if task is None:
            return
        visible = task.shown or task.show_at_ns <= time.monotonic_ns()
        self._schedule()
        if visible:
            self.changed.emit()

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
        self.changed.emit()

    def tasks(self) -> list[TaskInfo]:
        """Tasks old enough to show, oldest first."""
        now = time.monotonic_ns()
        return [
            TaskInfo(t.task_id, t.label, t.started_ns, t.cancel is not None)
            for t in self._tasks.values()
            if t.shown or t.show_at_ns <= now
        ]

    def __len__(self) -> int:
        """All registered tasks, shown or not."""
        return len(self._tasks)

    # ------------------------------------------------------------------ internals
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
                self.changed.emit()
        except Exception:
            log.exception("revealing background tasks failed")

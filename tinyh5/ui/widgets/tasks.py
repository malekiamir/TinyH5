"""Background-task indicator for the status bar and its popup list (UI thread only).

``TaskIndicator`` is hidden while :meth:`TaskRegistry.tasks` is empty (the registry lists a
task only once it is ``show_after_ms`` old, 300 ms by default, so quick work never flashes it)
and otherwise shows the ``activity`` icon and "1 task" / "2 tasks". Click, Enter, Return or Space
opens :class:`TaskPopup`: per task its label, the elapsed time (refreshed every second while the
popup is open) and a Cancel button that calls :meth:`TaskRegistry.cancel`. The indicator is
an auto-raise tool button, which draws no panel, so it paints its 2 px focus ring itself.

M3 (contract 4.5.5, 4.6 [UX24]): a task that reports progress (``TaskInfo.progress``) shows
:func:`task_text`, ``"Copying 100,000 cells · 37%"``, in the popup, the indicator's tooltip and
its accessible description. Progress arrives up to four times a second, so a ``changed`` that
keeps the same tasks updates the popup's rows in place instead of rebuilding them (a rebuild
would delete the Cancel button a keyboard user has focused). The grid's long reads
("Reading … ; other panels wait until it finishes", 4.6) cannot be stopped inside HDF5: their
button reads :data:`DISCARD_RESULT` (it drops the result when it arrives), not "Cancel".
"""

from __future__ import annotations

import logging
import time
from typing import Final

import shiboken6
from PySide6.QtCore import QPoint, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QGuiApplication,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QScreen,
)
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.services.tasks import TaskRegistry
from tinyh5.services.types import TaskInfo
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import ui_numeric_font
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.tokens import Space, Type
from tinyh5.ui.widgets.states import scaled_font

__all__ = [
    "DISCARD_RESULT",
    "ELAPSED_REFRESH_MS",
    "LONG_READ_SUFFIX",
    "MAX_POPUP_TASKS",
    "TaskIndicator",
    "TaskPopup",
    "cancel_text",
    "format_elapsed",
    "place_above",
    "task_count_text",
    "task_text",
]

log = logging.getLogger(__name__)

#: The popup's elapsed times refresh this often while it is open.
ELAPSED_REFRESH_MS: Final = 1_000
#: Rows the popup lists (the rest is summarised as "and N more").
MAX_POPUP_TASKS: Final = 50
#: Labels longer than this are elided in the middle (the tooltip has the full text).
_LABEL_MAX_PX: Final = 360


def format_elapsed(ns: int) -> str:
    """``"0 s"``, ``"45 s"``, ``"2 min 05 s"``, ``"1 h 02 min"`` for an elapsed time in ns."""
    seconds = max(0, int(ns // 1_000_000_000))
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {seconds:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours:,} h {minutes:02d} min"


def task_count_text(n: int) -> str:
    return f"{n:,} task" if n == 1 else f"{n:,} tasks"


#: The button of a task whose work cannot be stopped, only its result dropped (4.6).
DISCARD_RESULT: Final = "Discard Result"
#: How the grid's long-read task labels end (contract 4.6: "Reading {name}: decoding one
#: {size} chunk; other panels wait until it finishes"): their button is :data:`DISCARD_RESULT`.
LONG_READ_SUFFIX: Final = "; other panels wait until it finishes"


def task_text(task: TaskInfo) -> str:
    """The task's label, with ``" · 37%"`` (``round(100 × progress)``) when it reports
    progress: ``"Copying 100,000 cells · 37%"``."""
    if task.progress is None:
        return task.label
    return f"{task.label} · {round(100 * task.progress)}%"


def cancel_text(task: TaskInfo) -> str:
    """The text of the task's button: :data:`DISCARD_RESULT` for a long read (a running
    ``H5Dread`` cannot be stopped; the button drops its result), else "Cancel"."""
    return DISCARD_RESULT if task.label.endswith(LONG_READ_SUFFIX) else "Cancel"


def place_above(popup: QWidget, anchor: QWidget) -> None:
    """Move ``popup`` so it opens above ``anchor``, right-aligned with it (the status bar sits
    at the bottom of the window), kept inside the anchor's screen; below it when there is no
    room above."""
    size = popup.sizeHint().expandedTo(popup.size())
    top_left = anchor.mapToGlobal(QPoint(anchor.width() - size.width(), -size.height()))
    screen: QScreen | None = anchor.screen()
    if screen is None:
        screen = QGuiApplication.primaryScreen()
    if screen is not None:
        area = screen.availableGeometry()
        x = min(max(top_left.x(), area.left()), max(area.left(), area.right() - size.width()))
        y = top_left.y()
        if y < area.top():
            y = anchor.mapToGlobal(QPoint(0, anchor.height())).y()
        top_left = QPoint(x, y)
    popup.move(top_left)


def _paint_focus_ring(widget: QWidget, color: str) -> None:
    painter = QPainter(widget)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = painter.pen()
        pen.setColor(QColor(color))
        pen.setWidthF(Space.FOCUS_WIDTH)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        half = Space.FOCUS_WIDTH / 2
        rect = widget.rect().toRectF().adjusted(half, half, -half, -half)
        painter.drawRoundedRect(rect, Space.RADIUS, Space.RADIUS)
    finally:
        painter.end()


class TaskIndicator(QToolButton):
    """``activity`` icon + "N tasks"; hidden when no task is listed. Thread: UI."""

    def __init__(
        self, registry: TaskRegistry, icons: IconSet, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._registry = registry
        self._icons = icons
        self._popup: TaskPopup | None = None
        self._count = 0
        self.setObjectName("taskIndicator")
        self.setAccessibleName("Background tasks")
        self.setIcon(icons.icon("activity"))
        self.setIconSize(QSize(Space.ICON, Space.ICON))
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setAutoRaise(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFont(scaled_font(ui_numeric_font(), Type.SMALL_DELTA))
        self.clicked.connect(self.show_popup)
        registry.changed.connect(self._refresh)
        self._refresh()

    # ------------------------------------------------------------------ API
    def task_count(self) -> int:
        """Tasks listed now (the indicator is hidden at 0)."""
        return self._count

    def show_popup(self) -> None:
        """Open the task list above the indicator (``view.tasks`` also calls this)."""
        try:
            if self._popup is None or not shiboken6.isValid(self._popup):
                self._popup = TaskPopup(self._registry, self)
            self._popup.open_at(self)
        except Exception:
            log.exception("opening the task list failed")

    def popup(self) -> TaskPopup | None:
        if self._popup is not None and not shiboken6.isValid(self._popup):
            self._popup = None
        return self._popup

    # ------------------------------------------------------------------ internals
    def _refresh(self) -> None:
        try:
            tasks = self._registry.tasks()
            self._count = len(tasks)
            text = task_count_text(self._count)
            self.setText(text)
            names = ", ".join(task_text(t) for t in tasks[:5])
            if len(tasks) > 5:
                names += f", and {len(tasks) - 5:,} more"
            self.setToolTip(f"Background tasks: {names}" if tasks else "No background tasks")
            self.setAccessibleDescription(f"{text}: {names}" if tasks else "No background tasks")
            self.setVisible(self._count > 0)
        except Exception:
            log.exception("updating the background-task indicator failed")

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                event.accept()
                self.show_popup()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)  # Space clicks, as on every button

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            super().paintEvent(event)
            if self.hasFocus():
                _paint_focus_ring(self, self._icons.tokens.focus_ring)
        except Exception:
            log_override_error(self, "paintEvent")


class TaskPopup(QFrame):
    """``Qt.Popup`` list of the visible tasks: label, elapsed time (1 s refresh), Cancel.
    Escape closes it. Thread: UI."""

    def __init__(self, registry: TaskRegistry, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self._registry = registry
        self.setObjectName("taskPopup")
        self.setAccessibleName("Background tasks")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._numeric = ui_numeric_font()
        self._title = QLabel("Background tasks", self)
        self._title.setTextFormat(Qt.TextFormat.PlainText)
        self._empty = QLabel("No background tasks.", self)
        self._empty.setTextFormat(Qt.TextFormat.PlainText)
        self._more = QLabel(self)
        self._more.setTextFormat(Qt.TextFormat.PlainText)
        self._rows = QWidget(self)
        self._grid = QGridLayout(self._rows)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(Space.S1)
        self._grid.setVerticalSpacing(Space.HALF)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S1, Space.S1, Space.S1, Space.S1)
        layout.setSpacing(Space.S1)
        layout.addWidget(self._title)
        layout.addWidget(self._rows)
        layout.addWidget(self._empty)
        layout.addWidget(self._more)
        #: (task, name label, elapsed label, cancel button) per row, in display order
        self._row_widgets: list[tuple[TaskInfo, QLabel, QLabel, QPushButton]] = []
        self._timer = QTimer(self)
        self._timer.setInterval(ELAPSED_REFRESH_MS)
        self._timer.timeout.connect(self._tick)
        registry.changed.connect(self._on_changed)
        self.rebuild()

    # ------------------------------------------------------------------ API
    def rebuild(self) -> None:
        """Rebuild the rows from ``registry.tasks()``."""
        for _task, name, elapsed, button in self._row_widgets:
            for widget in (name, elapsed, button):
                self._grid.removeWidget(widget)
                widget.hide()
                widget.deleteLater()
        self._row_widgets = []
        tasks = self._registry.tasks()
        shown = tasks[:MAX_POPUP_TASKS]
        now = time.monotonic_ns()
        for row, task in enumerate(shown):
            name = QLabel(self._rows)
            name.setTextFormat(Qt.TextFormat.PlainText)
            self._show_name(name, task)
            elapsed = QLabel(format_elapsed(now - task.started_ns), self._rows)
            elapsed.setFont(self._numeric)
            elapsed.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            elapsed.setAccessibleName(f"Elapsed time of {task.label}")
            action = cancel_text(task)
            button = QPushButton(action, self._rows)
            button.setAccessibleName(f"{action} {task.label}")
            if task.cancellable:
                if action == DISCARD_RESULT:
                    button.setToolTip(
                        "Drop the result when it arrives. The read already running cannot be "
                        "stopped."
                    )
                else:
                    button.setToolTip(f"Cancel {task.label}")
                button.clicked.connect(
                    lambda _checked=False, task_id=task.task_id: self._cancel(task_id)
                )
            else:
                button.setEnabled(False)
                button.setToolTip("This task cannot be cancelled.")
            self._grid.addWidget(name, row, 0)
            self._grid.addWidget(elapsed, row, 1)
            self._grid.addWidget(button, row, 2)
            self._row_widgets.append((task, name, elapsed, button))
        self._rows.setVisible(bool(shown))
        self._empty.setVisible(not tasks)
        rest = len(tasks) - len(shown)
        self._more.setText(f"and {rest:,} more" if rest > 0 else "")
        self._more.setVisible(rest > 0)
        self.adjustSize()

    def update_rows(self) -> bool:
        """Show the registry's tasks in the existing rows when they are the same tasks in the
        same order (only progress changed): texts change in place, buttons and focus stay.
        Returns False, changing nothing, when the rows must be rebuilt."""
        tasks = self._registry.tasks()
        shown = tasks[:MAX_POPUP_TASKS]
        if len(shown) != len(self._row_widgets) or any(
            new.task_id != old.task_id
            for new, (old, *_widgets) in zip(shown, self._row_widgets, strict=True)
        ):
            return False
        rest = len(tasks) - len(shown)
        if (rest > 0) != (not self._more.isHidden()):
            return False
        rows: list[tuple[TaskInfo, QLabel, QLabel, QPushButton]] = []
        for task, (_old, name, elapsed, button) in zip(shown, self._row_widgets, strict=True):
            self._show_name(name, task)
            rows.append((task, name, elapsed, button))
        self._row_widgets = rows
        self._more.setText(f"and {rest:,} more" if rest > 0 else "")
        return True

    def names_shown(self) -> list[str]:
        """The full text of each row's name (:func:`task_text`; the label may be elided)."""
        return [name.toolTip() for _task, name, _elapsed, _button in self._row_widgets]

    def tasks_shown(self) -> list[TaskInfo]:
        return [task for task, *_ in self._row_widgets]

    def cancel_buttons(self) -> list[QPushButton]:
        return [button for *_, button in self._row_widgets]

    def elapsed_texts(self) -> list[str]:
        return [elapsed.text() for _task, _name, elapsed, _button in self._row_widgets]

    def empty_visible(self) -> bool:
        return not self._empty.isHidden()

    def open_at(self, anchor: QWidget) -> None:
        """Show above ``anchor`` (the status bar sits at the bottom), kept on its screen."""
        self.rebuild()
        self.adjustSize()
        place_above(self, anchor)
        self.show()
        buttons = [b for b in self.cancel_buttons() if b.isEnabled()]
        if buttons:
            buttons[0].setFocus(Qt.FocusReason.PopupFocusReason)

    # ------------------------------------------------------------------ Qt overrides
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._timer.stop()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() == Qt.Key.Key_Escape:
                event.accept()
                self.close()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)

    # ------------------------------------------------------------------ internals
    def _show_name(self, name: QLabel, task: TaskInfo) -> None:
        text = task_text(task)
        fm = QFontMetrics(name.font())
        name.setText(fm.elidedText(text, Qt.TextElideMode.ElideMiddle, _LABEL_MAX_PX))
        name.setToolTip(text)
        name.setAccessibleName(text)

    def _cancel(self, task_id: int) -> None:
        try:
            self._registry.cancel(task_id)
        except Exception:
            log.exception("cancelling task %d failed", task_id)

    def _on_changed(self) -> None:
        try:
            if self.isVisible() and not self.update_rows():
                self.rebuild()
        except Exception:
            log.exception("updating the task list failed")

    def _tick(self) -> None:
        try:
            now = time.monotonic_ns()
            for task, _name, elapsed, _button in self._row_widgets:
                elapsed.setText(format_elapsed(now - task.started_ns))
        except Exception:
            log.exception("refreshing task times failed")

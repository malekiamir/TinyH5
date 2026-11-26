"""Main window status bar (UI thread only).

Left to right: the message / notice area (stretch), the selected object's summary (badge),
the selected file's size, the background-task indicator and the memory gauge [4.12]. The gauge
receives snapshots only through ``BudgetBridge.changed`` [Q15].

Notices: :meth:`MainStatusBar.show_notice` shows an info or warning notice with an optional
action button. A *transient* notice disappears after ``NOTICE_TIMEOUT_MS``; a *persistent* one
(the "Background work stopped." notice with the Restart Background Worker button while the
worker is unavailable, 3.5) stays until :meth:`clear_notice` or another persistent notice
replaces it. A transient notice shown over a persistent one hides it only until it expires.
While a notice is shown it keeps the message area: a hover status tip (``QMainWindow`` shows
one with ``showMessage``, which hides the status bar's normal widgets) is dropped, whichever
of the two arrives first; with no notice shown the tips show as usual (4.16).
Warning notices are drawn on ``warning_bg`` with the ``warning`` icon (5.42:1 light /
6.25:1 dark), info notices with the ``accent_fg`` info icon on the window colour; the icon
shapes differ, so colour is never the only cue.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Final, Literal

import shiboken6
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QColor, QPainter, QPaintEvent, QPalette
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QStatusBar, QWidget

from tinyh5.core.util import fmt_bytes
from tinyh5.services.budget_bridge import BudgetBridge
from tinyh5.services.describe import display_text
from tinyh5.services.tasks import TaskRegistry
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import ui_font, ui_numeric_font
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Palette, Space, Type
from tinyh5.ui.widgets.gauge import MemoryGauge
from tinyh5.ui.widgets.states import IconLabel, scaled_font
from tinyh5.ui.widgets.tasks import TaskIndicator

__all__ = ["NOTICE_TIMEOUT_MS", "WORKER_NOTICE", "MainStatusBar", "NoticeSeverity"]

log = logging.getLogger(__name__)

#: A transient notice disappears after this long (read at call time, so tests can patch it).
NOTICE_TIMEOUT_MS: Final = 10_000
#: Text of the persistent notice while the background worker is unavailable (3.5).
WORKER_NOTICE: Final = "Background work stopped."
#: Longest badge text shown in the selection summary (the tooltip has all of it).
_BADGE_MAX_PX: Final = 320

NoticeSeverity = Literal["info", "warning"]


@dataclass(frozen=True, slots=True)
class _Notice:
    text: str
    severity: NoticeSeverity
    action: QAction | None


class _TokenLabel(QLabel):
    """A plain-text label whose text colour is a theme token (re-read on theme changes)."""

    def __init__(self, theme: ThemeManager, role: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._role = role
        self._themed: Palette | None = None
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.retheme()

    def retheme(self) -> None:
        tokens = self._theme.tokens
        if self._themed is tokens:
            return
        self._themed = tokens
        pal = QPalette(self.palette())
        color = QColor(getattr(tokens, self._role))
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            pal.setColor(group, QPalette.ColorRole.WindowText, color)
        self.setPalette(pal)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            if self._themed is not self._theme.tokens:
                self.retheme()
        except Exception:
            log_override_error(self, "paintEvent")
        super().paintEvent(event)


class _NoticeArea(QFrame):
    """Icon + message + optional action button; ``warning_bg`` fill for warnings."""

    def __init__(self, theme: ThemeManager, icons: IconSet, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._severity: NoticeSeverity = "info"
        self._action: QAction | None = None
        self.setObjectName("statusNotice")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._icon = IconLabel(icons, "info", "accent_fg", Space.ICON, self)
        self._label = _TokenLabel(theme, "text", self)
        self._label.setAccessibleName("Status message")
        self._button = QPushButton(self)
        self._button.setObjectName("statusNoticeAction")
        self._button.clicked.connect(self._trigger)
        self._button.hide()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(Space.S1, 0, Space.HALF, 0)
        layout.setSpacing(Space.S1)
        layout.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._label, 1)
        layout.addWidget(self._button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.hide()

    def show_notice(self, notice: _Notice | None) -> None:
        self._set_action(notice.action if notice is not None else None)
        if notice is None:
            self._label.clear()
            self.hide()
            return
        self._severity = notice.severity
        if notice.severity == "warning":
            self._icon.set_icon("warning", "warning")
        else:
            self._icon.set_icon("info", "accent_fg")
        self._label.setText(notice.text)
        word = "Warning" if notice.severity == "warning" else "Information"
        self.setAccessibleName(f"{word}: {notice.text}")
        self.show()
        self.update()

    def text(self) -> str:
        return self._label.text()

    def severity(self) -> NoticeSeverity:
        return self._severity

    def button(self) -> QPushButton:
        return self._button

    def fill_color(self) -> str | None:
        """The notice's background fill now (``None``: no fill, the status bar shows)."""
        if self.isHidden() or self._severity != "warning":
            return None
        return self._theme.tokens.warning_bg

    def _set_action(self, action: QAction | None) -> None:
        old = self._action
        if old is action:
            self._sync()
            return
        if old is not None and shiboken6.isValid(old):
            with contextlib.suppress(RuntimeError, TypeError):
                old.changed.disconnect(self._sync)
        self._action = action
        if action is not None:
            action.changed.connect(self._sync)
        self._sync()

    def _sync(self) -> None:
        try:
            action = self._action
            if action is None or not shiboken6.isValid(action):
                self._action = None
                self._button.hide()
                return
            text = action.text().replace("&&", "\0").replace("&", "").replace("\0", "&")
            self._button.setText(text)
            self._button.setAccessibleName(text)
            self._button.setToolTip(action.toolTip())
            self._button.setEnabled(action.isEnabled())
            self._button.setVisible(action.isVisible())
        except Exception:
            log.exception("updating the status notice button failed")

    def _trigger(self) -> None:
        try:
            action = self._action
            if action is not None and shiboken6.isValid(action) and action.isEnabled():
                action.trigger()
        except Exception:
            log.exception("running the status notice action failed")

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            fill = self.fill_color()
            if fill is not None:
                painter = QPainter(self)
                try:
                    painter.fillRect(self.rect(), QColor(fill))
                finally:
                    painter.end()
        except Exception:
            log_override_error(self, "paintEvent")
        super().paintEvent(event)


class MainStatusBar(QStatusBar):
    """The status bar of the main window. Thread: UI."""

    def __init__(
        self,
        bridge: BudgetBridge,
        tasks: TaskRegistry,
        theme: ThemeManager,
        icons: IconSet,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("statusBar")
        self._theme = theme
        small = scaled_font(ui_font(), Type.SMALL_DELTA)
        self.setFont(small)
        self._notice = _NoticeArea(theme, icons, self)
        self._selection = _TokenLabel(theme, "secondary_text", self)
        self._selection.setObjectName("statusSelection")
        self._selection.setAccessibleName("Selected object")
        self._file_size = _TokenLabel(theme, "secondary_text", self)
        self._file_size.setObjectName("statusFileSize")
        self._file_size.setAccessibleName("Size of the selected file")
        self._file_size.setFont(scaled_font(ui_numeric_font(), Type.SMALL_DELTA))
        self._tasks = TaskIndicator(tasks, icons, self)
        self._gauge = MemoryGauge(theme, icons, self)
        self.addWidget(self._notice, 1)
        self.addPermanentWidget(self._selection)
        self.addPermanentWidget(self._file_size)
        self.addPermanentWidget(self._tasks)
        self.addPermanentWidget(self._gauge)
        self._selection.hide()
        self._file_size.hide()
        self._persistent: _Notice | None = None
        self._transient: _Notice | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._transient_expired)
        self.messageChanged.connect(self._on_message_changed)
        bridge.changed.connect(self._gauge.set_snapshot)
        self._gauge.set_snapshot(bridge.latest())
        theme.changed.connect(self._on_theme)

    # ------------------------------------------------------------------ API
    def set_selection(self, badge: str | None, file_size: int | None) -> None:
        """Summary of the selected object (its badge) and the size of its file; ``None``
        hides the part."""
        if badge:
            text = display_text(badge)
            fm = self._selection.fontMetrics()
            self._selection.setText(fm.elidedText(text, Qt.TextElideMode.ElideRight, _BADGE_MAX_PX))
            self._selection.setToolTip(text)
            self._selection.setAccessibleDescription(text)
            self._selection.show()
        else:
            self._selection.clear()
            self._selection.setToolTip("")
            self._selection.hide()
        if file_size is not None and file_size >= 0:
            text = fmt_bytes(file_size)
            self._file_size.setText(text)
            self._file_size.setToolTip(f"File size: {file_size:,} bytes")
            self._file_size.setAccessibleDescription(text)
            self._file_size.show()
        else:
            self._file_size.clear()
            self._file_size.hide()

    def show_notice(
        self,
        text: str,
        *,
        severity: Literal["info", "warning"] = "info",
        action: QAction | None = None,
        persistent: bool = False,
    ) -> None:
        """Show a notice (see the module docstring for transient vs persistent)."""
        if severity not in ("info", "warning"):
            raise ValueError(f"severity must be 'info' or 'warning', not {severity!r}")
        notice = _Notice(display_text(text), severity, action)
        if persistent:
            self._persistent = notice
            self._transient = None
            self._timer.stop()
        else:
            self._transient = notice
            self._timer.start(max(0, int(NOTICE_TIMEOUT_MS)))
        self._refresh()

    def clear_notice(self) -> None:
        """Remove every notice (persistent and transient)."""
        self._persistent = None
        self._transient = None
        self._timer.stop()
        self._refresh()

    # accessors (MainWindow wiring and tests)
    def gauge(self) -> MemoryGauge:
        return self._gauge

    def task_indicator(self) -> TaskIndicator:
        return self._tasks

    def notice_text(self) -> str | None:
        """The notice shown now, or ``None``."""
        return None if self._notice.isHidden() else self._notice.text()

    def notice_severity(self) -> NoticeSeverity | None:
        return None if self._notice.isHidden() else self._notice.severity()

    def notice_button(self) -> QPushButton | None:
        """The notice's action button while it is shown."""
        button = self._notice.button()
        return None if self._notice.isHidden() or button.isHidden() else button

    def notice_widget(self) -> _NoticeArea:
        return self._notice

    def selection_label(self) -> QLabel:
        return self._selection

    def file_size_label(self) -> QLabel:
        return self._file_size

    def selection_text(self) -> str:
        return self._selection.text()

    def file_size_text(self) -> str:
        return self._file_size.text()

    # ------------------------------------------------------------------ internals
    def _refresh(self) -> None:
        notice = self._transient or self._persistent
        if notice is not None and self.currentMessage():
            self.clearMessage()  # the notice takes the message area from a hover tip
        self._notice.show_notice(notice)

    def _on_message_changed(self, message: str) -> None:
        """A hover status tip arrived (``showMessage`` hid the notice area): while a notice
        is shown the tip is dropped, and clearing it shows the notice area again."""
        try:
            if message and (self._transient or self._persistent) is not None:
                self.clearMessage()
        except Exception:
            log.exception("keeping a status notice over a status tip failed")

    def _transient_expired(self) -> None:
        try:
            self._transient = None
            self._refresh()
        except Exception:
            log.exception("expiring a status notice failed")

    def _on_theme(self, _tokens: object) -> None:
        try:
            for label in (self._selection, self._file_size):
                label.retheme()
            self._notice.update()
            self._gauge.update()
        except Exception:
            log.exception("re-theming the status bar failed")

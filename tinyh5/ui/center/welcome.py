"""The welcome page shown while no file is open (contract 4.8).

A centred column at most 560 px wide with a ``Space.S6`` vertical rhythm: the title "TinyH5",
the subtitle, a primary "Open File..." button (accent fill; the tooltip shows its shortcut) and
"Open Sample File", a drop target (dashed ``control_border`` outline, ``inbox`` icon; accent
outline and ``accent_fg`` text while a drag is over the window), and the recent files.

Recent entries show the file name and, in ``secondary_text``, its folder elided in the middle.
An entry the stat probe found missing (``exists=False``) is drawn in ``disabled_text`` with a
"Missing" tag and a Remove button; ``exists=None`` (not answered yet) is shown normally. Each
entry is focusable: Return or a click opens it, Delete or Backspace removes it, Up/Down move
between entries; the Remove button is always shown on missing entries and on the others while
the entry is hovered or focused. An empty list reads "Files you open appear here.".

When the last session crashed (``set_last_crash``), a warning banner "TinyH5 closed
unexpectedly last time." offers "Show Log" (``showLogsRequested``) and "Dismiss". UI thread.
"""

from __future__ import annotations

import ntpath
import os
from collections.abc import Sequence
from typing import Final

from PySide6.QtCore import QEvent, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QEnterEvent,
    QFocusEvent,
    QFont,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.services.describe import display_text
from tinyh5.services.recent import RecentEntry
from tinyh5.ui.errors import guarded
from tinyh5.ui.inspector.overview import TokenLabel, paint_focus_ring
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space, Type
from tinyh5.ui.widgets.banner import Banner
from tinyh5.ui.widgets.states import IconLabel, scaled_font

__all__ = [
    "CONTENT_MAX_WIDTH",
    "CRASH_MESSAGE",
    "DROP_TEXT",
    "EMPTY_RECENT",
    "SUBTITLE",
    "DropTarget",
    "PrimaryButton",
    "RecentRow",
    "WelcomePage",
]

CONTENT_MAX_WIDTH: Final = 560
SUBTITLE: Final = "Open any HDF5 file, browse it and inspect it."
DROP_TEXT: Final = "Drop HDF5 files here"
EMPTY_RECENT: Final = "Files you open appear here."
CRASH_MESSAGE: Final = "TinyH5 closed unexpectedly last time."
#: Title size: ``Type.TITLE_DELTA`` plus 6 pt.
TITLE_EXTRA_PT: Final = 6.0
_DROP_HEIGHT: Final = 4 * Space.S4


def _split(path: str) -> tuple[str, str]:
    """(file name, folder) of a path written with ``/`` or ``\\``."""
    module = ntpath if "\\" in path and "/" not in path else os.path
    return module.basename(path) or path, module.dirname(path)


class PrimaryButton(QPushButton):
    """The accent-filled default action. The fill is inset 3 px, so the 2 px keyboard focus
    ring sits outside it on the window colour (visible in both themes; an accent ring on the
    accent fill would not be)."""

    INSET: Final = Space.FOCUS_WIDTH + 1

    def __init__(self, text: str, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._theme = theme
        font = QFont(self.font())
        font.setBold(True)
        self.setFont(font)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:  # noqa: N802
        try:
            fm = self.fontMetrics()
            width = fm.horizontalAdvance(self.text()) + 2 * (Space.S2 + self.INSET)
            return QSize(width, Space.CONTROL + 2 * (Space.HALF + self.INSET))
        except Exception:
            log_override_error(self, "sizeHint")
            return QSize(120, 40)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            tokens = self._theme.tokens
            painter = QPainter(self)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                inset = self.INSET
                fill = self.rect().adjusted(inset, inset, -inset, -inset)
                color = QColor(tokens.accent if self.isEnabled() else tokens.border)
                if self.isDown():
                    color = color.darker(115)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawRoundedRect(QRectF(fill), Space.RADIUS, Space.RADIUS)
                painter.setPen(QColor(tokens.accent_text if self.isEnabled() else tokens.text))
                painter.setFont(self.font())
                painter.drawText(fill, int(Qt.AlignmentFlag.AlignCenter), self.text())
                if self.hasFocus():
                    pen = QPen(QColor(tokens.focus_ring), Space.FOCUS_WIDTH)
                    painter.setPen(pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    half = Space.FOCUS_WIDTH / 2
                    ring = self.rect().toRectF().adjusted(half, half, -half, -half)
                    painter.drawRoundedRect(ring, Space.RADIUS + 1, Space.RADIUS + 1)
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")


class DropTarget(QWidget):
    """Dashed drop area; ``set_active(True)`` while a drag is over the window."""

    def __init__(self, theme: ThemeManager, icons: IconSet, parent: QWidget | None = None):
        super().__init__(parent)
        self._theme = theme
        self._active = False
        self.icon = IconLabel(icons, "inbox", "icon", Space.ICON_LARGE, self)
        self.label = TokenLabel(DROP_TEXT, theme, role="secondary_text", parent=self)
        self.label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S2, Space.S2, Space.S2, Space.S2)
        layout.setSpacing(Space.S1)
        layout.addStretch(1)
        layout.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.label)
        layout.addStretch(1)
        self.setFixedHeight(_DROP_HEIGHT)
        self.setAccessibleName("Drop target")
        self.setAccessibleDescription(DROP_TEXT)

    def active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        if active == self._active:
            return
        self._active = active
        self.label.set_role("accent_fg" if active else "secondary_text")
        self.icon.set_icon("inbox", "accent_fg" if active else "icon")
        self.update()

    def border_color(self) -> str:
        tokens = self._theme.tokens
        return tokens.accent if self._active else tokens.control_border

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            painter = QPainter(self)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                pen = QPen(QColor(self.border_color()), 1.0)
                pen.setStyle(Qt.PenStyle.SolidLine if self._active else Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                rect = self.rect().toRectF().adjusted(0.5, 0.5, -0.5, -0.5)
                painter.drawRoundedRect(rect, Space.RADIUS, Space.RADIUS)
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")


class _ElidedLabel(QWidget):
    """One line of text elided in the middle to the widget's width (a folder)."""

    def __init__(self, text: str, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self.full = text
        self.role = "secondary_text"
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(self.fontMetrics().height())

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.fontMetrics().horizontalAdvance(self.full), self.fontMetrics().height())

    def shown(self) -> str:
        return self.fontMetrics().elidedText(self.full, Qt.TextElideMode.ElideMiddle, self.width())

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            painter = QPainter(self)
            try:
                painter.setPen(QColor(getattr(self._theme.tokens, self.role)))
                painter.setFont(self.font())
                align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                painter.drawText(self.rect(), int(align), self.shown())
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")


class RecentRow(QFrame):
    """One recent file: focusable; Return/click opens, Delete/Backspace removes."""

    openRequested = Signal(str)  # noqa: N815
    removeRequested = Signal(str)  # noqa: N815
    moveRequested = Signal(object, int)  # (row, +1 / -1)  # noqa: N815

    def __init__(
        self,
        entry: RecentEntry,
        theme: ThemeManager,
        icons: IconSet,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.entry = entry
        self._theme = theme
        self._hovered = False
        name, folder = _split(entry.path)
        self.name_text = display_text(name)
        self.folder_text = display_text(folder)
        self.missing = entry.exists is False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(2 * Space.ROW + Space.HALF)
        self.icon = IconLabel(
            icons, "file", "disabled_text" if self.missing else "icon", parent=self
        )
        self.name = TokenLabel(
            self.name_text, theme, role="disabled_text" if self.missing else "text", parent=self
        )
        self.folder = _ElidedLabel(self.folder_text, theme, self)
        if self.missing:
            self.folder.role = "disabled_text"
        small = scaled_font(self.font(), Type.SMALL_DELTA)
        self.folder.setFont(small)
        self.tag = TokenLabel("Missing", theme, role="secondary_text", parent=self)
        self.tag.setFont(small)
        self.tag.setVisible(self.missing)
        self.remove = QToolButton(self)
        self.remove.setIcon(icons.icon("close"))
        self.remove.setIconSize(QSize(Space.ICON, Space.ICON))
        self.remove.setAutoRaise(True)
        self.remove.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.remove.setAccessibleName(f"Remove {self.name_text} from recent files")
        self.remove.setToolTip("Remove from recent files")
        self.remove.clicked.connect(lambda: self.removeRequested.emit(self.entry.path))
        text = QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(Space.S1)
        top.addWidget(self.name)
        top.addWidget(self.tag)
        top.addStretch(1)
        text.addLayout(top)
        text.addWidget(self.folder)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(Space.S1, Space.HALF, Space.HALF, Space.HALF)
        layout.setSpacing(Space.S1)
        layout.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(text, 1)
        layout.addWidget(self.remove, 0, Qt.AlignmentFlag.AlignVCenter)
        state = ", missing" if self.missing else ""
        self.setAccessibleName(f"{self.name_text}{state}")
        self.setAccessibleDescription(
            f"{self.folder_text}. Return opens it, Delete removes it from recent files."
        )
        self.setToolTip(display_text(entry.path))
        self._sync_remove()

    def _sync_remove(self) -> None:
        self.remove.setVisible(self.missing or self._hovered or self.hasFocus())

    # -- Qt overrides ---------------------------------------------------------------------------
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                event.accept()
                self.openRequested.emit(self.entry.path)
                return
            if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                event.accept()
                self.removeRequested.emit(self.entry.path)
                return
            if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                event.accept()
                self.moveRequested.emit(self, -1 if key == Qt.Key.Key_Up else 1)
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        try:
            if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
                event.position().toPoint()
            ):
                event.accept()
                self.openRequested.emit(self.entry.path)
                return
        except Exception:
            log_override_error(self, "mouseReleaseEvent")
        super().mouseReleaseEvent(event)

    def enterEvent(self, event: QEnterEvent) -> None:  # noqa: N802
        self._hovered = True
        self._sync_remove()
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:  # noqa: N802
        self._hovered = False
        self._sync_remove()
        self.update()
        super().leaveEvent(event)

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusInEvent(event)
        self._sync_remove()
        self.update()

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self._sync_remove()
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            tokens = self._theme.tokens
            if self._hovered:
                painter = QPainter(self)
                try:
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(tokens.alternate_base))
                    painter.drawRoundedRect(self.rect().toRectF(), Space.RADIUS, Space.RADIUS)
                finally:
                    painter.end()
            if self.hasFocus():
                paint_focus_ring(self, tokens.focus_ring)
        except Exception:
            log_override_error(self, "paintEvent")


class WelcomePage(QWidget):
    """Shown while no file is open (objectName "welcomePage")."""

    openRequested = Signal()  # noqa: N815
    openSampleRequested = Signal()  # noqa: N815
    openRecentRequested = Signal(str)  # noqa: N815
    removeRecentRequested = Signal(str)  # noqa: N815
    showLogsRequested = Signal()  # noqa: N815

    def __init__(self, theme: ThemeManager, icons: IconSet, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("welcomePage")
        self.setAccessibleName("Welcome")
        self._theme = theme
        self._icons = icons
        self._entries: tuple[RecentEntry, ...] = ()
        self._rows: list[RecentRow] = []
        self._crash_log: str | None = None

        self.crash_banner = Banner(
            "warning",
            CRASH_MESSAGE,
            (("show_log", "Show Log"), ("dismiss", "Dismiss")),
            closable=False,
            icons=icons,
        )
        self.crash_banner.actionTriggered.connect(self._on_crash_action)
        self.crash_banner.hide()
        self.title = QLabel("TinyH5")
        self.title.setFont(scaled_font(self.font(), Type.TITLE_DELTA + TITLE_EXTRA_PT))
        self.subtitle = TokenLabel(SUBTITLE, theme, secondary=True)
        self.subtitle.setWordWrap(True)
        self.open_button = PrimaryButton("Open File...", theme)
        self.open_button.setObjectName("welcomeOpen")
        self.open_button.clicked.connect(self.openRequested)
        self.sample_button = QPushButton("Open Sample File")
        self.sample_button.setObjectName("welcomeSample")
        self.sample_button.clicked.connect(self.openSampleRequested)
        self.set_shortcut_hint(
            QKeySequence("Ctrl+O").toString(QKeySequence.SequenceFormat.NativeText)
        )
        self.drop_target = DropTarget(theme, icons)
        self.recent_title = QLabel("Recent files")
        font = QFont(self.recent_title.font())
        font.setBold(True)
        self.recent_title.setFont(font)
        self.empty_recent = TokenLabel(EMPTY_RECENT, theme, secondary=True)
        self._recent_box = QVBoxLayout()
        self._recent_box.setContentsMargins(0, 0, 0, 0)
        self._recent_box.setSpacing(0)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(Space.S1)
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.sample_button)
        buttons.addStretch(1)

        column = QWidget()
        column.setObjectName("welcomeColumn")
        column.setMaximumWidth(CONTENT_MAX_WIDTH)
        col = QVBoxLayout(column)
        col.setContentsMargins(0, Space.S6, 0, Space.S6)
        col.setSpacing(Space.S1)
        col.addWidget(self.crash_banner)
        col.addWidget(self.title)
        col.addWidget(self.subtitle)
        col.addSpacing(Space.S6)
        col.addLayout(buttons)
        col.addSpacing(Space.S6)
        col.addWidget(self.drop_target)
        col.addSpacing(Space.S6)
        col.addWidget(self.recent_title)
        col.addWidget(self.empty_recent)
        col.addLayout(self._recent_box)
        col.addStretch(1)
        self.column = column

        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(Space.S3, 0, Space.S3, 0)
        row.setSpacing(0)
        row.addStretch(1)
        row.addWidget(column, 100)
        row.addStretch(1)
        scroll = QScrollArea(self)
        scroll.setObjectName("welcomeScroll")
        scroll.setAccessibleName("Welcome contents")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(holder)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(scroll)
        self.set_recent(())

    # -- API ------------------------------------------------------------------------------------
    def set_shortcut_hint(self, shortcut: str) -> None:
        """The Open shortcut shown in the button's tooltip (native text, e.g. "⌘O")."""
        tip = f"Open File... ({shortcut})" if shortcut else "Open File..."
        self.open_button.setToolTip(tip)
        self.open_button.setAccessibleDescription(tip)

    def set_recent(self, entries: Sequence[RecentEntry]) -> None:
        """Show ``entries`` (most recent first); keeps focus on the same path if it remains."""
        focused = next((r.entry.path for r in self._rows if r.hasFocus()), None)
        self._entries = tuple(entries)
        for row in self._rows:
            row.hide()
            row.setParent(None)
            row.deleteLater()
        self._rows = []
        for entry in self._entries:
            row = RecentRow(entry, self._theme, self._icons, self.column)
            row.openRequested.connect(self.openRecentRequested)
            row.removeRequested.connect(self._on_remove)
            row.moveRequested.connect(self._move_focus)
            self._recent_box.addWidget(row)
            self._rows.append(row)
        self.empty_recent.setVisible(not self._entries)
        if focused is not None:
            for row in self._rows:
                if row.entry.path == focused:
                    row.setFocus(Qt.FocusReason.OtherFocusReason)

    def recent_rows(self) -> list[RecentRow]:
        return list(self._rows)

    def set_drag_active(self, active: bool) -> None:
        """Highlight the drop target while files are dragged over the window."""
        self.drop_target.set_active(active)

    def set_last_crash(self, log_path: str | None) -> None:
        """Show the crash banner when the previous session left a crash log."""
        self._crash_log = log_path
        self.crash_banner.setVisible(bool(log_path))
        if log_path:
            self.crash_banner.setToolTip(log_path)

    def last_crash(self) -> str | None:
        return self._crash_log

    # -- internals ------------------------------------------------------------------------------
    @guarded
    def _on_remove(self, path: str) -> None:
        index = next((i for i, r in enumerate(self._rows) if r.entry.path == path), None)
        refocus = index is not None and self._rows[index].hasFocus()
        self.removeRecentRequested.emit(path)
        if refocus and index is not None:  # the owner may have refreshed the list already
            rows = [r for r in self._rows if r.entry.path != path]
            if rows:
                rows[min(index, len(rows) - 1)].setFocus(Qt.FocusReason.OtherFocusReason)

    @guarded
    def _move_focus(self, row: RecentRow, step: int) -> None:
        if row not in self._rows:
            return
        i = self._rows.index(row) + step
        if 0 <= i < len(self._rows):
            self._rows[i].setFocus(Qt.FocusReason.TabFocusReason)

    @guarded
    def _on_crash_action(self, action_id: str) -> None:
        if action_id == "show_log":
            self.showLogsRequested.emit()
        elif action_id == "dismiss":
            self.crash_banner.hide()

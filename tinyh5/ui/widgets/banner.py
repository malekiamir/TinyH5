"""Inline banners: info, warning or error, a message, up to three actions and a close button.

Severity tokens: the ``*_bg`` fill and the ``*`` colour for the icon and the message (warning
on warning_bg 5.42:1 light / 6.25:1 dark, error on error_bg 5.00:1 / 5.96:1; info uses
accent_fg on alternate_base, 4.61:1 / 7.29:1). The icon shape differs per severity, so colour is
never the only cue. Buttons are in the Tab chain; the close button's accessible name is
"Dismiss" and Escape dismisses a focused closable banner. UI thread only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal, get_args

from PySide6.QtCore import QEvent, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPaintEvent, QPalette
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton, QWidget

from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.tokens import Palette, Space
from tinyh5.ui.widgets.states import IconLabel, severity_role

Severity = Literal["info", "warning", "error"]
SEVERITIES: Final[tuple[Severity, ...]] = get_args(Severity)
MAX_ACTIONS: Final = 3
_BG_ROLE: Final[dict[Severity, str]] = {
    "info": "alternate_base",
    "warning": "warning_bg",
    "error": "error_bg",
}
_SEVERITY_WORD: Final[dict[Severity, str]] = {
    "info": "Information",
    "warning": "Warning",
    "error": "Error",
}


def banner_colors(severity: Severity, tokens: Palette) -> tuple[str, str]:
    """(fill, foreground) colours of a banner of ``severity`` under ``tokens``."""
    fill: str = getattr(tokens, _BG_ROLE[severity])
    fg: str = getattr(tokens, severity_role(severity))
    return fill, fg


class _DismissButton(QToolButton):
    """Icon-only close button that paints the 2 px focus ring itself (auto-raise tool buttons
    draw no panel, so the style's ring would never show)."""

    def __init__(self, icons: IconSet, parent: QWidget) -> None:
        super().__init__(parent)
        self._icons = icons
        self.setIcon(icons.icon("close"))
        self.setIconSize(QSize(Space.ICON, Space.ICON))
        self.setAutoRaise(True)
        self.setFixedSize(Space.CONTROL, Space.CONTROL)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Dismiss")
        self.setToolTip("Dismiss")

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            super().paintEvent(event)
            if not self.hasFocus():
                return
            painter = QPainter(self)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                pen_w = Space.FOCUS_WIDTH
                pen = painter.pen()
                pen.setColor(QColor(self._icons.tokens.focus_ring))
                pen.setWidthF(pen_w)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                half = pen_w / 2
                r = self.rect().toRectF().adjusted(half, half, -half, -half)
                painter.drawRoundedRect(r, Space.RADIUS, Space.RADIUS)
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")


class Banner(QFrame):
    """A full-width notice strip. ``actionTriggered(id)`` per action button; ``closed`` after
    the user dismisses it (close button or Escape); the banner hides itself, the owner decides
    whether to delete it."""

    actionTriggered = Signal(str)  # noqa: N815
    closed = Signal()

    def __init__(
        self,
        severity: Literal["info", "warning", "error"],
        message: str,
        actions: Sequence[tuple[str, str]] = (),
        *,
        closable: bool = True,
        icons: IconSet,
        parent: QWidget | None = None,
    ) -> None:
        if severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, not {severity!r}")
        actions = tuple(actions)
        if len(actions) > MAX_ACTIONS:
            raise ValueError(f"a banner has at most {MAX_ACTIONS} actions, got {len(actions)}")
        super().__init__(parent)
        self._icons = icons
        self._severity: Severity = severity
        self._closable = closable
        self._themed: Palette | None = None
        self.setFrameShape(QFrame.Shape.NoFrame)

        self._icon = IconLabel(icons, severity, severity_role(severity), Space.ICON, self)
        self._label = QLabel(self)
        self._label.setWordWrap(True)
        self._label.setTextFormat(Qt.TextFormat.PlainText)
        self._label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(Space.S1, Space.HALF, Space.HALF, Space.HALF)
        layout.setSpacing(Space.S1)
        layout.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._label, 1)
        self._buttons: list[QPushButton] = []
        for action_id, label in actions:
            button = QPushButton(label, self)
            button.setObjectName(f"action:{action_id}")
            button.clicked.connect(lambda _checked=False, a=action_id: self.actionTriggered.emit(a))
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
            self._buttons.append(button)
        self._close: _DismissButton | None = None
        if closable:
            self._close = _DismissButton(icons, self)
            self._close.clicked.connect(self.dismiss)
            layout.addWidget(self._close, 0, Qt.AlignmentFlag.AlignVCenter)
        self.set_message(message)
        self._retheme()

    # -- API ------------------------------------------------------------------------------------
    @property
    def severity(self) -> Severity:
        return self._severity

    @property
    def closable(self) -> bool:
        return self._closable

    def message(self) -> str:
        return self._label.text()

    def set_message(self, message: str) -> None:
        self._label.setText(message)
        self.setAccessibleName(f"{_SEVERITY_WORD[self._severity]}: {message}")

    def buttons(self) -> list[QPushButton]:
        """The action buttons, in order (the close button excluded)."""
        return list(self._buttons)

    def close_button(self) -> QToolButton | None:
        return self._close

    def colors(self) -> tuple[str, str]:
        """(fill, foreground) under the current theme."""
        return banner_colors(self._severity, self._icons.tokens)

    def dismiss(self) -> None:
        """Hide the banner and emit ``closed`` (no-op when not closable or already hidden)."""
        if not self._closable or self.isHidden():
            return
        self.hide()
        self.closed.emit()

    # -- Qt overrides ---------------------------------------------------------------------------
    def event(self, e: QEvent) -> bool:
        try:
            if e.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
                self._retheme()
        except Exception:
            log_override_error(self, "event")
        return super().event(e)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() == Qt.Key.Key_Escape and self._closable:
                event.accept()
                self.dismiss()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            if self._themed is not self._icons.tokens:
                self._retheme()
            fill, _fg = self.colors()
            painter = QPainter(self)
            try:
                r = self.rect()
                painter.fillRect(r, QColor(fill))
                painter.fillRect(
                    QRect(r.left(), r.bottom(), r.width(), 1), QColor(self._icons.tokens.border)
                )
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")

    # -- internals ------------------------------------------------------------------------------
    def _retheme(self) -> None:
        tokens = self._icons.tokens
        if self._themed is tokens:
            return
        self._themed = tokens
        _fill, fg = banner_colors(self._severity, tokens)
        pal = QPalette(self._label.palette())
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            pal.setColor(group, QPalette.ColorRole.WindowText, QColor(fg))
        self._label.setPalette(pal)
        self.update()

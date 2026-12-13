"""The toolbar's command palette button (Milestone 5b contract 4.4.2, 5.2). UI thread only.

:class:`PaletteButton` sits at the right end of the main toolbar and looks like a search field:
a magnifier, "Search commands and objects" and, at its right in secondary text, the palette's
shortcut in the platform's notation ("⌘K" on macOS, "Ctrl+K" elsewhere). Its tooltip is
"Command Palette ({shortcut})", its accessible name "Command palette". A click triggers the
palette's action (``view.command_palette``), so the window's one handler opens it whichever way
it is asked. The texts follow the action's ``changed`` signal (a rebound shortcut, the
enabled state). Colours are the theme's tokens, read at paint time from the application style
(``TinyStyle.tokens``), so a theme switch only repaints.
"""

from __future__ import annotations

import sys
from typing import Final

import shiboken6
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QAction, QColor, QFontMetrics, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QApplication, QSizePolicy, QToolButton, QWidget

from tinyh5.ui.palette.sources import shortcut_text
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.tokens import LIGHT, Palette, Space

__all__ = ["BUTTON_TEXT", "PaletteButton", "button_tooltip"]

#: The button's text (5.2).
BUTTON_TEXT: Final = "Search commands and objects"
_TOOLTIP: Final = "Command Palette ({shortcut})"
#: Narrowest the button gets (px): the magnifier, a few characters and the shortcut.
_MIN_WIDTH: Final = 120
#: Widest it asks for (px).
_MAX_WIDTH: Final = 320


def button_tooltip(shortcut: str) -> str:
    """The button's tooltip: "Command Palette ({shortcut})" ("Command Palette" alone without
    a shortcut)."""
    return _TOOLTIP.format(shortcut=shortcut) if shortcut else "Command Palette"


def _tokens() -> Palette:
    tokens = getattr(QApplication.style(), "tokens", None)
    return tokens if isinstance(tokens, Palette) else LIGHT


class PaletteButton(QToolButton):
    """The palette's toolbar button (5.2); objectName ``paletteButton``. UI thread."""

    def __init__(
        self, action: QAction, platform: str = sys.platform, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._action = action
        self._platform = platform
        self._shortcut = ""
        self.setObjectName("paletteButton")
        self.setAccessibleName("Command palette")
        self.setText(BUTTON_TEXT)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self._trigger)
        action.changed.connect(self._sync)
        self._sync()

    def shortcut_text(self) -> str:
        """The shortcut as the button shows it ("⌘K", "Ctrl+K")."""
        return self._shortcut

    def _sync(self) -> None:
        try:
            if not shiboken6.isValid(self._action):
                return
            self._shortcut = shortcut_text(self._action.shortcut(), self._platform)
            self.setToolTip(button_tooltip(self._shortcut))
            self.setEnabled(self._action.isEnabled())
            self.updateGeometry()
            self.update()
        except Exception:
            log_override_error(self, "_sync")

    def _trigger(self) -> None:
        try:
            if shiboken6.isValid(self._action):
                self._action.trigger()
        except Exception:
            log_override_error(self, "_trigger")

    def sizeHint(self) -> QSize:  # noqa: N802
        try:
            fm = QFontMetrics(self.font())
            width = (
                Space.S1
                + Space.ICON
                + Space.S1
                + fm.horizontalAdvance(BUTTON_TEXT)
                + Space.S2
                + fm.horizontalAdvance(self._shortcut)
                + Space.S1
            )
            return QSize(max(_MIN_WIDTH, min(_MAX_WIDTH, width)), Space.TOOLBAR_BUTTON)
        except Exception:
            log_override_error(self, "sizeHint")
            return QSize(_MIN_WIDTH, Space.TOOLBAR_BUTTON)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(_MIN_WIDTH, Space.TOOLBAR_BUTTON)

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            self._paint()
        except Exception:
            log_override_error(self, "paintEvent")

    def _paint(self) -> None:
        tokens = _tokens()
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            box = QRectF(self.rect()).adjusted(0.5, Space.HALF + 0.5, -0.5, -Space.HALF - 0.5)
            hovered = self.underMouse() or self.isDown()
            p.setPen(QPen(QColor(tokens.control_border), 1))
            p.setBrush(QColor(tokens.alternate_base if hovered else tokens.base))
            p.drawRoundedRect(box, Space.RADIUS, Space.RADIUS)
            if self.hasFocus():
                # a 2 px ring on whole pixels: its inner pixel turns base into focus_ring (3:1;
                # focus_ring against control_border alone is under 3:1, WCAG 2.4.7)
                inset = Space.FOCUS_WIDTH / 2
                ring = QRectF(self.rect()).adjusted(
                    inset, Space.HALF + inset, -inset, -Space.HALF - inset
                )
                p.setPen(QPen(QColor(tokens.focus_ring), Space.FOCUS_WIDTH))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(ring, Space.RADIUS, Space.RADIUS)
            enabled = self.isEnabled()
            muted = QColor(tokens.secondary_text if enabled else tokens.disabled_text)
            # the magnifier: a ring and its handle
            cx = box.left() + Space.S1 + 6.5
            cy = box.center().y() - 1.0
            pen = QPen(muted, 1.5)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), 4.5, 4.5)
            p.drawLine(QPointF(cx + 3.3, cy + 3.3), QPointF(cx + 6.5, cy + 6.5))
            fm = QFontMetrics(self.font())
            p.setFont(self.font())
            baseline = box.center().y() + (fm.ascent() - fm.descent()) / 2.0
            right = box.right() - Space.S1
            if self._shortcut:
                sw = fm.horizontalAdvance(self._shortcut)
                p.setPen(muted)
                p.drawText(QPointF(right - sw, baseline), self._shortcut)
                right -= sw + Space.S1
            left = box.left() + Space.S1 + Space.ICON + Space.S1
            room = int(right - left)
            if room > 0:
                p.setPen(QColor(tokens.text if enabled else tokens.disabled_text))
                shown = fm.elidedText(BUTTON_TEXT, Qt.TextElideMode.ElideRight, room)
                p.drawText(QPointF(left, baseline), shown)
        finally:
            p.end()

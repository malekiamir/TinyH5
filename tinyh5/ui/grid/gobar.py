"""Go to Row: the inline bar below the data grid (M3 contract 4.5.2 [UX10][UX11]).

:class:`GoBar` is hidden until :meth:`GoBar.open`. Its ``QLineEdit`` (accessible name
"Go to row") takes the grammar of :mod:`tinyh5.services.goto`: ``1e9``, ``50%``, ``-1``,
``end-5``, grouped and locale digits, and an optional column after ``;`` or ``, ``. Every
keystroke is parsed (4.4 µs median [UX10]) and the line below the field says what Return will
do ("Row 1,000,000,000 · Column 49,999", a clamping note, or the parser's sentence in the
error colour); that line is also the field's accessible description, so a screen reader reads
it with the field.

Return emits ``goRequested(GotoTarget)``; Return and Escape then move the keyboard focus to
the return-focus widget (the grid's cells, :meth:`GoBar.set_return_focus`) **before** the bar
hides. Qt moves the focus of a widget that hides to the next widget of the window's tab
chain, which is the Inspector (measured [critic-spec hide_focus.out]), so the next arrow key
would have moved the Inspector. The bar does the same whenever it is hidden while it holds the
focus (the panel hiding it because its dataset went away, the close button): its
``setVisible`` override moves the focus before Qt sends the Hide event. ``closed`` is emitted
each time the bar closes. Navigation history is never touched [UX25]. UI thread only.
"""

from __future__ import annotations

from typing import Final

import shiboken6
from PySide6.QtCore import QEvent, QLocale, QObject, Qt, Signal
from PySide6.QtGui import QColor, QHideEvent, QKeyEvent, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.services.goto import GotoError, GotoTarget, parse_goto, preview
from tinyh5.ui.errors import guarded
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import ui_numeric_font
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space

__all__ = ["GOTO_PLACEHOLDER", "GoBar"]

#: The field's placeholder (4.5.2).
GOTO_PLACEHOLDER: Final = "Row number, 1e9, 50%, or -1 for the last row"
_FIELD_MIN_PX: Final = 280
_KEYS_GO: Final = (Qt.Key.Key_Return, Qt.Key.Key_Enter)


class GoBar(QWidget):
    """The Go to Row bar (objectName "goBar"); hidden until opened. Thread: UI."""

    goRequested = Signal(object)  # noqa: N815  GotoTarget
    closed = Signal()

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("goBar")
        self.setAccessibleName("Go to row bar")
        self._theme = theme
        self._nrows = 0
        self._ncols: int | None = None
        self._columns: tuple[str, ...] = ()
        system = QLocale.system()
        self._group = system.groupSeparator() or ","
        self._decimal = system.decimalPoint() or "."
        self._return_focus: QWidget | None = None
        self._target: GotoTarget | None = None
        self._error: str | None = None
        self._open = False

        self._label = QLabel("Go to row", self)
        self._label.setTextFormat(Qt.TextFormat.PlainText)
        self.field = QLineEdit(self)
        self.field.setObjectName("goField")
        self.field.setAccessibleName("Go to row")
        self.field.setPlaceholderText(GOTO_PLACEHOLDER)
        self.field.setFont(ui_numeric_font())
        self.field.setClearButtonEnabled(False)
        self.field.setMinimumWidth(_FIELD_MIN_PX)
        self.field.setFixedHeight(Space.CONTROL)
        self.field.installEventFilter(self)
        self.field.textChanged.connect(self._on_text)
        self._label.setBuddy(self.field)
        self.close_button = QToolButton(self)
        self.close_button.setIcon(theme.icons.icon("close"))
        self.close_button.setAutoRaise(True)
        self.close_button.setAccessibleName("Close go to row")
        self.close_button.setToolTip("Close (Esc)")
        self.close_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.close_button.clicked.connect(self.close_bar)
        #: What Return will do, or why it cannot; also the field's accessible description.
        self.preview_label = QLabel(self)
        self.preview_label.setObjectName("goPreview")
        self.preview_label.setTextFormat(Qt.TextFormat.PlainText)
        self.preview_label.setWordWrap(True)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(Space.S1)
        row.addWidget(self._label)
        row.addWidget(self.field, 1)
        row.addWidget(self.close_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S1, Space.HALF, Space.S1, Space.HALF)
        layout.setSpacing(Space.HALF)
        layout.addLayout(row)
        layout.addWidget(self.preview_label)
        theme.changed.connect(self._on_theme)
        self.hide()

    # ------------------------------------------------------------------ API
    def open(
        self, nrows: int, *, ncols: int | None, columns: tuple[str, ...], prefill: str = ""
    ) -> None:
        """Show the bar for a grid of ``nrows`` rows and ``ncols`` columns (a matrix) or the
        dotted leaf names ``columns`` (a compound), focus the field and fill it with
        ``prefill`` (the digit or "-" typed in the grid; the cursor after it). Without a
        prefill an open bar keeps its text, selected."""
        self._nrows = int(nrows)
        self._ncols = None if ncols is None else int(ncols)
        self._columns = tuple(columns)
        was_open = self._open
        self._open = True
        self.show()
        # Not a Tab or shortcut focus reason: QLineEdit would select the prefill on focus-in.
        self.field.setFocus(Qt.FocusReason.OtherFocusReason)
        if prefill or not was_open:
            self.field.setText(prefill)
            self.field.deselect()
            self.field.setCursorPosition(len(prefill))
        else:
            self.field.selectAll()
        self._update_preview()

    def set_locale(self, group: str, decimal: str) -> None:
        """The digit-group and decimal separators typed numbers use (``QLocale.system()``'s by
        default; offscreen that is the C locale, so tests pass the locale they mean [UX11])."""
        self._group, self._decimal = group, decimal
        self._update_preview()

    def set_return_focus(self, widget: QWidget) -> None:
        """The widget that gets the focus when the bar closes (the panel passes the cells)."""
        self._return_focus = widget

    def is_open(self) -> bool:
        return self._open

    def target(self) -> GotoTarget | None:
        """Where Return would go now (``None`` while the text names no row)."""
        return self._target

    def error(self) -> str | None:
        """Why Return would do nothing now (``None`` when it would go somewhere)."""
        return self._error

    def preview_text(self) -> str:
        return self.preview_label.text()

    def close_bar(self) -> None:
        """Close the bar, the focus going to the return-focus widget first."""
        if self.isHidden():
            return
        self._focus_back()
        self.hide()

    # ------------------------------------------------------------------ internals
    def _focus_back(self) -> None:
        widget = self._return_focus
        if widget is None or not shiboken6.isValid(widget):
            return
        if widget.isVisible() and widget.isEnabled():
            widget.setFocus(Qt.FocusReason.OtherFocusReason)

    def _holds_focus(self) -> bool:
        focus = QApplication.focusWidget()
        return focus is not None and (focus is self or self.isAncestorOf(focus))

    @guarded
    def _on_text(self, _text: str) -> None:
        self._update_preview()

    def _update_preview(self) -> None:
        text = self.field.text()
        role = "secondary_text"
        try:
            self._target = parse_goto(
                text,
                self._nrows,
                ncols=self._ncols,
                columns=self._columns,
                locale_group=self._group,
                locale_decimal=self._decimal,
            )
            self._error = None
            shown = preview(self._target)
        except GotoError as exc:
            self._target = None
            self._error = str(exc)
            shown = self._error
            if text.strip() or self._nrows < 1:
                role = "error"  # an empty field only asks for a row: not an error
        self.preview_label.setText(shown)
        self.field.setAccessibleDescription(shown)
        self._paint_role(role)

    def _paint_role(self, role: str) -> None:
        tokens = self._theme.tokens
        self.preview_label.setProperty("tokenRole", role)
        pal = QPalette(self.preview_label.palette())
        color = QColor(getattr(tokens, role))
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            pal.setColor(group, QPalette.ColorRole.WindowText, color)
        self.preview_label.setPalette(pal)

    def preview_role(self) -> str:
        """The colour token of the preview line now (``error`` for a refused text)."""
        role = self.preview_label.property("tokenRole")
        return role if isinstance(role, str) else "secondary_text"

    @guarded
    def _on_theme(self, _tokens: object) -> None:
        self._paint_role(self.preview_role())

    def _go(self) -> None:
        target = self._target
        if target is None:
            return  # the preview line already says why
        self.goRequested.emit(target)
        if self.isHidden():  # a slot closed the bar (its dataset went away)
            return
        self._focus_back()
        self.hide()

    # ------------------------------------------------------------------ Qt overrides
    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            if watched is self.field and isinstance(event, QKeyEvent):
                key = event.key()
                if event.type() == QEvent.Type.ShortcutOverride and key in (
                    *_KEYS_GO,
                    Qt.Key.Key_Escape,
                ):
                    event.accept()  # the bar's keys, whatever a window shortcut says
                    return True
                if event.type() == QEvent.Type.KeyPress:
                    if key in _KEYS_GO:
                        event.accept()
                        self._go()
                        return True
                    if key == Qt.Key.Key_Escape:
                        event.accept()
                        self.close_bar()
                        return True
        except Exception:
            log_override_error(self, "eventFilter")
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() == Qt.Key.Key_Escape:  # from the close button
                event.accept()
                self.close_bar()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)

    def setVisible(self, visible: bool) -> None:  # noqa: N802
        try:
            # hide() and setHidden() come here before the Hide event: the focus moves to the
            # cells first, whoever hides the bar (Return, Escape, the panel).
            if not visible and self._open and not self.isHidden() and self._holds_focus():
                self._focus_back()
        except Exception:
            log_override_error(self, "setVisible")
        super().setVisible(visible)

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        try:
            # Sent before Qt moves the focus of a hidden widget along the tab chain; only an
            # explicit hide closes the bar (not its window or panel hiding).
            if self.isHidden() and self._open:
                self._open = False
                if self._holds_focus():
                    self._focus_back()
                self.closed.emit()
        except Exception:
            log_override_error(self, "hideEvent")
        super().hideEvent(event)

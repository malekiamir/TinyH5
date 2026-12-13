"""The full-value popup: one value's whole text, an error, or a long text (M3 contract 4.5.3).

:class:`ValuePopup` (a ``Qt.Popup``) is M2's "Show more" popup of the Inspector, generalised so
the data grid's popover uses it too: the Inspector keeps it as
:class:`~tinyh5.ui.inspector.attributes.AttrValuePopup` (object name ``attrValuePopup``,
accessible name "Attribute value"); the grid makes one with ``object_name="cellValuePopup"``,
``accessible_name="Cell value"`` and shows its errors in the ``"data"`` context.

It shows a full value in a read-only data-font view with "Copy value" (also Ctrl/Cmd+C with
nothing selected) and a "Value clipped at 1,000,000 characters" note, an ``ErrorState`` (budget
refusal with its temporary-raise action, worker errors, unreadable values), or a long text with
no lease. A shown value is any :class:`HeldText` (``AttrValue``, the grid's ``CellValue``): the
popup owns its budget lease and releases it when it closes, hides or shows something else;
Escape closes it.

Long lines are split into display lines of at most :data:`DISPLAY_LINE_CHARS` characters
(after ", " or a space when there is one): laying out one 1,000,000-character line took
396-739 ms in ``QPlainTextEdit``, the same text in 200-character lines 8-10 ms (measured
offscreen, swap 3.1 GB in use). The inserted breaks are remembered, so copying (the button,
or Ctrl/Cmd+C on a selection) gives the exact value. ``QPlainTextEdit`` lays every block out
at once, so the view shows at most :data:`DISPLAY_BLOCKS_MAX` display lines, with a note
saying so (Copy value copies everything): a value of 500,000 short lines took 1.5-1.6 s, 50,000
lines 110 ms, 5,000 lines 10 ms (review, offscreen). UI thread only.
"""

from __future__ import annotations

import bisect
from typing import Final, Protocol

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QFont,
    QGuiApplication,
    QHideEvent,
    QKeyEvent,
    QPalette,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.ui.errors import Context, ErrorPresenter, guarded
from tinyh5.ui.inspector.overview import elide_middle
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.states import LoadingState, StatePage, StatePane, scaled_font

__all__ = [
    "ATTR_TEXT_MAX",
    "DISPLAY_BLOCKS_MAX",
    "DISPLAY_LINE_CHARS",
    "HeldText",
    "ValuePopup",
    "display_lines",
]

#: Longest value text a full-value read returns (the producers' ``ATTR_TEXT_MAX``).
ATTR_TEXT_MAX: Final = 1_000_000
#: Longest display line of the value view (see the module notes).
DISPLAY_LINE_CHARS: Final = 200
#: Most display lines the value view shows (see the module notes).
DISPLAY_BLOCKS_MAX: Final = 10_000


class HeldText(Protocol):
    """A value's full text holding a budget lease until :meth:`release` (``AttrValue``,
    ``CellValue``)."""

    @property
    def text(self) -> str: ...
    @property
    def clipped(self) -> bool: ...  # longer than ATTR_TEXT_MAX characters: cut
    @property
    def nbytes(self) -> int: ...
    def release(self) -> None: ...


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def display_lines(text: str, limit: int = DISPLAY_LINE_CHARS) -> tuple[str, list[int]]:
    """``text`` with every line longer than ``limit`` split into display lines (after the last
    ", " or space within the limit, else at the limit), and the positions, in UTF-16 units of
    the returned text (QTextCursor positions), of the line breaks that were inserted."""
    if len(text) <= limit and "\n" not in text:
        return text, []
    out: list[str] = []
    breaks: list[int] = []
    pos16 = 0
    for n, line in enumerate(text.split("\n")):
        if n:
            out.append("\n")
            pos16 += 1
        start = 0
        while len(line) - start > limit:
            stop = start + limit
            cut = line.rfind(", ", start, stop)
            if cut > start:
                cut += 2
            else:
                cut = line.rfind(" ", start, stop)
                cut = cut + 1 if cut > start else stop
            chunk = line[start:cut]
            out.append(chunk)
            pos16 += _utf16_len(chunk)
            out.append("\n")
            breaks.append(pos16)
            pos16 += 1
            start = cut
        rest = line[start:]
        out.append(rest)
        pos16 += _utf16_len(rest)
    return "".join(out), breaks


def _first_display_lines(text: str, count: int) -> tuple[str, list[int], bool]:
    """:func:`display_lines` of ``text`` cut after its first ``count`` display lines, and
    whether anything was cut."""
    head, cut = text, False
    if text.count("\n") >= count:  # many short lines: split no more than is shown
        head, cut = "\n".join(text.split("\n", count)[:count]), True
    shown, breaks = display_lines(head)
    if shown.count("\n") >= count:  # long lines added display lines
        shown, cut = "\n".join(shown.split("\n", count)[:count]), True
        end = _utf16_len(shown)
        breaks = [b for b in breaks if b < end]
    return shown, breaks, cut


class ValuePopup(QFrame):
    """A popup with one full value (or an error, or a long text). ``actionTriggered(id)`` for
    the error presentation's actions; ``closed`` when it closes (its lease is then released).
    Thread: UI."""

    actionTriggered = Signal(str)  # noqa: N815
    closed = Signal()

    def __init__(
        self,
        theme: ThemeManager,
        data_font: QFont,
        parent: QWidget | None = None,
        *,
        object_name: str = "valuePopup",
        accessible_name: str = "Value",
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName(object_name)
        self.setAccessibleName(accessible_name)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._theme = theme
        self._value: HeldText | None = None
        self._text = ""
        self._breaks: list[int] = []
        self._lines_cut = False  # the view shows only the first DISPLAY_BLOCKS_MAX lines
        self._error: ErrorInfo | None = None

        self._title = QLabel(self)
        self._title.setTextFormat(Qt.TextFormat.PlainText)
        self._title.setFont(scaled_font(self.font(), 1.0))
        self._title.setWordWrap(True)
        self.editor = QPlainTextEdit(self)
        self.editor.setReadOnly(True)
        self.editor.setFont(data_font)
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.editor.setAccessibleName("Value")
        self.editor.installEventFilter(self)
        self._note = QLabel(self)
        self._note.setTextFormat(Qt.TextFormat.PlainText)
        self._note.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self._note.setVisible(False)
        content = StatePane(self)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(Space.HALF)
        content_layout.addWidget(self.editor, 1)
        content_layout.addWidget(self._note)
        self.state = StatePage(
            content,
            icons=theme.icons,
            theme=theme,
            loading=LoadingState(8, theme=theme),
            data_font=data_font,
            parent=self,
        )
        self.state.actionTriggered.connect(self._on_action)

        self.copy_button = QPushButton("Copy value", self)
        self.copy_button.setIcon(theme.icons.icon("copy"))
        self.copy_button.setToolTip("Copy value (Ctrl+C)")
        self.copy_button.clicked.connect(self.copy_value)
        self.close_button = QPushButton("Close", self)
        self.close_button.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(Space.S1)
        buttons.addStretch(1)
        buttons.addWidget(self.copy_button)
        buttons.addWidget(self.close_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S1, Space.S1, Space.S1, Space.S1)
        layout.setSpacing(Space.S1)
        layout.addWidget(self._title)
        layout.addWidget(self.state, 1)
        layout.addLayout(buttons)
        self.resize(520, 360)

    # -- content --------------------------------------------------------------------------------
    def title(self) -> str:
        return self._title.text()

    def _set_title(self, title: str) -> None:
        # a name can be of any length, and a word-wrapped label lays all of it out (a
        # 100,000-character name cost 650 ms in the summary header, review); control characters
        # and undecodable bytes are escaped (display_text leaves text that is safe unchanged)
        self._title.setText(elide_middle(display_text(title)))

    def value(self) -> HeldText | None:
        return self._value

    def error(self) -> ErrorInfo | None:
        return self._error

    def text(self) -> str:
        """The exact text shown (without display line breaks)."""
        return self._text

    def note(self) -> str:
        return self._note.text() if not self._note.isHidden() else ""

    def set_loading(self, title: str) -> None:
        """Wait for a value: the skeleton appears after the loading delay."""
        self._drop_value()
        self._error = None
        self._set_title(title)
        self._set_editor_text("")
        self._note.setVisible(False)
        self.copy_button.setEnabled(False)
        self.state.show_loading()

    def set_value(self, v: HeldText, *, title: str) -> None:
        """Show ``v`` titled ``title``; the popup now owns its lease (released when it closes,
        hides or shows something else)."""
        if v is not self._value:
            self._drop_value()
        self._value = v
        self._error = None
        self._set_title(title)
        self._set_editor_text(v.text)
        self._show_note(clipped=v.clipped or len(v.text) > ATTR_TEXT_MAX)
        self.copy_button.setEnabled(True)
        self.state.show_content()

    def set_error(
        self,
        e: ErrorInfo,
        *,
        context: Context = "attr",
        title: str | None = None,
        raise_room: int | None = None,
        raise_warn_room: int | None = None,
    ) -> None:
        """Show ``e`` as an ``ErrorState`` (presenter context ``context``; the data context's
        raise bands with ``raise_room`` / ``raise_warn_room``, :mod:`tinyh5.ui.errors`)."""
        self._drop_value()
        self._error = e
        if title is not None:
            self._set_title(title)
        self._set_editor_text("")
        self._note.setVisible(False)
        self.copy_button.setEnabled(False)
        self.state.show_error(
            ErrorPresenter.present(
                e, context=context, raise_room=raise_room, raise_warn_room=raise_warn_room
            )
        )

    def set_text(self, title: str, text: str) -> None:
        """Show a long text with no lease (a compound's fields, a cell's tooltip text)."""
        self._drop_value()
        self._error = None
        self._set_title(title)
        self._set_editor_text(text)
        self._show_note(clipped=False)
        self.copy_button.setEnabled(True)
        self.state.show_content()

    def copy_value(self) -> None:
        """Put the whole value on the clipboard."""
        if not self._text:
            return
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._text)

    def copy_selection(self) -> None:
        """Put the selected part of the value on the clipboard, without display breaks."""
        cursor = self.editor.textCursor()
        if not cursor.hasSelection():
            self.copy_value()
            return
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._original(cursor))

    def show_near(self, anchor: QWidget, rect: QRect | None = None) -> None:
        """Show below ``rect`` of ``anchor`` (its whole rect by default), kept on screen."""
        area = rect if rect is not None else anchor.rect()
        pos = anchor.mapToGlobal(QPoint(area.left(), area.bottom() + 1))
        screen = anchor.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            pos.setX(max(avail.left(), min(pos.x(), avail.right() - self.width())))
            if pos.y() + self.height() > avail.bottom():
                pos.setY(max(avail.top(), anchor.mapToGlobal(area.topLeft()).y() - self.height()))
        self.move(pos)
        self.show()  # a popup is on top already (raise_() only warns on offscreen platforms)
        self.editor.setFocus(Qt.FocusReason.PopupFocusReason)

    # -- internals ------------------------------------------------------------------------------
    def _set_editor_text(self, text: str) -> None:
        self._text = text
        shown, self._breaks, self._lines_cut = _first_display_lines(text, DISPLAY_BLOCKS_MAX)
        self.editor.setPlainText(shown)
        self.editor.moveCursor(QTextCursor.MoveOperation.Start)

    def _show_note(self, *, clipped: bool) -> None:
        parts = []
        if clipped:
            parts.append(f"Value clipped at {ATTR_TEXT_MAX:,} characters.")
        if self._lines_cut:
            parts.append(
                f"Showing the first {DISPLAY_BLOCKS_MAX:,} lines. Copy value copies all of it."
            )
        self._note.setText(" ".join(parts))
        self._note.setVisible(bool(parts))

    def _original(self, cursor: QTextCursor) -> str:
        """The selection as the value's text: inserted display breaks removed."""
        start = cursor.selectionStart()
        parts = cursor.selectedText().split(" ")  # block separators
        out = [parts[0]]
        pos = start + _utf16_len(parts[0])
        for part in parts[1:]:
            i = bisect.bisect_left(self._breaks, pos)
            inserted = i < len(self._breaks) and self._breaks[i] == pos
            out.append(part if inserted else "\n" + part)
            pos += 1 + _utf16_len(part)
        return "".join(out)

    def _drop_value(self) -> None:
        value, self._value = self._value, None
        if value is not None:
            value.release()

    @guarded
    def _on_action(self, action_id: str) -> None:
        self.actionTriggered.emit(action_id)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            if (
                watched is self.editor
                and event.type() == QEvent.Type.KeyPress
                and isinstance(event, QKeyEvent)
                and event.key() == Qt.Key.Key_C
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier
            ):
                self.copy_selection()
                return True
        except Exception:
            log_override_error(self, "eventFilter")
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() == Qt.Key.Key_Escape:
                event.accept()
                self.close()
                return
            ctrl = event.modifiers() & Qt.KeyboardModifier.ControlModifier
            if event.key() == Qt.Key.Key_C and ctrl:
                event.accept()
                self.copy_selection()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        try:
            self._drop_value()
        except Exception:
            log_override_error(self, "closeEvent")
        super().closeEvent(event)

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        try:
            # A popup also hides without closeEvent (a click outside it): release then too,
            # and drop the text the lease paid for.
            self._drop_value()
            self._set_editor_text("")
            self.closed.emit()
        except Exception:
            log_override_error(self, "hideEvent")
        super().hideEvent(event)

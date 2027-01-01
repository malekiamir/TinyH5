"""The Inspector's Overview grid and the row widgets the center summary's cards reuse.

``OverviewSection.set_rows`` lays out :class:`~tinyh5.services.describe.OverviewRow`s as a
label | value grid (contract 4.7):

* labels in ``secondary_text``; values in ``text``, in the data font when ``row.mono``;
* ``warning``/``error`` rows show the severity icon, the value in the severity colour and the
  hint as a second line (normal rows show a hint, such as a conversion note, the same way);
* every value is selectable and has a context action "Copy value" (the full value);
* a mono value (a path, a type, a fill value: code-like text) starts with a left-to-right mark
  (:data:`LRM`): a path starting with right-to-left text was laid out as a right-to-left
  paragraph, right-aligned with its "/" at the right end. It also gets a line-break
  opportunity at least every ``_BREAK_RUN`` (12) characters (:func:`breakable`): breaking
  every 40 left runs of about 290 px in a 160-214 px value column, and the 320 px Inspector
  scrolled sideways for 10 of zoo.h5's objects (review);
* the section is as tall as its wrapped values need (no ``Maximum`` vertical policy: capped at
  its size hint, the 60-level path of wide_group.h5 lost its last three components and an
  unavailable filter's install hint its last line);
* a single-line mono value longer than ``DISPLAY_TEXT_MAX`` characters is shown shortened in the
  middle (:func:`elide_middle`): a word-wrapped ``QLabel`` costs about 3.6 µs per character for
  each layout pass, and the 5,039-character path of a 1,024-level object made every selection
  in the deep chain stall the window for 250-500 ms (wave-4 integration). Copy value, the
  accessible description and ``value_text`` keep the whole value;
* rows with a ``link`` show a :class:`LinkLabel` (``accent_fg`` and always underlined: colour
  alone fails WCAG 1.4.1 [C8]); Tab reaches it, Enter/Return/Space or a click emits
  ``linkActivated(path)``. A rich-text ``QLabel`` was measured not to work here: with
  ``LinksAccessibleByKeyboard`` Tab focused the label but Enter emitted nothing, and the link
  colour stayed the one of the palette at ``setText`` time after a theme switch;
* the "Fields" row of a compound type is a collapsible block (:class:`FieldsBlock`): the first
  200 lines of ``DtypeInfo.long`` in a read-only data-font view, "… N more fields" and a
  "Show all" link (``showAllRequested((title, full text))``). Its toggle shows the type's first
  line shortened to the width (the whole line in its tooltip and accessible description).

Focusable values paint the 2 px ``focus_ring`` themselves (QLabel draws no focus frame).
Colours are tokens looked up when the theme changes (``ApplicationPaletteChange``), so a switch
needs no rebuild. UI thread only.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFocusEvent,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.services.describe import OverviewRow
from tinyh5.ui.errors import guarded
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.states import IconLabel, severity_role

__all__ = [
    "DISPLAY_TEXT_MAX",
    "ELLIPSIS",
    "FIELDS_EXPANDED_MAX",
    "FIELDS_VIEW_LINES",
    "LRM",
    "ZWSP",
    "FieldsBlock",
    "LinkLabel",
    "OverviewSection",
    "TokenLabel",
    "breakable",
    "elide_middle",
    "fit_to_current",
    "left_to_right",
    "paint_focus_ring",
    "unbreakable",
]

#: A compound's Fields block starts expanded when the type has at most this many members.
FIELDS_EXPANDED_MAX: Final = 20
#: Visible lines of the Fields view before it scrolls.
FIELDS_VIEW_LINES: Final = 12
_MORE_PREFIX: Final = "… "
#: Zero-width space: a line-break opportunity that is not shown.
ZWSP: Final = "\u200b"
#: Left-to-right mark: makes a paragraph left-to-right whatever its first strong character.
LRM: Final = "\u200e"
#: Longest run without a break opportunity: 12 data-font characters are about 87 px, inside
#: the value column of the narrowest (260 px) Inspector, 105 px next to its longest label
#: (measured; 16 characters left two zoo.h5 objects 11 px too wide there).
_BREAK_RUN: Final = 12
_LONG_RUN: Final = re.compile(rf"[^\s/\u200b]{{{_BREAK_RUN}}}")
#: Longest value a word-wrapped label shows in full. Measured offscreen (wave-4 integration):
#: one layout pass of a word-wrapped data-font label costs 0.8 ms at 200 characters, 3.4-4.0 ms
#: at 1,000 and 16-19 ms at 5,039, and a selection lays each value out several times.
DISPLAY_TEXT_MAX: Final = 400
ELLIPSIS: Final = "…"


def elide_middle(text: str, max_chars: int | None = None) -> str:
    """``text`` if it has at most ``max_chars`` characters (default ``DISPLAY_TEXT_MAX``, read
    at call time), else its first third and its end around ``ELLIPSIS`` (at most ``max_chars``
    characters). A path is cut at component boundaries where it can be:
    ``/deep/l0/…/l1023/leaf``."""
    if max_chars is None:
        max_chars = DISPLAY_TEXT_MAX
    if len(text) <= max_chars:
        return text
    head_n = max(1, max_chars // 3)
    tail_n = max(1, max_chars - head_n - len(ELLIPSIS))
    head = text[:head_n]
    tail = text[len(text) - tail_n :]
    cut = head.rfind("/")
    if cut > 0:
        head = head[: cut + 1]
    cut = tail.find("/")
    if 0 < cut < len(tail) - 1:
        tail = tail[cut:]
    return head + ELLIPSIS + tail


def breakable(text: str) -> str:
    """``text`` with zero-width spaces after each ``/`` and inside runs of more than
    ``_BREAK_RUN`` characters, so a long path (a 1,024-level path has 5,039 characters [T12])
    wraps instead of widening the panel. :func:`unbreakable` removes them for copying."""
    if len(text) <= _BREAK_RUN and "/" not in text:
        return text
    text = text.replace("/", "/" + ZWSP)
    return _LONG_RUN.sub(lambda m: m.group() + ZWSP, text)


def left_to_right(text: str) -> str:
    """``text`` behind a left-to-right mark, for code-like text (paths, types): laid out
    left-to-right and left-aligned even when it starts with right-to-left characters."""
    return LRM + text


def unbreakable(text: str) -> str:
    """``text`` without the zero-width spaces :func:`breakable` added and the leading
    left-to-right mark of :func:`left_to_right`."""
    text = text.replace(ZWSP, "")
    return text[1:] if text.startswith(LRM) else text


def fit_to_current(stack: QStackedWidget) -> None:
    """Make ``stack`` take the size of its current page only: a ``QStackedWidget`` otherwise
    reserves the largest page's size (an error page would leave a gap under short content).
    Pages that are not current get ``Ignored`` size policies, which ``QStackedLayout`` skips
    for its size hint; its height-for-width asks every page, so the pages are ``StatePane``s,
    which report none while hidden (``tinyh5.ui.widgets.states``)."""

    def apply(_index: int = 0) -> None:
        current = stack.currentWidget()
        for i in range(stack.count()):
            page = stack.widget(i)
            policy = QSizePolicy.Policy.Preferred if page is current else QSizePolicy.Policy.Ignored
            page.setSizePolicy(policy, policy)
            if page is current:
                page.adjustSize()
        stack.updateGeometry()

    stack.currentChanged.connect(apply)
    apply()


def paint_focus_ring(widget: QWidget, color: str) -> None:
    """Paint the 2 px focus ring inside ``widget``'s rect (call from ``paintEvent``)."""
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
        painter.drawRoundedRect(rect, Space.RADIUS / 2, Space.RADIUS / 2)
    finally:
        painter.end()


class TokenLabel(QLabel):
    """A plain-text label whose text colour is a theme token (``role``; ``None``: the palette's
    default), re-applied when the application palette changes. Focusable instances paint the
    focus ring. ``copy_text`` is what its "Copy value" action copies (default: the text)."""

    def __init__(
        self,
        text: str,
        theme: ThemeManager,
        *,
        role: str | None = None,
        secondary: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._role = role
        self._themed: object = None
        self.copy_text: str | None = None
        self.setTextFormat(Qt.TextFormat.PlainText)
        if secondary:
            self.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text
        self.setText(text)
        self._retheme()

    def role(self) -> str | None:
        return self._role

    def set_role(self, role: str | None) -> None:
        self._role = role
        self._themed = None
        self._retheme()

    def color(self) -> str:
        """The text colour now (``#rrggbb``)."""
        if self._role is not None:
            value: str = getattr(self._theme.tokens, self._role)
            return value
        return self.palette().color(self.foregroundRole()).name()

    def _retheme(self) -> None:
        tokens = self._theme.tokens
        if self._role is None or self._themed is tokens:
            return
        self._themed = tokens
        pal = QPalette(self.palette())
        color = QColor(getattr(tokens, self._role))
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            pal.setColor(group, QPalette.ColorRole.WindowText, color)
        self.setPalette(pal)

    def event(self, e: QEvent) -> bool:
        try:
            # A theme switch arrives as one of these (posted, next event-loop pass); the token
            # object identity guards against the PaletteChange that setPalette() itself sends.
            if e.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
                self._retheme()
        except Exception:
            log_override_error(self, "event")
        return super().event(e)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        try:
            super().paintEvent(event)
            if self.hasFocus() and self.focusPolicy() != Qt.FocusPolicy.NoFocus:
                paint_focus_ring(self, self._theme.tokens.focus_ring)
        except Exception:
            log_override_error(self, "paintEvent")

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            # Ctrl+C (Cmd+C on macOS) copies the selection without the break hints.
            if (
                event.key() == Qt.Key.Key_C
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier
                and self.hasSelectedText()
            ):
                clipboard = QGuiApplication.clipboard()
                if clipboard is not None:
                    clipboard.setText(unbreakable(self.selectedText()))
                event.accept()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)


class LinkLabel(TokenLabel):
    """A keyboard-reachable link: ``accent_fg``, underlined, ``StrongFocus``; Enter, Return,
    Space or a left click emits ``activated(target)``."""

    activated = Signal(str)

    def __init__(
        self, text: str, target: str, theme: ThemeManager, parent: QWidget | None = None
    ) -> None:
        super().__init__(text, theme, role="accent_fg", parent=parent)
        self.target = target
        font = QFont(self.font())
        font.setUnderline(True)
        self.setFont(font)
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.LinksAccessibleByKeyboard
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
            | Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(f"Go to {target}")
        self.setAccessibleDescription(text)
        self.setToolTip(f"Go to {target}")
        self._press: QPoint | None = None

    def set_link_font(self, font: QFont) -> None:
        """Use ``font`` (for example the data font), keeping the underline: a link is always
        underlined."""
        f = QFont(font)
        f.setUnderline(True)
        self.setFont(f)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                event.accept()
                self.activated.emit(self.target)
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        try:
            if event.button() == Qt.MouseButton.LeftButton:
                self._press = event.position().toPoint()
        except Exception:
            log_override_error(self, "mousePressEvent")
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        try:
            press, self._press = self._press, None
            pos = event.position().toPoint()
            if (
                event.button() == Qt.MouseButton.LeftButton
                and press is not None
                and self.rect().contains(pos)
                and not self.hasSelectedText()
            ):
                super().mouseReleaseEvent(event)
                self.activated.emit(self.target)
                return
        except Exception:
            log_override_error(self, "mouseReleaseEvent")
        super().mouseReleaseEvent(event)

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.update()


class FieldsBlock(QWidget):
    """A compound type's members: chevron toggle, the first lines of ``DtypeInfo.long`` in a
    read-only data-font view, then "… N more fields" and "Show all" when clipped."""

    showAllRequested = Signal(object)  # (title, full text)  # noqa: N815

    def __init__(
        self,
        row: OverviewRow,
        theme: ThemeManager,
        data_font: QFont,
        *,
        expanded: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._full = row.full if row.full is not None else row.value
        lines = row.value.split("\n")
        more: str | None = None
        if row.full is not None and lines and lines[-1].startswith(_MORE_PREFIX):
            more = lines.pop()
        header_text = lines[0] if lines else ""
        self._header = header_text

        self._toggle = QToolButton(self)
        self._toggle.setCheckable(True)
        self._toggle.setAutoRaise(True)
        self._toggle.setIconSize(QSize(Space.ICON, Space.ICON))
        self._toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._toggle.setText(header_text)
        self._toggle.setFont(data_font)
        self._toggle.setToolTip(header_text)
        self._toggle.setAccessibleDescription(header_text)
        # The text is shortened to the block's width (resizeEvent), so the toggle must not ask
        # for its whole text's width: "compound (2,340 fields, ...)" made the Inspector scroll.
        self._toggle.setMinimumWidth(Space.ICON + 3 * Space.S1)
        self._toggle.toggled.connect(self._set_expanded)
        self._icons = theme.icons

        self.view = QPlainTextEdit(self)
        self.view.setReadOnly(True)
        self.view.setFont(data_font)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.view.setPlainText("\n".join(lines[1:]))
        self.view.setAccessibleName("Fields")
        line = self.view.fontMetrics().lineSpacing()
        shown = max(1, min(FIELDS_VIEW_LINES, len(lines) - 1))
        self.view.setFixedHeight(shown * line + 2 * Space.S1)

        self.more_label = TokenLabel(more or "", theme, secondary=True, parent=self)
        self.more_label.setVisible(more is not None)
        self.show_all: LinkLabel | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(Space.HALF)
        layout.addWidget(self._toggle, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.view)
        foot = QHBoxLayout()
        foot.setContentsMargins(0, 0, 0, 0)
        foot.setSpacing(Space.S1)
        foot.addWidget(self.more_label)
        if more is not None:
            self.show_all = LinkLabel("Show all", "fields", theme, self)
            self.show_all.setAccessibleName("Show all fields")
            self.show_all.setToolTip("Show every field in a window")
            self.show_all.activated.connect(self._show_all)
            foot.addWidget(self.show_all)
        foot.addStretch(1)
        self._foot = QWidget(self)
        self._foot.setLayout(foot)
        layout.addWidget(self._foot)
        self._toggle.setChecked(expanded)
        self._set_expanded(expanded)

    def expanded(self) -> bool:
        return self._toggle.isChecked()

    def toggle_button(self) -> QToolButton:
        return self._toggle

    def full_text(self) -> str:
        return self._full

    def header_text(self) -> str:
        """The type's first line (the toggle shows it, shortened to fit)."""
        return self._header

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        try:
            fm = QFontMetrics(self._toggle.font())
            chrome = self._toggle.sizeHint().width() - fm.horizontalAdvance(self._toggle.text())
            room = max(0, self.width() - chrome)
            shown = fm.elidedText(self._header, Qt.TextElideMode.ElideRight, room)
            if shown != self._toggle.text():
                self._toggle.setText(shown)
        except Exception:
            log_override_error(self, "resizeEvent")
        super().resizeEvent(event)

    @guarded
    def _set_expanded(self, expanded: bool) -> None:
        self.view.setVisible(expanded)
        self._foot.setVisible(expanded)
        self._toggle.setIcon(self._icons.icon("chevron_down" if expanded else "chevron_right"))
        self._toggle.setAccessibleName("Hide fields" if expanded else "Show fields")

    @guarded
    def _show_all(self, _target: str) -> None:
        self.showAllRequested.emit(("Fields", self._full))


def _is_fields(row: OverviewRow) -> bool:
    """A compound type's members, shown in a :class:`FieldsBlock`."""
    return row.label == "Fields" and row.mono and "\n" in row.value


def _is_plain(row: OverviewRow) -> bool:
    """A value that one :class:`TokenLabel` shows: no link, no hint, no severity, no block."""
    return row.link is None and not row.hint and row.severity == "normal" and not _is_fields(row)


def _shown(row: OverviewRow) -> str:
    """The value as its label shows it (:func:`breakable`, :func:`elide_middle`)."""
    return left_to_right(breakable(elide_middle(row.value))) if row.mono else row.value


class OverviewSection(QWidget):
    """Label | value grid of :class:`OverviewRow`s (:meth:`set_rows`)."""

    linkActivated = Signal(str)  # object path  # noqa: N815
    showAllRequested = Signal(object)  # (title, full text)  # noqa: N815

    def __init__(
        self, theme: ThemeManager, data_font: QFont, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._data_font = data_font
        self._rows: tuple[OverviewRow, ...] = ()
        self._expanded = True
        self._labels: list[TokenLabel] = []
        self._values: list[QWidget] = []
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(Space.S2)
        self._grid.setVerticalSpacing(Space.HALF)
        self._grid.setColumnStretch(1, 1)
        self._menu = QMenu(self)
        self._copy_action = QAction("Copy value", self._menu)
        self._copy_action.triggered.connect(self._copy_target)
        self._menu.addAction(self._copy_action)
        self._menu_target: TokenLabel | None = None

    # -- API ------------------------------------------------------------------------------------
    def rows(self) -> tuple[OverviewRow, ...]:
        return self._rows

    def set_rows(self, rows: Sequence[OverviewRow], *, fields_members: int | None = None) -> None:
        """Show ``rows`` instead of the previous ones. Up to the first row that needs a widget of
        another kind, the rows keep their widgets, and a plain value is replaced in its label;
        the rows from there on are built anew (new widgets come last in the Tab and the reading
        order). All of it takes one layout pass. ``fields_members`` is the number of top-level
        members of a compound type: its Fields block starts expanded when it has at most
        ``FIELDS_EXPANDED_MAX``."""
        before, self._rows = self._rows, tuple(rows)
        expanded = fields_members is None or fields_members <= FIELDS_EXPANDED_MAX
        same_fields = expanded == self._expanded
        self._expanded = expanded
        if self._rows == before and same_fields:
            return
        self._menu_target = None
        # Every child shown in a visible parent activates the parent's layout: 18 rows were laid
        # out 36 times. A disabled layout waits, and the rows are laid out once, after the last.
        self._grid.setEnabled(False)
        try:
            self._keep(len(self._rows))
            for i, row in enumerate(self._rows):
                if i < len(self._values):
                    if before[i] == row and (same_fields or not _is_fields(row)):
                        continue
                    if self._set_plain(i, before[i], row):
                        continue
                    self._keep(i)
                self._add(i, row)
        finally:
            self._grid.setEnabled(True)
            self._grid.invalidate()
        self._lay_out()

    def value_widget(self, label: str) -> QWidget | None:
        """The value widget of the first row labelled ``label`` (tests and the panel)."""
        for row, widget in zip(self._rows, self._values, strict=True):
            if row.label == label:
                return widget
        return None

    def value_text(self, label: str) -> str | None:
        """The value of the first row labelled ``label``."""
        for row in self._rows:
            if row.label == label:
                return row.value
        return None

    def links(self) -> list[LinkLabel]:
        return [w for w in self.findChildren(LinkLabel) if w.target != "fields"]

    # -- building -------------------------------------------------------------------------------
    def _lay_out(self) -> None:
        """Lay out the rows, then what is around the section, now (as Qt does when it shows a
        child). Left to the event loop, the rows stood in the section's old height, none at first,
        until its parents made room in a later pass."""
        widget: QWidget | None = self
        while widget is not None and widget.isVisible():
            layout = widget.layout()
            if layout is None:
                return
            layout.activate()
            widget = None if widget.isWindow() else widget.parentWidget()

    def _keep(self, count: int) -> None:
        """Remove the rows after the first ``count``."""
        while len(self._values) > count:
            for widget in (self._labels.pop(), self._values.pop()):
                self._grid.removeWidget(widget)
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _add(self, i: int, row: OverviewRow) -> None:
        """Build ``row``, the last one so far. Its widgets are shown now: the grid would show
        them later, when the layout is enabled again."""
        label = TokenLabel(row.label, self._theme, secondary=True, parent=self)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._grid.addWidget(label, i, 0, Qt.AlignmentFlag.AlignTop)
        label.show()
        self._labels.append(label)
        value = self._value_widget(row, expanded=self._expanded)
        self._grid.addWidget(value, i, 1)
        value.show()
        self._values.append(value)

    def _set_plain(self, i: int, old: OverviewRow, row: OverviewRow) -> bool:
        """Show ``row`` in the widgets of ``old``, row ``i``; False when one of the two needs
        another kind of widget."""
        value = self._values[i]
        if not (_is_plain(old) and _is_plain(row) and old.mono == row.mono):
            return False
        if not isinstance(value, TokenLabel):
            return False
        self._labels[i].setText(row.label)
        self._fill(value, row)
        return True

    def _fill(self, label: TokenLabel, row: OverviewRow) -> None:
        """``row``'s value in its label: the text shown, copied and read out."""
        label.setText(_shown(row))
        label.copy_text = row.full if row.full is not None else row.value
        label.setAccessibleName(row.label)
        label.setAccessibleDescription(row.value)

    def _value_widget(self, row: OverviewRow, *, expanded: bool) -> QWidget:
        if _is_fields(row):
            block = FieldsBlock(row, self._theme, self._data_font, expanded=expanded, parent=self)
            block.showAllRequested.connect(self.showAllRequested)
            return block
        role = severity_role(row.severity) if row.severity != "normal" else None
        shown = _shown(row)
        main: TokenLabel
        if row.link:
            link = LinkLabel(shown, row.link, self._theme, self)
            link.activated.connect(self.linkActivated)
            main = link
        else:
            main = TokenLabel(shown, self._theme, role=role, parent=self)
            main.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
        main.setWordWrap(True)
        if isinstance(main, LinkLabel):
            main.set_link_font(self._data_font if row.mono else main.font())
        elif row.mono:
            main.setFont(self._data_font)
        self._fill(main, row)
        main.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        main.customContextMenuRequested.connect(lambda pos, w=main: self._show_menu(w, pos))
        if row.severity == "normal" and not row.hint:
            return main
        box = QWidget(self)
        outer = QVBoxLayout(box)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(Space.HALF)
        if role is not None:
            icon = IconLabel(self._theme.icons, "warning", role, Space.ICON, box)
            icon.set_icon("error" if row.severity == "error" else "warning", role)
            line.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)
        main.setParent(box)
        line.addWidget(main, 1)
        outer.addLayout(line)
        if row.hint:
            hint = TokenLabel(row.hint, self._theme, secondary=True, parent=box)
            hint.setWordWrap(True)
            hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            hint.setAccessibleName(f"{row.label} note")
            outer.addWidget(hint)
        return box

    # -- context menu ---------------------------------------------------------------------------
    @guarded
    def _show_menu(self, widget: TokenLabel, pos: QPoint) -> None:
        self._menu_target = widget
        self._menu.popup(widget.mapToGlobal(pos))  # popup(), never exec() (no modal loop)

    @guarded
    def _copy_target(self, _checked: bool = False) -> None:
        widget = self._menu_target
        if widget is None:
            return
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(widget.copy_text if widget.copy_text is not None else widget.text())

    def copy_value(self, label: str) -> bool:
        """Copy the value of the row labelled ``label`` (the "Copy value" action); False when
        there is no such row."""
        widget = self.value_widget(label)
        if widget is None:
            return False
        target = widget if isinstance(widget, TokenLabel) else widget.findChild(TokenLabel)
        if isinstance(widget, FieldsBlock):
            text = widget.full_text()
        elif target is not None:
            text = target.copy_text if target.copy_text is not None else target.text()
        else:
            return False
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        return True

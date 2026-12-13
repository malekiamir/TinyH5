"""Designed panel states: empty, loading (skeletons after a delay), error, and the stack of them.

Every panel that can be empty, loading or failed puts its content in a ``StatePage``:

* ``show_content()``, ``show_empty()``, ``show_error(p)`` switch at once;
* ``show_loading()`` switches only if nothing else was shown within ``LOADING_DELAY_MS``
  (120 ms), so fast answers never flash a placeholder, and slow ones show skeleton rows, never
  a spinner.

``ErrorState`` presents an error as text, never as an icon or tooltip alone: icon, title,
message, hint, one button per action, a collapsed "Details" text and a "Copy" button. It takes
any object with the attributes of ``tinyh5.ui.errors.Presentation`` (``PresentationLike``). Its
buttons sit in a :class:`FlowLayout`, so they wrap onto more rows in a narrow pane: in one row
the four buttons of a failed open needed about 400 px, and the 320 px Inspector scrolled
sideways with Copy out of view. Its title, message and hint are shown with break opportunities
(:func:`wrappable`) after each ``/`` and inside runs of more than 12 characters: a quoted file
name of 25 characters ("Cannot open 'bad_truncated_noopen.h5'") made the error 291 px wide, so
at the default layout of a 796 px window the Inspector scrolled sideways by 51 px (M5b wave 3
gate). ``title()``, ``message()``, ``hint()``, the accessible texts and Copy keep the text as
given.

The pages are :class:`StatePane`s (panels use one for their content too): a hidden pane reports
no height-for-width. ``QStackedLayout.heightForWidth`` takes the largest of all its pages,
hidden ones included and whatever their size policy, so once a tall error had been shown every
later short content kept its height (the Inspector's Overview rows then started 63-159 px
down, measured in review).

UI thread only. Colours come from the theme at paint time or from palette roles, so a theme
switch needs no rebuild.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final, Literal, Protocol

import shiboken6
from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QFont,
    QGuiApplication,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPalette,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
    QWidgetItem,
)

from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import fallback_data_font
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import TOKEN_NAMES, Space, Type
from tinyh5.ui.widgets.skeleton import SkeletonRows

#: A requested loading page appears only if nothing else was shown within this delay (ms).
LOADING_DELAY_MS: Final = 120
#: Visible lines of the expanded Details text before it scrolls.
DETAILS_LINES: Final = 12
#: The action id whose handler is the Copy button itself (contract 4.11, 7.5).
COPY_DETAILS: Final = "copy_details"
#: Zero-width space: a line-break opportunity that is not shown.
_ZWSP: Final = "\u200b"
#: Longest run of an error text without a break opportunity: the Inspector's values use the
#: same 12 characters (``tinyh5.ui.inspector.overview.breakable``, which imports this module).
_BREAK_RUN: Final = 12
_LONG_RUN: Final = re.compile(rf"[^\s/{_ZWSP}]{{{_BREAK_RUN}}}")


def wrappable(text: str) -> str:
    """``text`` with zero-width spaces after each ``/`` and inside runs of more than 12
    characters, so a long file name or path in an error wraps instead of widening its pane."""
    if len(text) <= _BREAK_RUN and "/" not in text:
        return text
    text = text.replace("/", "/" + _ZWSP)
    return _LONG_RUN.sub(lambda m: m.group() + _ZWSP, text)


class _WrappableLabel(QLabel):
    """A label showing :func:`wrappable` text: Ctrl+C (Cmd+C on macOS) copies its selection
    without the break opportunities, as the Inspector's values do (``TokenLabel``)."""

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        try:
            if (
                event.key() == Qt.Key.Key_C
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier
                and self.hasSelectedText()
            ):
                clipboard = QGuiApplication.clipboard()
                if clipboard is not None:
                    clipboard.setText(self.selectedText().replace(_ZWSP, ""))
                event.accept()
                return
        except Exception:
            log_override_error(self, "keyPressEvent")
        super().keyPressEvent(event)


StateName = Literal["content", "loading", "empty", "error"]


class PresentationLike(Protocol):
    """The attributes of ``tinyh5.ui.errors.Presentation`` that ``ErrorState`` reads."""

    @property
    def title(self) -> str: ...
    @property
    def message(self) -> str: ...
    @property
    def hint(self) -> str | None: ...
    @property
    def severity(self) -> str: ...  # "warning" | "error"
    @property
    def icon(self) -> str: ...  # icon name
    @property
    def actions(self) -> Sequence[tuple[str, str]]: ...  # (action id, label)
    @property
    def details(self) -> str: ...
    @property
    def copy_text(self) -> str: ...


def scaled_font(base: QFont, delta_pt: float) -> QFont:
    """``base`` enlarged by ``delta_pt`` points (pixel-sized fonts: the equivalent pixels)."""
    f = QFont(base)
    if f.pointSizeF() > 0:
        f.setPointSizeF(max(1.0, f.pointSizeF() + delta_pt))
    elif f.pixelSize() > 0:
        f.setPixelSize(max(1, f.pixelSize() + round(delta_pt * 4 / 3)))
    return f


def severity_role(severity: str) -> str:
    """Colour token of a severity's icon and title: ``error``, ``warning`` or ``accent_fg``."""
    if severity == "error":
        return "error"
    if severity == "warning":
        return "warning"
    return "accent_fg"


class IconLabel(QWidget):
    """A monochrome icon tinted with a colour token looked up at paint time (theme-proof)."""

    def __init__(
        self,
        icons: IconSet,
        name: str,
        role: str = "icon",
        size: int = Space.ICON,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icons = icons
        self._name, self._role = name, role
        self.setFixedSize(size, size)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def icon_name(self) -> str:
        return self._name

    def role(self) -> str:
        return self._role

    def set_icon(self, name: str, role: str | None = None) -> None:
        """Show ``name`` (tinted ``role`` if given); unknown names or roles raise at once."""
        if not self._icons.has(name):
            raise KeyError(f"unknown icon {name!r}")
        if role is not None and role not in TOKEN_NAMES:
            raise ValueError(f"unknown colour token {role!r}")
        self._name = name
        if role is not None:
            self._role = role
        self.update()

    def color(self) -> str:
        """The colour the icon paints with now."""
        t = self._icons.tokens
        color: str = t.disabled_text if not self.isEnabled() else getattr(t, self._role)
        return color

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            if not self._icons.has(self._name):
                return
            painter = QPainter(self)
            try:
                pm = self._icons.pixmap(
                    self._name, self.color(), self.size(), self.devicePixelRatioF()
                )
                painter.drawPixmap(0, 0, pm)
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")


class FlowLayout(QLayout):
    """Widgets left to right, wrapping onto further rows when the width runs out (Qt's flow
    layout example). Its minimum width is that of its widest widget, and it reports the height
    the rows need for a width. Each widget keeps its size hint; hidden ones take no room.

    Widgets go in and out through :meth:`add_widget`, :meth:`insert_widget` and
    :meth:`remove_widget`; the layout owns the items it creates for them."""

    def __init__(self, parent: QWidget | None = None, *, spacing: int = Space.S1) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self.setSpacing(spacing)

    # -- API ------------------------------------------------------------------------------------
    def add_widget(self, widget: QWidget) -> None:
        self.insert_widget(len(self._items), widget)

    def insert_widget(self, index: int, widget: QWidget) -> None:
        """Put ``widget`` at position ``index`` (clamped to the ends)."""
        self.addChildWidget(widget)
        self._items.insert(max(0, min(index, len(self._items))), QWidgetItem(widget))
        self.invalidate()

    def remove_widget(self, widget: QWidget) -> None:
        """Take ``widget`` out of the layout (the widget itself is left alone)."""
        before = len(self._items)
        self._items = [item for item in self._items if item.widget() is not widget]
        if len(self._items) != before:
            self.invalidate()

    # -- QLayout --------------------------------------------------------------------------------
    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        try:
            self._items.append(item)
        except Exception:
            log_override_error(self, "addItem")

    def count(self) -> int:
        try:
            return len(self._items)
        except Exception:
            log_override_error(self, "count")
            return 0

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        try:
            return self._items[index] if 0 <= index < len(self._items) else None
        except Exception:
            log_override_error(self, "itemAt")
            return None

    def takeAt(self, index: int) -> QLayoutItem | None:  # type: ignore[override]  # noqa: N802
        # Qt takes a null item for "no such index"; the PySide6 stub does not allow None
        try:
            return self._items.pop(index) if 0 <= index < len(self._items) else None
        except Exception:
            log_override_error(self, "takeAt")
            return None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        try:
            return self._arrange(QRect(0, 0, width, 0), apply=False)
        except Exception:
            log_override_error(self, "heightForWidth")
            return -1

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        try:
            super().setGeometry(rect)
            self._arrange(rect, apply=True)
        except Exception:
            log_override_error(self, "setGeometry")

    def sizeHint(self) -> QSize:  # noqa: N802
        """One row of every visible widget."""
        try:
            sizes = self._sizes()
            m = self.contentsMargins()
            width = sum(s.width() for s in sizes) + self._gap() * max(0, len(sizes) - 1)
            height = max((s.height() for s in sizes), default=0)
            return QSize(width + m.left() + m.right(), height + m.top() + m.bottom())
        except Exception:
            log_override_error(self, "sizeHint")
            return QSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        """The widest visible widget (and the tallest)."""
        try:
            sizes = self._sizes()
            m = self.contentsMargins()
            width = max((s.width() for s in sizes), default=0)
            height = max((s.height() for s in sizes), default=0)
            return QSize(width + m.left() + m.right(), height + m.top() + m.bottom())
        except Exception:
            log_override_error(self, "minimumSize")
            return QSize()

    # -- internals ------------------------------------------------------------------------------
    def _gap(self) -> int:
        gap = self.spacing()
        return gap if gap >= 0 else Space.S1

    def _sizes(self) -> list[QSize]:
        return [
            item.sizeHint().expandedTo(item.minimumSize())
            for item in self._items
            if not item.isEmpty()
        ]

    def _arrange(self, rect: QRect, *, apply: bool) -> int:
        """Place the visible items in rows inside ``rect`` (only measure unless ``apply``);
        the height used, margins included."""
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        gap = self._gap()
        x, y, row_height = area.x(), area.y(), 0
        for item in self._items:
            if item.isEmpty():
                continue
            size = item.sizeHint().expandedTo(item.minimumSize())
            if x > area.x() and x + size.width() > area.x() + area.width():
                x = area.x()
                y += row_height + gap
                row_height = 0
            if apply:
                item.setGeometry(QRect(QPoint(x, y), size))
            x += size.width() + gap
            row_height = max(row_height, size.height())
        return y + row_height - rect.y() + m.bottom()


class StatePane(QWidget):
    """A page of a :class:`StatePage`: while hidden it reports no height-for-width, so the
    stack is as tall as its current page only (see the module notes). Panels use one as the
    container of their content page."""

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        try:
            if self.isHidden():
                return -1
        except Exception:
            log_override_error(self, "heightForWidth")
        return super().heightForWidth(width)


class EmptyState(StatePane):
    """Centred icon, title and message (and an optional action button) for an empty panel."""

    def __init__(
        self,
        icon: str,
        title: str,
        message: str = "",
        *,
        icons: IconSet,
        action: QAction | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon = IconLabel(icons, icon, "icon", Space.ICON_LARGE, self)
        self._title = QLabel(self)
        self._title.setFont(scaled_font(self.font(), Type.TITLE_DELTA))
        self._message = QLabel(self)
        self._message.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text
        for label in (self._title, self._message):
            label.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
        self._button: QPushButton | None = None
        self._action = action

        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S3, Space.S3, Space.S3, Space.S3)
        layout.setSpacing(Space.S1)
        layout.addStretch(1)
        layout.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self._title)
        layout.addWidget(self._message)
        if action is not None:
            button = QPushButton(action.text(), self)
            button.clicked.connect(self._trigger)
            action.changed.connect(self._sync_action)
            layout.addSpacing(Space.S1)
            layout.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
            self._button = button
            self._sync_action()
        layout.addStretch(2)
        self.set_text(title, message)

    def title(self) -> str:
        return self._title.text()

    def message(self) -> str:
        return self._message.text()

    def button(self) -> QPushButton | None:
        """The action's button, if the state has an action."""
        return self._button

    def set_text(self, title: str, message: str = "") -> None:
        self._title.setText(title)
        self._message.setText(message)
        self._message.setVisible(bool(message))
        self.setAccessibleName(title)
        self.setAccessibleDescription(message)

    def set_icon(self, name: str) -> None:
        self._icon.set_icon(name)

    def _trigger(self) -> None:
        if self._action is not None and shiboken6.isValid(self._action):
            self._action.trigger()

    def _sync_action(self) -> None:
        if self._action is None or self._button is None or not shiboken6.isValid(self._action):
            return
        self._button.setText(self._action.text())
        self._button.setEnabled(self._action.isEnabled())
        self._button.setVisible(self._action.isVisible())


class LoadingState(StatePane):
    """Skeleton rows (``SkeletonRows``), top aligned; never a spinner."""

    def __init__(
        self, rows: int = 6, *, theme: ThemeManager, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.skeleton = SkeletonRows(rows, theme=theme, parent=self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, Space.S1, 0, Space.S1)
        layout.setSpacing(0)
        layout.addWidget(self.skeleton)
        layout.addStretch(1)
        self.setAccessibleName("Loading")


class ErrorState(StatePane):
    """An error as text: icon, title, message, hint, action buttons, Details and Copy.

    ``actionTriggered(id)`` is emitted for each action button. The Copy button copies
    ``copy_text``; when the presentation offers ``copy_details``, Copy carries that action's
    label and also emits ``actionTriggered("copy_details")`` (one button, not two). The
    buttons wrap onto more rows when the state is narrow (:class:`FlowLayout`).
    """

    actionTriggered = Signal(str)  # action id  # noqa: N815

    def __init__(
        self,
        *,
        icons: IconSet,
        theme: ThemeManager,
        data_font: QFont | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icons, self._theme = icons, theme
        self._presentation: PresentationLike | None = None
        self._copy_text = ""
        self._copy_emits = False

        self._icon = IconLabel(icons, "error", "error", Space.ICON_LARGE, self)
        self._title = _WrappableLabel(self)
        self._title.setFont(scaled_font(self.font(), Type.TITLE_DELTA))
        self._message = _WrappableLabel(self)
        self._hint = _WrappableLabel(self)
        self._hint.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text
        for label in (self._title, self._message, self._hint):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

        self._details_button = QPushButton("Details", self)
        self._details_button.setCheckable(True)
        self._details_button.setIcon(icons.icon("chevron_right"))
        self._details_button.toggled.connect(self._set_details_visible)
        self._copy_button = QPushButton("Copy", self)
        self._copy_button.setIcon(icons.icon("copy"))
        self._copy_button.clicked.connect(self.copy)

        self._details = QPlainTextEdit(self)
        self._details.setReadOnly(True)
        self._details.setFont(data_font if data_font is not None else fallback_data_font())
        self._details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._details.setAccessibleName("Error details")
        self._details.setVisible(False)
        line = self._details.fontMetrics().lineSpacing()
        self._details.setMaximumHeight(DETAILS_LINES * line + 2 * Space.S1)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(Space.S1)
        header.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self._title, 1)

        self._buttons = FlowLayout(spacing=Space.S1)
        self._buttons.setContentsMargins(0, Space.HALF, 0, 0)
        self._action_buttons: list[QPushButton] = []
        self._buttons.add_widget(self._details_button)
        self._buttons.add_widget(self._copy_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(Space.S3, Space.S3, Space.S3, Space.S3)
        layout.setSpacing(Space.S1)
        layout.addLayout(header)
        layout.addWidget(self._message)
        layout.addWidget(self._hint)
        layout.addLayout(self._buttons)
        layout.addWidget(self._details)
        layout.addStretch(1)
        self.setAccessibleName("Error")

    # -- content --------------------------------------------------------------------------------
    def presentation(self) -> PresentationLike | None:
        return self._presentation

    def set_presentation(self, p: PresentationLike) -> None:
        """Show ``p``; the Details text starts collapsed."""
        self._presentation = p
        role = severity_role(p.severity)
        name = p.icon if self._icons.has(p.icon) else ("warning" if role == "warning" else "error")
        self._icon.set_icon(name, role)
        self._title.setText(wrappable(p.title))
        self._message.setText(wrappable(p.message))
        self._message.setVisible(bool(p.message))
        self._hint.setText(wrappable(p.hint or ""))
        self._hint.setVisible(bool(p.hint))
        self._details.setPlainText(p.details)
        self._details_button.setVisible(bool(p.details))
        self._details_button.setChecked(False)
        self._set_details_visible(False)
        self._copy_text = p.copy_text

        for button in self._action_buttons:
            self._buttons.remove_widget(button)
            button.hide()
            button.deleteLater()
        self._action_buttons = []
        self._copy_emits = False
        self._copy_button.setText("Copy")
        index = 0
        for action_id, label in p.actions:
            if action_id == COPY_DETAILS:
                self._copy_emits = True
                self._copy_button.setText(label)
                continue
            button = QPushButton(label, self)
            button.setObjectName(f"action:{action_id}")
            button.clicked.connect(lambda _checked=False, a=action_id: self._emit_action(a))
            self._buttons.insert_widget(index, button)
            self._action_buttons.append(button)
            index += 1
        self.setAccessibleName(p.title or "Error")
        self.setAccessibleDescription(" ".join(x for x in (p.message, p.hint or "") if x))

    def title(self) -> str:
        """The title as given (the label shows it with break opportunities)."""
        return self._title.text().replace(_ZWSP, "")

    def message(self) -> str:
        return self._message.text().replace(_ZWSP, "")

    def hint(self) -> str:
        return self._hint.text().replace(_ZWSP, "")

    def action_buttons(self) -> list[QPushButton]:
        """The buttons of the presentation's actions, in order (Details and Copy excluded)."""
        return list(self._action_buttons)

    def details_button(self) -> QPushButton:
        return self._details_button

    def copy_button(self) -> QPushButton:
        return self._copy_button

    def details_widget(self) -> QPlainTextEdit:
        return self._details

    def details_visible(self) -> bool:
        return not self._details.isHidden()

    def set_details_visible(self, visible: bool) -> None:
        self._details_button.setChecked(visible)  # toggled -> _set_details_visible

    def copy(self) -> None:
        """Put ``copy_text`` on the clipboard (and emit ``copy_details`` when offered)."""
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._copy_text)
        if self._copy_emits:
            self._emit_action(COPY_DETAILS)

    # -- internals ------------------------------------------------------------------------------
    def _set_details_visible(self, visible: bool) -> None:
        self._details.setVisible(visible)
        self._details_button.setIcon(
            self._icons.icon("chevron_down" if visible else "chevron_right")
        )

    def _emit_action(self, action_id: str) -> None:
        self.actionTriggered.emit(action_id)


class StatePage(QStackedWidget):
    """Content | loading | empty | error, with the loading page delayed by ``LOADING_DELAY_MS``.

    ``stateChanged(name)`` is emitted when the visible page changes; ``actionTriggered(id)``
    forwards the error page's actions.
    """

    actionTriggered = Signal(str)  # noqa: N815
    stateChanged = Signal(str)  # noqa: N815

    def __init__(
        self,
        content: QWidget,
        *,
        icons: IconSet,
        theme: ThemeManager,
        empty: EmptyState | None = None,
        loading: QWidget | None = None,
        data_font: QFont | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.content = content
        self.empty_state = empty if empty is not None else EmptyState("info", "", icons=icons)
        self.loading_state = loading if loading is not None else LoadingState(theme=theme)
        self.error_state = ErrorState(icons=icons, theme=theme, data_font=data_font)
        self.error_state.actionTriggered.connect(self.actionTriggered)
        self._pages: dict[StateName, QWidget] = {
            "content": content,
            "loading": self.loading_state,
            "empty": self.empty_state,
            "error": self.error_state,
        }
        for page in self._pages.values():
            self.addWidget(page)
        self._state: StateName = "content"
        self.setCurrentWidget(content)
        self._delay = QTimer(self)
        self._delay.setSingleShot(True)
        # Precise: a coarse timer may fire up to 5 % early, and the delay is a lower bound.
        self._delay.setTimerType(Qt.TimerType.PreciseTimer)
        self._delay.timeout.connect(self._loading_due)

    def state(self) -> StateName:
        """The page visible now (a pending loading request does not count)."""
        return self._state

    def loading_pending(self) -> bool:
        """True while a ``show_loading()`` waits for its delay."""
        return self._delay.isActive()

    def show_content(self) -> None:
        self._switch("content")

    def show_loading(self) -> None:
        """Show the loading page if no other page is shown within ``LOADING_DELAY_MS``."""
        if self._state == "loading" or self._delay.isActive():
            return
        self._delay.start(LOADING_DELAY_MS)

    def show_empty(self) -> None:
        self._switch("empty")

    def show_error(self, p: PresentationLike) -> None:
        self.error_state.set_presentation(p)
        self._switch("error")

    def _switch(self, state: StateName) -> None:
        self._delay.stop()
        changed = state != self._state
        self._state = state
        self.setCurrentWidget(self._pages[state])
        if changed:
            self.stateChanged.emit(state)

    def _loading_due(self) -> None:
        try:
            self._switch("loading")
        except Exception:
            log_override_error(self, "_loading_due")

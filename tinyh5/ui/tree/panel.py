"""The tree panel: filter field, tree view and footer status line (contract 4.6). UI thread.

The view sits in a ``StatePage``: with no file rows the panel shows the empty state "No files
open" (with an Open button when the window gives it the ``file.open`` action); while a filter
matches nothing it shows ``No loaded names contain "q"`` instead of a blank table. The footer
carries the partial state ("100,000 of 2,000,004 links loaded in /wide"), the filter counts
("12 matches in 20,004 loaded names", plus a note when some groups are not fully loaded) and
the background worker's degraded state.

Tab walks the panel in visual order: the filter field, then the tree. The panel has no focus
proxy: one on the view made Tab skip the filter (Qt resolves the panel's own stop to the
view, and the panel comes before the filter in the focus chain); callers focus ``view`` or
call :meth:`TreePanel.focus_filter`.

Milestone 5b (contract 4.5 #1): while the filter has text and a file is open, a flat button
``searchFileButton`` under the field offers "Search whole file for “q”" (the query clipped to
60 characters, its text elided to the panel's width); clicking it or pressing Shift+Return in
the field emits ``searchRequested(q)`` (the stripped filter text), which the window turns into a
whole-file search. :meth:`TreePanel.set_search_available` follows the background worker (the
search runs there): unavailable, the button is disabled. Tab goes from the field to the button
(when shown), then to the tree.
"""

from __future__ import annotations

import contextlib

import shiboken6
from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QAction, QKeyEvent, QPaintEvent, QPalette
from PySide6.QtWidgets import (
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QVBoxLayout,
    QWidget,
)

from tinyh5.ui.search.model import display_query
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import ui_font
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space, Type
from tinyh5.ui.tree.delegate import TreeDelegate
from tinyh5.ui.tree.filter import FilterController, FilterResult
from tinyh5.ui.tree.model import FlatTreeModel
from tinyh5.ui.tree.view import FlatTreeView
from tinyh5.ui.widgets.states import EmptyState, StatePage, scaled_font

__all__ = [
    "FILTER_INCOMPLETE_NOTE",
    "FILTER_PLACEHOLDER",
    "NO_FILES_MESSAGE",
    "NO_FILES_TITLE",
    "NO_MATCH_MESSAGE",
    "WORKER_STOPPED_NOTE",
    "TreePanel",
    "no_match_title",
    "search_file_name",
    "search_file_text",
]

FILTER_PLACEHOLDER = "Filter loaded names"
NO_FILES_TITLE = "No files open"
NO_FILES_MESSAGE = "Open a file or drop HDF5 files here."
NO_MATCH_MESSAGE = "Only loaded groups are searched."
FILTER_INCOMPLETE_NOTE = "Some groups are not fully loaded; only loaded names are searched."
WORKER_STOPPED_NOTE = "Background work stopped: large groups list only their first links."


def no_match_title(query: str) -> str:
    return f'No loaded names contain "{query}"'


def search_file_text(query: str) -> str:
    """The search button's text: "Search whole file for “{q}”" (``q`` clipped to 60
    characters, contract 5.1's ``{q}``)."""
    return f"Search whole file for “{display_query(query)}”"


def search_file_name(query: str) -> str:
    """The search button's accessible name: "Search whole file for {q}" (5.5)."""
    return f"Search whole file for {display_query(query)}"


class _SearchFileButton(QPushButton):
    """A flat button whose label is elided to its width (``text()`` stays whole) and which
    never widens the sidebar."""

    def sizeHint(self) -> QSize:  # noqa: N802
        hint = super().sizeHint()
        return QSize(min(hint.width(), 8 * Space.S4), hint.height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), Space.S4), hint.height())

    def paintEvent(self, _event: QPaintEvent) -> None:  # noqa: N802
        try:
            painter = QStylePainter(self)
            try:
                option = QStyleOptionButton()
                self.initStyleOption(option)
                contents = self.style().subElementRect(
                    QStyle.SubElement.SE_PushButtonContents, option, self
                )
                room = contents.width()
                if not option.icon.isNull():  # type: ignore[attr-defined]  # PySide6 stub gap
                    room -= option.iconSize.width() + Space.HALF  # type: ignore[attr-defined]
                option.text = self.fontMetrics().elidedText(  # type: ignore[attr-defined]
                    self.text(), Qt.TextElideMode.ElideRight, max(0, room)
                )
                painter.drawControl(QStyle.ControlElement.CE_PushButton, option)
            finally:
                painter.end()
        except Exception:
            log_override_error(self, "paintEvent")


class TreePanel(QWidget):
    """Filter field (+ the whole-file search button) + tree view (in a state page) + footer
    (objectName ``treePanel``). ``searchRequested(q)``: search the whole file for ``q``."""

    searchRequested = Signal(str)  # noqa: N815

    def __init__(
        self,
        model: FlatTreeModel,
        view: FlatTreeView,
        theme: ThemeManager,
        *,
        open_action: QAction | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("treePanel")
        self._model = model
        self._view = view
        self._theme = theme
        icons = theme.icons
        if view.model() is not model:
            view.setModel(model)
        if not isinstance(view.itemDelegate(), TreeDelegate):
            view.setItemDelegate(TreeDelegate(icons, theme, ui_font(), view))

        self.filter_edit = QLineEdit(self)
        self.filter_edit.setObjectName("treeFilter")
        self.filter_edit.setPlaceholderText(FILTER_PLACEHOLDER)
        self.filter_edit.setAccessibleName("Filter tree")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.addAction(icons.icon("filter"), QLineEdit.ActionPosition.LeadingPosition)
        self.filter_edit.installEventFilter(self)
        self.filter_controller = FilterController(model, self.filter_edit)

        self._search_available = True
        self.search_button = _SearchFileButton(self)
        self.search_button.setObjectName("searchFileButton")
        self.search_button.setFlat(True)
        self.search_button.setAutoDefault(False)
        self.search_button.setIcon(icons.icon("search", "accent_fg"))
        self.search_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.search_button.clicked.connect(self._request_search)
        self.search_button.hide()
        self.filter_edit.textChanged.connect(self._sync_search)

        self.empty_state = EmptyState("file", NO_FILES_TITLE, NO_FILES_MESSAGE, icons=icons)
        self.open_button = QPushButton(self.empty_state)
        self.open_button.setObjectName("treeOpenButton")
        self.open_button.clicked.connect(self._trigger_open)
        self.open_button.hide()
        empty_layout = self.empty_state.layout()
        if isinstance(empty_layout, QVBoxLayout):
            # Before the bottom stretch: icon, title, message, then the button.
            empty_layout.insertWidget(
                max(0, empty_layout.count() - 1),
                self.open_button,
                0,
                Qt.AlignmentFlag.AlignHCenter,
            )
        self._open_action: QAction | None = None

        self.state_page = StatePage(view, icons=icons, theme=theme, empty=self.empty_state)
        self.state_page.setObjectName("treeStatePage")

        self.footer = QLabel(self)
        self.footer.setObjectName("treeFooter")
        self.footer.setAccessibleName("Tree status")
        self.footer.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text
        self.footer.setFont(scaled_font(self.font(), Type.SMALL_DELTA))
        self.footer.setWordWrap(True)
        self.footer.setTextFormat(Qt.TextFormat.PlainText)
        self.footer.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(Space.HALF)
        filter_row = QVBoxLayout()
        filter_row.setContentsMargins(Space.S1, Space.S1, Space.S1, 0)
        filter_row.setSpacing(0)
        filter_row.addWidget(self.filter_edit)
        filter_row.addWidget(self.search_button)
        layout.addLayout(filter_row)
        layout.addWidget(self.state_page, 1)
        footer_row = QVBoxLayout()
        footer_row.setContentsMargins(Space.S1, 0, Space.S1, Space.HALF)
        footer_row.setSpacing(0)
        footer_row.addWidget(self.footer)
        layout.addLayout(footer_row)

        # The view joined this window's focus chain when the state page took it, after the
        # panel's own children: put it right after the filter (Tab in visual order).
        QWidget.setTabOrder(self.filter_edit, self.search_button)
        QWidget.setTabOrder(self.search_button, view)
        self.set_open_action(open_action)
        model.rowsInserted.connect(self._refresh)
        model.rowsRemoved.connect(self._refresh)
        model.modelReset.connect(self._refresh)
        model.partialChanged.connect(self._refresh)
        model.fileReady.connect(self._refresh)
        self.filter_controller.resultReady.connect(self._refresh)
        self._refresh()

    # ------------------------------------------------------------------ public API
    def focus_filter(self) -> None:
        """``edit.filter``: focus the filter field with its text selected."""
        self.filter_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.filter_edit.selectAll()

    def set_open_action(self, action: QAction | None) -> None:
        """The ``file.open`` action behind the empty state's button."""
        old = self._open_action
        if old is not None and shiboken6.isValid(old):
            with contextlib.suppress(RuntimeError, TypeError):
                old.changed.disconnect(self._sync_open)
        self._open_action = action
        if action is not None:
            action.changed.connect(self._sync_open)
        self._sync_open()

    def footer_text(self) -> str:
        return self.footer.text()

    def set_search_available(self, on: bool) -> None:
        """The background worker's state: the search button is disabled while it is not
        available (the whole-file search runs there)."""
        self._search_available = bool(on)
        self._sync_search()

    def search_available(self) -> bool:
        return self._search_available

    @property
    def view(self) -> FlatTreeView:
        return self._view

    @property
    def model(self) -> FlatTreeModel:
        return self._model

    # ------------------------------------------------------------------ internals
    def _no_files(self) -> bool:
        return not self._model.files()

    def _sync_open(self) -> None:
        try:
            action = self._open_action
            usable = action is not None and shiboken6.isValid(action)
            if usable and action is not None:
                self.open_button.setText(action.text().replace("&", ""))
                self.open_button.setEnabled(action.isEnabled())
            self.open_button.setVisible(usable and self._no_files())
        except Exception:
            log_override_error(self, "_sync_open")

    def _trigger_open(self) -> None:
        action = self._open_action
        if action is not None and shiboken6.isValid(action):
            action.trigger()

    def _refresh(self, *_args: object) -> None:
        try:
            self._update_state()
            self._update_footer()
            self._sync_search()
        except Exception:
            log_override_error(self, "_refresh")

    def _search_query(self) -> str | None:
        """The filter text to search the whole file for, or None when the button is not
        offered (no text, no file open)."""
        text = self.filter_edit.text().strip()
        if not text or self._no_files():
            return None
        return text

    def _sync_search(self, *_args: object) -> None:
        try:
            query = self._search_query()
            button = self.search_button
            if query is None:
                button.setVisible(False)
                return
            text = search_file_text(query)
            button.setText(text)
            button.setToolTip(text)
            button.setAccessibleName(search_file_name(query))
            button.setEnabled(self._search_available)
            button.setVisible(True)
        except Exception:
            log_override_error(self, "_sync_search")

    def _request_search(self) -> None:
        try:
            query = self._search_query()
            if query is not None and self._search_available:
                self.searchRequested.emit(query)
        except Exception:
            log_override_error(self, "_request_search")

    def _update_state(self) -> None:
        result: FilterResult | None = self.filter_controller.result
        if self._no_files():
            self.empty_state.set_icon("file")
            self.empty_state.set_text(NO_FILES_TITLE, NO_FILES_MESSAGE)
            self._sync_open()
            self.state_page.show_empty()
            return
        self.open_button.setVisible(False)
        if result is not None and self._model.filtering and result.total == 0:
            self.empty_state.set_icon("search")
            message = NO_MATCH_MESSAGE if result.incomplete_nodes > 0 else ""
            self.empty_state.set_text(no_match_title(result.query), message)
            self.state_page.show_empty()
            return
        self.state_page.show_content()

    def _update_footer(self) -> None:
        parts: list[str] = []
        result = self.filter_controller.result
        if result is not None and self._model.filtering:
            parts.append(f"{result.matched:,} matches in {result.scanned_rows:,} loaded names")
            if result.incomplete_nodes > 0:
                parts.append(FILTER_INCOMPLETE_NOTE)
        else:
            partial = self._model.partial_text()
            if partial:
                parts.append(partial)
        if not self._model.worker_available:
            parts.append(WORKER_STOPPED_NOTE)
        text = "\n".join(parts)
        self.footer.setText(text)
        self.footer.setVisible(bool(text))

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        """Shift+Return in the filter field searches the whole file; Down (or Return) moves
        to the tree."""
        try:
            if (
                obj is self.filter_edit
                and event.type() == QEvent.Type.KeyPress
                and isinstance(event, QKeyEvent)
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier
                and self._search_query() is not None
            ):
                self._request_search()
                return True
            if (
                obj is self.filter_edit
                and event.type() == QEvent.Type.KeyPress
                and isinstance(event, QKeyEvent)
                and event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and self._model.rowCount() > 0
            ):
                self._view.setFocus(Qt.FocusReason.OtherFocusReason)
                if not self._view.currentIndex().isValid():
                    self._view.select_flat(0, center=False)
                return True
            return False
        except Exception:
            log_override_error(self, "eventFilter")
            return False

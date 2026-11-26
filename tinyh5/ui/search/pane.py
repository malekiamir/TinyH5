"""``SearchPane``: the Search Results pane under the tree (Milestone 5b contract 4.4.1, 5.1,
6.4), and ``SearchResultDelegate``, its one-line rows. UI thread.

Top to bottom: the query field ("Search names in the whole file", accessible name "Search whole
file") with the Search / Stop button (accessible names "Search" / "Stop search"), the Options
menu ("Search options": "Match Attribute Names", "Match Attribute Text Values", persisted) and
the close button ("Close search results"); the inline message of a query that is too long; the
header (line 1, line 2 and, while a search runs, a thin indeterminate bar ``searchProgress``;
its tooltip names the group being walked); the banners (a cap, the reason a search stopped with
Search Again, unreadable groups with Details and Copy); and the results list ("Search results
list") in a ``StatePage`` whose empty and error pages carry 5.1's states. Every text is 5.1's.

**Rows** (:class:`SearchResultDelegate`): the kind's icon, the name with the matched characters
in the accent colour and bold, the row's suffix (" → soft link", " (cycle)", " · attribute
“units” = K") and, two spaces on, the parent path in secondary text, elided at its start. Rows
have one height (a fixed-size row header, :class:`ResultsView`), font metrics are measured once
per font, a row's texts come from the model's cached
:meth:`~tinyh5.ui.search.model.SearchResultsModel.paint_info`, and no text longer than the cell
can show is measured (a name of a megabyte costs what a short one
does). Inside a selected row the match takes the selection's text colour (weight still marks it,
as in the tree: accent on the inactive selection is under 4.5:1).

**Keys** (6.4; none is a window shortcut). In the field: Return searches (while a search runs it
restarts it), Escape stops a running search or else asks for the tree's focus
(``treeFocusRequested``), Down moves to the list. In the list: Return or Enter shows the result in
the tree and keeps the focus in the list (so Down, Return walks through the results), Escape
returns to the field, Menu or Shift+F10 opens the list's menu ``searchResultsMenu`` ("Show in
Tree", "Copy Path"), Copy copies the selected paths, one per line (the window's Edit > Copy calls
:meth:`SearchPane.copy_selection` too). A plain click on a row shows it in the tree; a click
with Shift or Ctrl/⌘ only selects.

**Buttons of the states.** Search Again (a banner or the failure's [retry]) searches for the
same text again; Restart Background Worker, the failure's Refresh File / Close File / Close
and Go to Enclosing Group are signals the window wires (``restartWorkerRequested``,
``refreshFileRequested(file_id)``, ``closeFileRequested(file_id)``, ``activated`` of the
controller with the file's root).

Colours come from the theme at paint time or from palette roles (the inline error label follows
``ThemeManager.changed``); icons are drawn at the painter's device pixel ratio.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from typing import Final

from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tinyh5.services.describe import display_text
from tinyh5.services.search_types import SEARCH_MAX_RESULTS, SEARCH_VISITED_MAX, StopReason
from tinyh5.ui.errors import (
    CLOSE,
    GOTO_PARENT,
    REFRESH,
    REMOVE,
    RESTART_WORKER,
    RETRY,
    ErrorPresenter,
    Presentation,
)
from tinyh5.ui.search.controller import SearchController, SearchViewState
from tinyh5.ui.search.model import RowPaint, SearchResultsModel, display_query
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.fonts import ui_font
from tinyh5.ui.theme.icons import IconSet
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Palette, Space, Type
from tinyh5.ui.widgets.banner import Banner
from tinyh5.ui.widgets.states import EmptyState, StatePage, scaled_font

__all__ = [
    "ATTR_NAMES_TEXT",
    "ATTR_VALUES_TEXT",
    "CLOSE_TOOLTIP",
    "COPY_PATH_TEXT",
    "DETAILS_SHOWN",
    "FIELD_NAME",
    "FIELD_PLACEHOLDER",
    "LIST_NAME",
    "NO_FILE_MESSAGE",
    "NO_FILE_TITLE",
    "OPTIONS_NAME",
    "OPTIONS_TEXT",
    "PANE_NAME",
    "READY_MESSAGE",
    "READY_TITLE",
    "RESTARTED_TEXT",
    "RESTART_WORKER_TEXT",
    "SEARCH_AGAIN_TEXT",
    "SEARCH_TEXT",
    "SHOW_IN_TREE_TEXT",
    "STOP_NAME",
    "STOP_TEXT",
    "UNAVAILABLE_MESSAGE",
    "UNAVAILABLE_TITLE",
    "ResultsView",
    "SearchPane",
    "SearchResultDelegate",
    "cap_text",
    "changed_text",
    "closed_text",
    "counts_text",
    "done_detail",
    "done_title",
    "error_details",
    "make_results_view",
    "no_match_message",
    "no_match_title",
    "running_title",
    "stopped_title",
    "unavailable_presentation",
    "unreadable_text",
]

# ---------------------------------------------------------------------------- 5.1's strings
PANE_NAME: Final = "Search results"
FIELD_NAME: Final = "Search whole file"
FIELD_PLACEHOLDER: Final = "Search names in the whole file"
LIST_NAME: Final = "Search results list"
SEARCH_TEXT: Final = "Search"
STOP_TEXT: Final = "Stop"
STOP_NAME: Final = "Stop search"
SEARCH_AGAIN_TEXT: Final = "Search Again"
OPTIONS_TEXT: Final = "Options"
OPTIONS_NAME: Final = "Search options"
ATTR_NAMES_TEXT: Final = "Match Attribute Names"
ATTR_VALUES_TEXT: Final = "Match Attribute Text Values"
CLOSE_TOOLTIP: Final = "Close search results"
SHOW_IN_TREE_TEXT: Final = "Show in Tree"
COPY_PATH_TEXT: Final = "Copy Path"
READY_TITLE: Final = "Search the whole file"
READY_MESSAGE: Final = "Finds names in every group, including groups the tree has not loaded."
NO_FILE_TITLE: Final = "No file to search"
NO_FILE_MESSAGE: Final = "Open a file first."
UNAVAILABLE_TITLE: Final = "Search needs the background worker"
UNAVAILABLE_MESSAGE: Final = "The background worker stopped."
RESTART_WORKER_TEXT: Final = "Restart Background Worker"
RESTARTED_TEXT: Final = "The search stopped because the background worker restarted."
_CLOSED_TEXT: Final = "The search stopped because {file} was closed."
_CHANGED_TEXT: Final = (
    "The search stopped because {file} changed on disk. Search again to see its current contents."
)
#: Unreadable groups listed in Details ("…and {k − 100:,} more" after them).
DETAILS_SHOWN: Final = 100
_DETAILS_NAME: Final = "Search error details"
_PROGRESS_NAME: Final = "Search progress"
_DETAILS_ACTION: Final = "details"
_COPY_ACTION: Final = "copy"
#: Lines of the unreadable-group details shown before the text scrolls.
_DETAILS_LINES: Final = 6
#: Height of the indeterminate bar (px): thin, under the header.
_BAR_HEIGHT: Final = 3


def _count(n: int, one: str, many: str) -> str:
    return f"{n:,} {one if n == 1 else many}"


def _matches(n: int) -> str:
    return _count(n, "match", "matches")


def _links_in_groups(links: int, groups: int) -> str:
    return f"{_count(links, 'link', 'links')} in {_count(groups, 'group', 'groups')}"


def running_title(file: str, query: str) -> str:
    """Running, line 1: "Searching {file} for “{q}”…"."""
    return f"Searching {file} for “{display_query(query)}”…"


def counts_text(matches: int, links: int, groups: int) -> str:
    """Running and Stopped, line 2: "{m:,} matches · {links:,} links in {groups:,} groups"."""
    return f"{_matches(matches)} · {_links_in_groups(links, groups)}"


def done_title(matches: int, query: str, file: str) -> str:
    """Done, line 1: "{m:,} matches for “{q}” in {file}" ("1 match …")."""
    return f"{_matches(matches)} for “{display_query(query)}” in {file}"


def done_detail(links: int, groups: int, elapsed_ms: float) -> str:
    """Done, line 2: "{links:,} links in {groups:,} groups searched in {t} s" (one decimal;
    "under 0.1 s" below 100 ms)."""
    took = "under 0.1 s" if elapsed_ms < 100.0 else f"{elapsed_ms / 1000.0:,.1f} s"
    return f"{_links_in_groups(links, groups)} searched in {took}"


def stopped_title(matches: int) -> str:
    """Stopped, line 1: "Search stopped · {m:,} matches so far"."""
    return f"Search stopped · {_matches(matches)} so far"


def no_match_title(query: str, attributes: bool) -> str:
    """Done with no match: "No names contain “{q}”" (with attribute matching: "No names or
    attributes contain “{q}”")."""
    what = "names or attributes" if attributes else "names"
    return f"No {what} contain “{display_query(query)}”"


def no_match_message(links: int, file: str) -> str:
    """Done with no match, the message: "Searched {links:,} links in {file}."."""
    return f"Searched {_count(links, 'link', 'links')} in {file}."


def cap_text(reason: StopReason, matches: int) -> str:
    """The info banner of a search stopped by a cap (5.1)."""
    if reason == "results":
        return (
            f"Showing the first {SEARCH_MAX_RESULTS:,} matches. Refine the search to see the rest."
        )
    if reason == "bytes":
        return (
            f"Showing the first {matches:,} matches: the result list is full. "
            "Refine the search to see the rest."
        )
    if reason == "visited":
        return (
            f"Search stopped: more than {SEARCH_VISITED_MAX:,} groups or objects are reachable "
            "through several hard links."
        )
    return "Search stopped: not enough memory for more results."


def unreadable_text(errors: int) -> str:
    """The warning banner of groups that could not be read (5.1)."""
    if errors == 1:
        return "1 group could not be read; its links were skipped."
    return f"{errors:,} groups could not be read; their links were skipped."


def error_details(samples: Sequence[tuple[str, str]], errors: int) -> str:
    """Details of the unreadable groups: one "path: message" per line (at most 100), then
    "…and {k − 100:,} more"."""
    shown = list(samples[:DETAILS_SHOWN])
    lines = [f"{display_text(path)}: {display_text(message)}" for path, message in shown]
    rest = errors - len(shown)
    if rest > 0:
        lines.append(f"…and {rest:,} more")
    return "\n".join(lines)


def closed_text(file: str) -> str:
    """File closed: "The search stopped because {file} was closed."."""
    return _CLOSED_TEXT.format(file=file)


def changed_text(file: str) -> str:
    """File changed or refreshed: the info banner (with Search Again)."""
    return _CHANGED_TEXT.format(file=file)


def unavailable_presentation() -> Presentation:
    """The Worker unavailable state: "Search needs the background worker" / "The background
    worker stopped." with Restart Background Worker (``view.restart_worker``)."""
    return Presentation(
        title=UNAVAILABLE_TITLE,
        message=UNAVAILABLE_MESSAGE,
        hint=None,
        severity="warning",
        icon="warning",
        actions=((RESTART_WORKER, RESTART_WORKER_TEXT),),
        details="",
        copy_text=f"{UNAVAILABLE_TITLE}\n{UNAVAILABLE_MESSAGE}",
    )


# ---------------------------------------------------------------------------- the rows
class SearchResultDelegate(QStyledItemDelegate):
    """One-line result rows (module notes). UI thread."""

    def __init__(
        self,
        icons: IconSet,
        theme: ThemeManager,
        font: QFont,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._icons = icons
        self._theme = theme
        self.set_font(font)

    def set_font(self, font: QFont) -> None:
        """The row font (and its bold match); metrics are measured here, once."""
        self._font = QFont(font)
        self._bold = QFont(font)
        self._bold.setBold(True)
        self._fm = QFontMetrics(self._font)
        self._fm_bold = QFontMetrics(self._bold)
        #: measured once: ``averageCharWidth()`` costs 15 µs per call (tree delegate notes)
        self._avg_char = max(1, self._fm.averageCharWidth())
        self._gap = self._fm.horizontalAdvance("  ")

    def sizeHint(  # noqa: N802
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,  # noqa: ARG002  (uniform rows)
    ) -> QSize:
        try:
            width = option.rect.width()  # type: ignore[attr-defined]  # PySide6 stub gap
            return QSize(max(width, Space.S4), Space.ROW)
        except Exception:
            log_override_error(self, "sizeHint")
            return QSize(Space.S4, Space.ROW)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        try:
            model = index.model()
            if not isinstance(model, SearchResultsModel):
                return
            info = model.paint_info(index.row())
            if info is None:
                return
            painter.save()
            try:
                painter.setClipRect(option.rect, Qt.ClipOperation.IntersectClip)  # type: ignore[attr-defined]  # PySide6 stub gap
                self._paint(painter, option, index, info)
            finally:
                painter.restore()
        except Exception:
            log_override_error(self, "paint")

    def _paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
        info: RowPaint,
    ) -> None:
        t: Palette = self._theme.tokens
        rect = QRect(option.rect)  # type: ignore[attr-defined]  # PySide6 stub gap
        view = option.widget  # type: ignore[attr-defined]  # PySide6 stub gap
        focused = view is not None and view.hasFocus()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)  # type: ignore[attr-defined]  # PySide6 stub gap
        if selected:
            painter.fillRect(rect, QColor(t.selection if focused else t.selection_inactive))
        if selected and focused:
            fg, fg2, icon_color = t.selection_text, t.selection_secondary_text, t.selection_text
        elif selected:
            fg, fg2, icon_color = t.selection_inactive_text, t.secondary_text, t.icon
        else:
            fg, fg2, icon_color = t.text, t.secondary_text, t.icon
        # accent_fg is 3.95:1 on selection_inactive: a selected row draws the match in its own
        # text colour (the weight still marks it), as the tree does
        accent = fg if selected else t.accent_fg
        target = QRect(
            rect.left() + Space.HALF,
            rect.top() + (rect.height() - Space.ICON) // 2,
            Space.ICON,
            Space.ICON,
        )
        dpr = painter.device().devicePixelRatioF()
        painter.drawPixmap(target, self._icons.pixmap(info.icon, icon_color, target.size(), dpr))
        left = target.right() + 1 + Space.HALF
        avail = rect.right() - Space.HALF - left + 1
        if avail > 0:
            self._paint_texts(painter, rect, info, left=left, avail=avail, colors=(fg, fg2, accent))
        if focused and view.currentIndex().row() == index.row():
            pen = QPen(QColor(t.selection_text if selected else t.focus_ring), Space.FOCUS_WIDTH)
            pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect.adjusted(1, 1, -1, -1))

    def _paint_texts(
        self,
        painter: QPainter,
        rect: QRect,
        info: RowPaint,
        *,
        left: int,
        avail: int,
        colors: tuple[str, str, str],
    ) -> None:
        fg, fg2, accent = colors
        flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        # Measure only what can show: Qt lays a whole string out in elidedText (tree notes).
        cut = min(len(info.name), 4 * avail // self._avg_char + 2)
        name = info.name if cut == len(info.name) else info.name[:cut] + "…"
        span = info.span
        if span is not None and 0 <= span[0] < cut and span[1] > span[0]:
            a, b = span[0], min(span[1], cut)
            parts = [
                (name[:a], self._font, self._fm, fg),
                (name[a:b], self._bold, self._fm_bold, accent),
                (name[b:], self._font, self._fm, fg),
            ]
        else:
            parts = [(name, self._font, self._fm, fg)]
        if info.suffix:
            parts.append((info.suffix, self._font, self._fm, fg2))
        x = left
        remaining = avail
        for text, font, fm, color in parts:
            if not text:
                continue
            if remaining <= 0:
                return
            width = fm.horizontalAdvance(text)
            painter.setFont(font)
            painter.setPen(QColor(color))
            if width <= remaining:
                painter.drawText(QRect(x, rect.top(), width + 1, rect.height()), flags, text)
                x += width
                remaining -= width
                continue
            shown = fm.elidedText(text, Qt.TextElideMode.ElideRight, remaining)
            painter.drawText(QRect(x, rect.top(), remaining, rect.height()), flags, shown)
            return
        remaining -= self._gap
        parent = info.parent
        if not parent or remaining <= self._avg_char:
            return
        keep = 4 * remaining // self._avg_char + 2
        if len(parent) > keep:
            parent = "…" + parent[-keep:]
        painter.setFont(self._font)
        painter.setPen(QColor(fg2))
        shown = self._fm.elidedText(parent, Qt.TextElideMode.ElideLeft, remaining)
        painter.drawText(QRect(x + self._gap, rect.top(), remaining, rect.height()), flags, shown)


class ResultsView(QTableView):
    """The results list: one column of fixed 24 px rows, headers hidden (module notes).

    A table, not a ``QListView``: a list view lays every row out again after each insert, and
    its per-row hidden check builds a model index through the Python ``rowCount``, so an append
    near 10,000 rows cost 18-20 ms of layout; a table's rows are sections of a fixed-size header
    and an append costs what its rows cost (8.4). Type-ahead looks at names only, from the row
    after the current one (Qt's default asks ``data()`` of every row)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("searchResultsList")
        self.setAccessibleName(LIST_NAME)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setCornerButtonEnabled(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setTabKeyNavigation(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        vh = self.verticalHeader()
        vh.hide()
        vh.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vh.setMinimumSectionSize(Space.ROW)
        vh.setDefaultSectionSize(Space.ROW)
        hh = self.horizontalHeader()
        hh.hide()
        hh.setStretchLastSection(True)
        self._typed = ""
        self._typed_at = 0.0

    def keyboardSearch(self, search: str) -> None:  # noqa: N802
        try:
            model = self.model()
            if not search or not isinstance(model, SearchResultsModel):
                return
            now = time.monotonic()
            if now - self._typed_at > QApplication.keyboardInputInterval() / 1000.0:
                self._typed = ""
            self._typed_at = now
            self._typed += search
            current = self.currentIndex()
            start = current.row() if current.isValid() else 0
            if len(self._typed) == 1:  # a new search starts after the current row
                start += 1
            row = model.find_prefix(self._typed, start)
            if row is not None:
                index = model.index(row)
                self.setCurrentIndex(index)
                self.scrollTo(index)
        except Exception:
            log_override_error(self, "keyboardSearch")


def make_results_view(
    model: SearchResultsModel,
    delegate: SearchResultDelegate,
    parent: QWidget | None = None,
) -> ResultsView:
    """The results list as the pane makes it (:class:`ResultsView` with the real delegate);
    also used by the append timing (8.4)."""
    view = ResultsView(parent)
    view.setModel(model)
    delegate.setParent(view)
    view.setItemDelegate(delegate)
    return view


# ---------------------------------------------------------------------------- the pane
class SearchPane(QWidget):
    """The Search Results pane (module notes); objectName ``searchPane``. UI thread."""

    closeRequested = Signal()  # noqa: N815
    #: Restart Background Worker (``view.restart_worker``).
    restartWorkerRequested = Signal()  # noqa: N815
    #: A failure's Refresh File (the file id, an ``int``; ``object``: R10).
    refreshFileRequested = Signal(object)  # noqa: N815
    #: A failure's Close File / Close (the file id, an ``int``).
    closeFileRequested = Signal(object)  # noqa: N815
    #: Escape in the field with no search running: the tree takes the focus.
    treeFocusRequested = Signal()  # noqa: N815
    #: The list's focus or selection changed (the window's ``ActionContext``).
    contextChanged = Signal()  # noqa: N815

    def __init__(
        self,
        controller: SearchController,
        theme: ThemeManager,
        icons: IconSet,
        presenter: ErrorPresenter,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("searchPane")
        self.setAccessibleName(PANE_NAME)
        self.controller = controller
        self._theme = theme
        self._icons = icons
        self._presenter = presenter
        self._rendered: SearchViewState | None = None
        self._released = False

        # -- the query row
        self.field = QLineEdit(self)
        self.field.setObjectName("searchField")
        self.field.setPlaceholderText(FIELD_PLACEHOLDER)
        self.field.setAccessibleName(FIELD_NAME)
        self.field.setClearButtonEnabled(True)
        self.field.addAction(icons.icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.field.installEventFilter(self)
        self.field.textEdited.connect(self._on_text_edited)
        self.search_button = QPushButton(SEARCH_TEXT, self)
        self.search_button.setObjectName("searchButton")
        self.search_button.setAccessibleName(SEARCH_TEXT)
        self.search_button.setAutoDefault(False)
        self.search_button.clicked.connect(self._search_clicked)
        self.stop_button = QPushButton(STOP_TEXT, self)
        self.stop_button.setObjectName("searchStopButton")
        self.stop_button.setAccessibleName(STOP_NAME)
        self.stop_button.setAutoDefault(False)
        self.stop_button.clicked.connect(self._stop_clicked)
        self.options_button = QToolButton(self)
        self.options_button.setObjectName("searchOptionsButton")
        self.options_button.setText(OPTIONS_TEXT)
        self.options_button.setAccessibleName(OPTIONS_NAME)
        self.options_button.setToolTip(OPTIONS_NAME.capitalize())
        self.options_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.options_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.options_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.options_menu = QMenu(self.options_button)
        self.options_menu.setObjectName("searchOptionsMenu")
        self.attr_names_action = QAction(ATTR_NAMES_TEXT, self.options_menu)
        self.attr_names_action.setCheckable(True)
        self.attr_values_action = QAction(ATTR_VALUES_TEXT, self.options_menu)
        self.attr_values_action.setCheckable(True)
        self.options_menu.addAction(self.attr_names_action)
        self.options_menu.addAction(self.attr_values_action)
        self.options_menu.aboutToShow.connect(self._sync_options)
        self.attr_names_action.toggled.connect(self._attr_names_toggled)
        self.attr_values_action.toggled.connect(self._attr_values_toggled)
        self.options_button.setMenu(self.options_menu)
        self.close_button = QToolButton(self)
        self.close_button.setObjectName("searchCloseButton")
        self.close_button.setIcon(icons.icon("close"))
        self.close_button.setIconSize(QSize(Space.ICON, Space.ICON))
        self.close_button.setAutoRaise(True)
        self.close_button.setToolTip(CLOSE_TOOLTIP)
        self.close_button.setAccessibleName(CLOSE_TOOLTIP)
        self.close_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.close_button.clicked.connect(self._close_clicked)

        self.field_error = QLabel(self)
        self.field_error.setObjectName("searchFieldError")
        self.field_error.setTextFormat(Qt.TextFormat.PlainText)
        self.field_error.setWordWrap(True)
        self.field_error.setFont(scaled_font(self.font(), Type.SMALL_DELTA))
        self.field_error.hide()

        # -- the header
        self.header = QWidget(self)
        self.header.setObjectName("searchHeader")
        self.title = QLabel(self.header)
        self.title.setObjectName("searchTitle")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setWordWrap(True)
        bold = QFont(self.title.font())
        bold.setBold(True)
        self.title.setFont(bold)
        self.detail = QLabel(self.header)
        self.detail.setObjectName("searchDetail")
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setWordWrap(True)
        self.detail.setFont(scaled_font(self.font(), Type.SMALL_DELTA))
        self.detail.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text
        for label in (self.title, self.detail):
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        self.progress = QProgressBar(self.header)
        self.progress.setObjectName("searchProgress")
        self.progress.setAccessibleName(_PROGRESS_NAME)
        self.progress.setRange(0, 0)  # indeterminate: it moves while the search runs
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(_BAR_HEIGHT)
        header_layout = QVBoxLayout(self.header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(Space.HALF // 2)
        header_layout.addWidget(self.title)
        header_layout.addWidget(self.detail)
        header_layout.addWidget(self.progress)

        # -- the banners
        self.cap_banner = Banner("info", "", (), closable=False, icons=icons, parent=self)
        self.cap_banner.setObjectName("searchCapBanner")
        self.notice_banner = Banner(
            "info", "", ((RETRY, SEARCH_AGAIN_TEXT),), closable=False, icons=icons, parent=self
        )
        self.notice_banner.setObjectName("searchNoticeBanner")
        self.notice_banner.actionTriggered.connect(self._on_action)
        self.errors_banner = Banner(
            "warning",
            "",
            ((_DETAILS_ACTION, "Details"), (_COPY_ACTION, "Copy")),
            closable=False,
            icons=icons,
            parent=self,
        )
        self.errors_banner.setObjectName("searchErrorsBanner")
        self.errors_banner.actionTriggered.connect(self._on_errors_action)
        self.error_details = QPlainTextEdit(self)
        self.error_details.setObjectName("searchErrorDetails")
        self.error_details.setAccessibleName(_DETAILS_NAME)
        self.error_details.setReadOnly(True)
        self.error_details.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        line = self.error_details.fontMetrics().lineSpacing()
        self.error_details.setMaximumHeight(_DETAILS_LINES * line + 2 * Space.S1)
        for widget in (self.cap_banner, self.notice_banner, self.errors_banner, self.error_details):
            widget.hide()

        # -- the list in its state page
        self.delegate = SearchResultDelegate(icons, theme, ui_font())
        self.list = make_results_view(controller.model, self.delegate, self)
        self.list.installEventFilter(self)
        self.list.clicked.connect(self._on_clicked)
        self.list.customContextMenuRequested.connect(self._on_context_menu)
        selection = self.list.selectionModel()
        selection.selectionChanged.connect(self._emit_context)
        selection.currentChanged.connect(self._emit_context)
        self.empty_state = EmptyState("search", READY_TITLE, READY_MESSAGE, icons=icons)
        self.state_page = StatePage(self.list, icons=icons, theme=theme, empty=self.empty_state)
        self.state_page.setObjectName("searchStatePage")
        self.state_page.actionTriggered.connect(self._on_action)

        self.menu = QMenu(self)
        self.menu.setObjectName("searchResultsMenu")
        self.show_action = self.menu.addAction(SHOW_IN_TREE_TEXT)
        self.show_action.triggered.connect(self._show_current)
        self.copy_action = self.menu.addAction(COPY_PATH_TEXT)
        self.copy_action.triggered.connect(self._copy_from_menu)

        # -- layout
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(Space.HALF)
        top.addWidget(self.field, 1)
        top.addWidget(self.search_button)
        top.addWidget(self.stop_button)
        top.addWidget(self.options_button)
        top.addWidget(self.close_button)
        head = QVBoxLayout()
        head.setContentsMargins(Space.S1, Space.S1, Space.S1, 0)
        head.setSpacing(Space.HALF)
        head.addLayout(top)
        head.addWidget(self.field_error)
        head.addWidget(self.header)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(Space.HALF)
        layout.addLayout(head)
        layout.addWidget(self.cap_banner)
        layout.addWidget(self.notice_banner)
        layout.addWidget(self.errors_banner)
        layout.addWidget(self.error_details)
        layout.addWidget(self.state_page, 1)
        QWidget.setTabOrder(self.field, self.search_button)
        QWidget.setTabOrder(self.search_button, self.stop_button)
        QWidget.setTabOrder(self.stop_button, self.options_button)
        QWidget.setTabOrder(self.options_button, self.close_button)
        QWidget.setTabOrder(self.close_button, self.list)

        theme.changed.connect(self._retheme)
        controller.stateChanged.connect(self._render)
        self._retheme()
        self._sync_options()
        self._render(controller.state())

    # ================================================================== API (4.4.1)
    def start(self, text: str) -> None:
        """Fill the field with ``text`` and search for it."""
        self.field.setText(text)
        self.controller.search(text)

    def focus_field(self) -> None:
        """Focus the query field with its text selected."""
        self.field.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.field.selectAll()

    def focus_results(self) -> None:
        """Focus the list (its first row current when none is)."""
        self.list.setFocus(Qt.FocusReason.OtherFocusReason)
        if not self.list.currentIndex().isValid() and self.controller.model.rowCount() > 0:
            self.list.setCurrentIndex(self.controller.model.index(0))

    # ================================================================== additions
    def selected_rows(self) -> list[int]:
        """Rows of the selected results in row order (the current row when none is
        selected)."""
        rows = sorted({i.row() for i in self.list.selectionModel().selectedRows()})
        if not rows:
            current = self.list.currentIndex()
            if current.isValid():
                rows = [current.row()]
        return rows

    def copy_selection(self) -> bool:
        """Copy the selected results' paths, one per line; ``False`` with none selected."""
        model = self.controller.model
        rows = [r for r in self.selected_rows() if 0 <= r < model.rowCount()]
        if not rows:
            return False
        text = "\n".join(display_text(model.hit(r).path) for r in rows)
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        return True

    def search_focus(self) -> bool:
        """The results list has the focus (``ActionContext.search_focus``)."""
        return self.list.hasFocus()

    def search_selection(self) -> bool:
        """A result is selected (``ActionContext.search_selection``; cheap: no index list)."""
        return self.list.selectionModel().hasSelection() or self.list.currentIndex().isValid()

    def rendered_state(self) -> SearchViewState | None:
        """The state the pane shows now."""
        return self._rendered

    def release(self) -> None:
        """``MainWindow.release()``: the controller's search and lease go; the theme's signal
        is disconnected. Idempotent."""
        if self._released:
            return
        self._released = True
        with contextlib.suppress(RuntimeError, TypeError):
            self._theme.changed.disconnect(self._retheme)
        self.controller.release()

    # ================================================================== rendering
    def _render(self, state: object) -> None:
        try:
            if isinstance(state, SearchViewState):
                self._show(state)
        except Exception:
            log_override_error(self, "_render")

    def _show(self, state: SearchViewState) -> None:
        self._rendered = state
        phase = state.phase
        running = phase == "running"
        # field row
        self.search_button.setVisible(not running)
        self.search_button.setEnabled(state.has_file)
        self.stop_button.setVisible(running)
        self.field_error.setText(state.field_error or "")
        self.field_error.setVisible(state.field_error is not None)
        # header
        self._show_header(state)
        # banners
        reason = state.stopped if phase == "done" else None
        if reason is not None:
            self.cap_banner.set_message(cap_text(reason, state.matches))
        self.cap_banner.setVisible(reason is not None)
        notice = state.notice in ("changed", "restarted")
        if state.notice == "changed":
            self.notice_banner.set_message(changed_text(state.file_name))
        elif state.notice == "restarted":
            self.notice_banner.set_message(RESTARTED_TEXT)
        self.notice_banner.setVisible(notice)
        unreadable = phase == "done" and state.errors > 0
        self.errors_banner.setVisible(unreadable)
        if unreadable:
            self.errors_banner.set_message(unreadable_text(state.errors))
            self.error_details.setPlainText(error_details(state.error_samples, state.errors))
        else:
            self.error_details.hide()
        # content
        self._show_content(state)

    def _show_header(self, state: SearchViewState) -> None:
        phase = state.phase
        line1 = line2 = ""
        if phase == "running":
            line1 = running_title(state.file_name, state.query)
            line2 = counts_text(state.matches, state.links, state.groups)
        elif phase == "done" and (state.matches > 0 or state.stopped is not None):
            line1 = done_title(state.matches, state.query, state.file_name)
            line2 = done_detail(state.links, state.groups, state.elapsed_ms)
        elif phase == "stopped" and state.notice != "closed":
            line1 = stopped_title(state.matches)
            line2 = counts_text(state.matches, state.links, state.groups)
        self.title.setText(line1)
        self.detail.setText(line2)
        self.title.setVisible(bool(line1))
        self.detail.setVisible(bool(line2))
        self.progress.setVisible(phase == "running")
        self.header.setVisible(bool(line1) or phase == "running")
        self.header.setToolTip(display_text(state.current) if phase == "running" else "")

    def _show_content(self, state: SearchViewState) -> None:
        phase = state.phase
        page = self.state_page
        if phase == "unavailable":
            page.show_error(unavailable_presentation())
            return
        if phase == "failed":
            if state.error is not None:
                page.show_error(self._presenter.present(state.error, context="search"))
            return
        empty = self.empty_state
        if phase == "idle":
            if state.has_file:
                empty.set_icon("search")
                empty.set_text(READY_TITLE, READY_MESSAGE)
            else:
                empty.set_icon("file")
                empty.set_text(NO_FILE_TITLE, NO_FILE_MESSAGE)
            page.show_empty()
            return
        if state.notice == "closed":
            empty.set_icon("file")
            empty.set_text(closed_text(state.file_name))
            page.show_empty()
            return
        if phase == "done" and state.matches == 0 and state.stopped is None:
            # only a walk that searched everything may say nothing matched: one stopped by
            # a cap (memory refused even the first results) keeps 5.1's header and banner
            empty.set_icon("search")
            empty.set_text(
                no_match_title(state.query, state.attributes),
                no_match_message(state.links, state.file_name),
            )
            page.show_empty()
            return
        page.show_content()

    def _retheme(self, *_args: object) -> None:
        try:
            pal = QPalette(self.field_error.palette())
            color = QColor(self._theme.tokens.error)
            for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
                pal.setColor(group, QPalette.ColorRole.WindowText, color)
            self.field_error.setPalette(pal)
            self.list.viewport().update()
        except Exception:
            log_override_error(self, "_retheme")

    # ================================================================== slots
    def _search_clicked(self) -> None:
        try:
            self.controller.search(self.field.text())
        except Exception:
            log_override_error(self, "_search_clicked")

    def _stop_clicked(self) -> None:
        try:
            self.controller.stop()
        except Exception:
            log_override_error(self, "_stop_clicked")

    def _close_clicked(self) -> None:
        try:
            self.controller.clear()
            self.closeRequested.emit()
        except Exception:
            log_override_error(self, "_close_clicked")

    def _on_text_edited(self, _text: str) -> None:
        try:
            if not self.field_error.isHidden():
                self.field_error.hide()
        except Exception:
            log_override_error(self, "_on_text_edited")

    def _sync_options(self) -> None:
        try:
            names, values = self.controller.options()
            for action, on in ((self.attr_names_action, names), (self.attr_values_action, values)):
                if action.isChecked() != on:
                    action.blockSignals(True)
                    action.setChecked(on)
                    action.blockSignals(False)
        except Exception:
            log_override_error(self, "_sync_options")

    def _attr_names_toggled(self, on: bool) -> None:
        try:
            self.controller.set_options(attr_names=on)
        except Exception:
            log_override_error(self, "_attr_names_toggled")

    def _attr_values_toggled(self, on: bool) -> None:
        try:
            self.controller.set_options(attr_values=on)
        except Exception:
            log_override_error(self, "_attr_values_toggled")

    def _on_action(self, action_id: str) -> None:
        """The buttons of the notice banner and the error page (module notes)."""
        try:
            file_id = self.controller.results_file()
            if action_id == RETRY:
                self.controller.search_again()
            elif action_id == RESTART_WORKER:
                self.restartWorkerRequested.emit()
            elif action_id == REFRESH and file_id is not None:
                self.refreshFileRequested.emit(file_id)
            elif action_id in (CLOSE, REMOVE) and file_id is not None:
                self.closeFileRequested.emit(file_id)
            elif action_id == GOTO_PARENT and file_id is not None:
                self.controller.activated.emit((file_id, "/"))
            # COPY_DETAILS: the error page's Copy button has copied already
        except Exception:
            log_override_error(self, "_on_action")

    def _on_errors_action(self, action_id: str) -> None:
        try:
            if action_id == _DETAILS_ACTION:
                self.error_details.setVisible(self.error_details.isHidden())
            elif action_id == _COPY_ACTION:
                clipboard = QGuiApplication.clipboard()
                if clipboard is not None:
                    clipboard.setText(self.error_details.toPlainText())
        except Exception:
            log_override_error(self, "_on_errors_action")

    def _on_clicked(self, index: QModelIndex) -> None:
        try:
            modifiers = QApplication.keyboardModifiers()
            selecting = (
                Qt.KeyboardModifier.ShiftModifier
                | Qt.KeyboardModifier.ControlModifier
                | Qt.KeyboardModifier.MetaModifier
            )
            if modifiers & selecting:
                return
            if index.isValid():
                self._activate(index.row())
        except Exception:
            log_override_error(self, "_on_clicked")

    def _activate(self, row: int) -> None:
        focused = self.list.hasFocus()
        self.controller.activate(row)
        if focused and not self.list.hasFocus():  # keep Down + Return walking the results
            self.list.setFocus(Qt.FocusReason.OtherFocusReason)

    def _show_current(self) -> None:
        try:
            current = self.list.currentIndex()
            if current.isValid():
                self._activate(current.row())
        except Exception:
            log_override_error(self, "_show_current")

    def _copy_from_menu(self) -> None:
        try:
            self.copy_selection()
        except Exception:
            log_override_error(self, "_copy_from_menu")

    def _on_context_menu(self, pos: QPoint) -> None:
        try:
            index = self.list.indexAt(pos)
            if index.isValid() and not self.list.selectionModel().isSelected(index):
                self.list.setCurrentIndex(index)
            self._popup_menu(self.list.viewport().mapToGlobal(pos))
        except Exception:
            log_override_error(self, "_on_context_menu")

    def _popup_menu(self, at: QPoint) -> None:
        has_row = self.list.currentIndex().isValid()
        self.show_action.setEnabled(has_row)
        self.copy_action.setEnabled(bool(self.selected_rows()))
        self.menu.popup(at)

    def _menu_from_keyboard(self) -> None:
        current = self.list.currentIndex()
        if current.isValid():
            rect = self.list.visualRect(current)
            at = rect.bottomLeft() + QPoint(Space.S1, 0)
            selection = self.list.selectionModel()
            if not selection.isSelected(current):
                selection.select(
                    current,
                    QItemSelectionModel.SelectionFlag.ClearAndSelect
                    | QItemSelectionModel.SelectionFlag.Rows,
                )
        else:
            at = QPoint(Space.S1, Space.S1)
        self._popup_menu(self.list.viewport().mapToGlobal(at))

    def _emit_context(self, *_args: object) -> None:
        try:
            self.contextChanged.emit()
        except Exception:
            log_override_error(self, "_emit_context")

    # ================================================================== keys (6.4)
    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        try:
            if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
                if obj is self.field:
                    return self._field_key(event)
                if obj is self.list:
                    return self._list_key(event)
            elif event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut) and obj is self.list:
                self.contextChanged.emit()
            return False
        except Exception:
            log_override_error(self, "eventFilter")
            return False

    def _field_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.controller.search(self.field.text())
            return True
        if key == Qt.Key.Key_Escape:
            if self.controller.state().phase == "running":
                self.controller.stop()
            else:
                self.treeFocusRequested.emit()
            return True
        if key == Qt.Key.Key_Down:
            self.focus_results()
            return True
        return False

    def _list_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        modifiers = event.modifiers()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            modifiers & ~Qt.KeyboardModifier.KeypadModifier
        ):
            current = self.list.currentIndex()
            if current.isValid():
                self._activate(current.row())
            return True
        if key == Qt.Key.Key_Escape:
            self.focus_field()
            return True
        if key == Qt.Key.Key_Menu or (
            key == Qt.Key.Key_F10 and modifiers & Qt.KeyboardModifier.ShiftModifier
        ):
            self._menu_from_keyboard()
            return True
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            return True
        return False

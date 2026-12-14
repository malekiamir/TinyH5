"""The Inspector: the right pane with Overview, Attributes and Copy as code (contract 4.7).

``show_object(file_id, path)`` bumps the view ``("inspector", 0)`` and asks the browse service
for the object's ``NodeInfo`` and attribute list (both VISIBLE, coalesced by view); older
results are dropped by the service and, by token, here. A UI-side LRU of 32 ``NodeInfo``s,
keyed by (file id, file generation, path), answers back/forward at once while the fresh inspect
runs; each entry reserves its producer-measured ``nbytes`` in ``decoded_strings`` without
borrow (a refused reservation evicts the oldest entries first, then skips caching). The shown
attribute list reserves ``AttrList.nbytes`` the same way while it is shown (contract 3.6).

States (each section is a ``StatePage``; skeletons only after 120 ms):

* nothing selected: "Select an object to inspect it";
* a file still opening: loading, until its ``fileOpened`` / ``fileOpenFailed``;
* a failed open (``show_file_error``): the Overview is the file's ``ErrorState`` (Close, Try
  Again), Attributes and Copy as code are hidden;
* a group whose page failed (``show_page_error``): the Overview is that error's ``ErrorState``
  (Retry emits ``retryPageRequested``); attributes and the snippet still load;
* "No attributes"; "Showing the first 10,000 of 12,345 attributes." when ``total`` exceeds the
  rows listed (core lists at most 10,000, 11.2);
* storage size "Computing…" while the worker sizes a dataset of more than 25,000 chunks, then
  the size; "Not computed (background worker stopped)" while the worker is unavailable;
* ``Inspected.note`` (an external link's target storage did not answer within 1 s) as an info
  banner with Retry.

"Show more" reads a value into :class:`AttrValuePopup` (view ``("attr-value", 0)``); a budget
refusal there offers "Read with a temporary {size} raise", which re-issues the read with
``allow_temporary_budget``. Core counts the allowance a read was sent with as free memory, so
a second refusal of that read (a variable-length value is checked against its estimate, then
against its decoded size) reports only the gap above the allowance: the raise offered then is
the allowance plus that gap (:func:`with_allowance`). Offering the gap alone replaced the first
allowance, and the offers alternated 4 MB <-> 7 MB with every read refused (review). Copy as
code shows ``snippet_for`` for the object, or for the attribute selected in the table; a line
longer than :data:`CODE_LINE_MAX` characters is shown shortened in the middle under a comment
saying so (:func:`display_code`), and Copy copies the full snippet.

While the Data tab shows a dataset, the window passes the grid's selection to
:meth:`InspectorPanel.set_grid_selection` and the code view shows ``snippet_for(...,
selection=...)``: the selection read in the grid's orientation (M3 4.5.5 [UX22]). The newest of
the two choices wins: a grid selection that changes replaces an attribute's snippet, and picking
an attribute replaces the selection's. The update runs on a 0 ms coalescing timer (a drag of the
selection builds one snippet per event-loop pass, not one per mouse move) and only while the
panel is visible; a hidden Inspector catches up when it is shown again.

Milestone 5b (5.4): the Overview's "Table" row of a pandas key counts its rows and columns, and
a PyTables table's "Table" row and a NetCDF variable's "Coordinates" row appear, from what the
data grid's open of the shown object found (its ``GridOpened``: the plan, PyTables and CF
coordinate facts): :meth:`InspectorPanel.set_grid_facts` names where to ask
(``GridController.opened_payload``, the window sets it) and :meth:`InspectorPanel.grid_opened`
builds the rows again when the grid opens the shown object or the shown key's table. Without
the grid's open, a key's row names its kind only.

The panel connects itself to the browse object's result signals (``BrowseService`` and
``FakeBrowse`` have them); construct it after ``connect_browse(model, browse)``. UI thread only.
"""

from __future__ import annotations

import dataclasses
import os
import posixpath
from collections import OrderedDict
from collections.abc import Callable
from typing import Final, Literal

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont, QGuiApplication, QShowEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.adapters import TablePlan, table_target
from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.nodeinfo import NodeInfo, NodeKind, normalize_path
from tinyh5.core.util import fmt_bytes
from tinyh5.services.codegen import snippet_for
from tinyh5.services.describe import AdapterFacts, OverviewRow, display_text, overview_rows
from tinyh5.services.errorinfo import ErrorInfo, plain_error
from tinyh5.services.grid_types import GridOpened
from tinyh5.services.gridgeom import GridSelection
from tinyh5.services.ports import BrowsePort, WorkerState
from tinyh5.services.requests import ViewKey
from tinyh5.services.types import (
    AttrList,
    AttrValue,
    FileClosed,
    FileOpened,
    FileOpenFailed,
    FileOpening,
    Inspected,
    RequestFailed,
    StorageSize,
)
from tinyh5.ui.errors import (
    CLOSE,
    GOTO_PARENT,
    RAISE_BUDGET,
    REFRESH,
    REMOVE,
    REOPEN,
    RESTART_WORKER,
    RETRY,
    ErrorPresenter,
    budget_raise,
    guarded,
)
from tinyh5.ui.inspector.attributes import AttributesModel, AttributesView, AttrValuePopup
from tinyh5.ui.inspector.overview import OverviewSection, TokenLabel, fit_to_current
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.manager import ThemeManager
from tinyh5.ui.theme.tokens import Space, Type
from tinyh5.ui.widgets.banner import Banner
from tinyh5.ui.widgets.focus import chain_after, tab_stops
from tinyh5.ui.widgets.states import (
    EmptyState,
    IconLabel,
    LoadingState,
    StatePage,
    StatePane,
    scaled_font,
)

__all__ = [
    "CODE_LINE_EDGE",
    "CODE_LINE_MAX",
    "CODE_SHORTENED_NOTE",
    "EMPTY_TITLE",
    "LRU_ENTRIES",
    "NO_ATTRIBUTES",
    "STORAGE_WORKER_STOPPED",
    "VALUE_VIEW",
    "VIEW",
    "InspectorPanel",
    "SectionHeading",
    "display_code",
    "partial_text",
    "with_allowance",
]

VIEW: Final[ViewKey] = ("inspector", 0)
VALUE_VIEW: Final[ViewKey] = ("attr-value", 0)
#: NodeInfos kept by the UI-side LRU (contract 3.6).
LRU_ENTRIES: Final = 32
EMPTY_TITLE: Final = "Select an object to inspect it"
NO_ATTRIBUTES: Final = "No attributes"
NO_LINK_ATTRIBUTES: Final = "No attributes: nothing is behind this link"
NO_CODE: Final = "No code: the object could not be read"
STORAGE_WORKER_STOPPED: Final = "Not computed (background worker stopped)"
#: Visible lines of the Copy as code preview before it scrolls.
CODE_LINES: Final = 9
#: The longest line the code view lays out whole: a longer one (a 100,001-character name in
#: ``f["..."]``) is shown shortened in the middle, keeping :data:`CODE_LINE_EDGE` characters at
#: each end. The view lays out a line in about 1 ms per 1,000 characters (100 ms for that
#: name, on every selection; CI run 18's R13 stalls). Copy copies the full snippet.
CODE_LINE_MAX: Final = 1_000
CODE_LINE_EDGE: Final = 200
#: The first line of a snippet shown with shortened lines.
CODE_SHORTENED_NOTE: Final = "# Long lines are shortened here; Copy copies the full code."

type _Mode = Literal["empty", "waiting", "object", "page_error", "file_error"]


def partial_text(shown: int, total: int) -> str:
    """ "Showing the first 10,000 of 12,345 attributes." """
    return f"Showing the first {shown:,} of {total:,} attributes."


def display_code(text: str) -> str:
    """The snippet as the code view shows it: ``text`` itself, unless a line is longer than
    :data:`CODE_LINE_MAX`; then each such line keeps :data:`CODE_LINE_EDGE` characters at
    either end around ``… 99,601 characters …`` and :data:`CODE_SHORTENED_NOTE` comes first."""
    lines = text.split("\n")
    if all(len(line) <= CODE_LINE_MAX for line in lines):
        return text
    shown = [
        line
        if len(line) <= CODE_LINE_MAX
        else (
            f"{line[:CODE_LINE_EDGE]} … {len(line) - 2 * CODE_LINE_EDGE:,} characters … "
            f"{line[-CODE_LINE_EDGE:]}"
        )
        for line in lines
    ]
    return "\n".join([CODE_SHORTENED_NOTE, *shown])


def with_allowance(error: ErrorInfo, allowance: int) -> ErrorInfo:
    """``error`` of a read sent with ``allow_temporary_budget=allowance``, with the raise that
    lets it through as ``extra.required_raise``: core reports ``available`` = free memory +
    ``allowance``, so ``needed - available`` is only the gap above that allowance and the
    raise is ``allowance + needed - available``. Unchanged when core gave a raise itself, when
    nothing was allowed, or for other errors."""
    if allowance <= 0 or error.kind != "BudgetExceededError":
        return error
    if error.get("required_raise") is not None:
        return error
    needed, available = error.get("needed"), error.get("available")
    if not isinstance(needed, int) or not isinstance(available, int) or needed <= available:
        return error
    extra = (*error.extra, ("required_raise", allowance + needed - available))
    return dataclasses.replace(error, extra=extra)


class _Pending:
    """One outstanding request: accepts the result whose token the call returned, or the one
    delivered synchronously during the call (a service may answer before returning)."""

    __slots__ = ("token",)

    def __init__(self) -> None:
        self.token = 0  # 0: none; -1: the call is running

    def start(self) -> None:
        self.token = -1

    def started(self, token: int) -> None:
        if self.token == -1:
            self.token = token

    def matches(self, token: int) -> bool:
        return self.token == -1 or (self.token != 0 and token == self.token)

    def clear(self) -> None:
        self.token = 0

    @property
    def active(self) -> bool:
        return self.token != 0


class SectionHeading(QWidget):
    """Icon and title of an Inspector section (``Type.TITLE_DELTA``)."""

    def __init__(self, icon: str, title: str, theme: ThemeManager, parent: QWidget | None = None):
        super().__init__(parent)
        self.icon = IconLabel(theme.icons, icon, "icon", Space.ICON, self)
        self.label = QLabel(title, self)
        self.label.setFont(scaled_font(self.font(), Type.TITLE_DELTA))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, Space.S1, 0, Space.HALF)
        layout.setSpacing(Space.S1)
        layout.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.label, 1)


class InspectorPanel(QWidget):
    """Right pane: Overview, Attributes, Copy as code (objectName "inspectorPanel")."""

    copyCodeRequested = Signal(object)  # (file_id, path, attr_name | None)  # noqa: N815
    navigateRequested = Signal(object)  # (file_id, path)  # noqa: N815
    #: Retry of a page error shown by ``show_page_error``: (file_id, path); the window calls
    #: the tree model's ``retry`` for that row.
    retryPageRequested = Signal(object)  # noqa: N815

    def __init__(
        self,
        browse: BrowsePort,
        theme: ThemeManager,
        data_font: QFont,
        budget: MemoryBudget,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("inspectorPanel")
        self.setAccessibleName("Inspector")
        self._browse = browse
        self._theme = theme
        self._budget = budget
        self._data_font = data_font
        icons = theme.icons

        self._mode: _Mode = "empty"
        #: 5b: where the Overview finds the data grid's open of the shown object (set_grid_facts)
        self._grid_facts: Callable[[], GridOpened | None] | None = None
        self._waiting_mode: _Mode = "object"  # what to show once a file opening finishes
        self._current: tuple[int, str] | None = None
        self._info: NodeInfo | None = None
        self._note: str | None = None
        self._page_error: ErrorInfo | None = None
        self._file_error: tuple[int | None, ErrorInfo] | None = None
        self._storage_failure: str | None = None
        self._selected_attr: str | None = None
        self._snippet: str | None = None
        #: the attribute the shown snippet reads (None: the object or a grid selection)
        self._code_attr: str | None = None
        #: (file id, normalised path, selection) the Data tab shows (set_grid_selection)
        self._grid: tuple[int, str, GridSelection] | None = None
        #: the grid selection wins over a selected attribute (the newer choice wins)
        self._grid_first = True
        #: a grid selection change waits for the panel to be shown
        self._code_dirty = False
        self._code_timer = QTimer(self)
        self._code_timer.setSingleShot(True)
        self._code_timer.setInterval(0)
        self._code_timer.timeout.connect(self._on_code_timer)
        self._attr_lease: BudgetLease | None = None
        #: (file id, path, name, vlen, storage bytes, allowance) of the "Show more" read
        self._value_request: tuple[int, str, str, bool, int, int] | None = None
        self._inspect = _Pending()
        self._attrs = _Pending()
        self._storage = _Pending()
        self._value = _Pending()
        self._lru: OrderedDict[tuple[int, int, str], tuple[NodeInfo, BudgetLease]] = OrderedDict()
        self._file_gens: dict[int, int] = {}
        self._known_paths: dict[int, str] = {}
        self._open_failures: dict[int, ErrorInfo] = {}

        # Overview
        self.overview = OverviewSection(theme, data_font)
        self.overview.linkActivated.connect(self._on_link)
        self.overview.showAllRequested.connect(self._on_show_all)
        self.note_banner = Banner("info", "", ((RETRY, "Retry"),), closable=False, icons=icons)
        self.note_banner.hide()
        self.note_banner.actionTriggered.connect(self._on_note_action)
        overview_box = StatePane()  # hidden, it does not set the section's height
        box = QVBoxLayout(overview_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(Space.S1)
        box.addWidget(self.note_banner)
        box.addWidget(self.overview)
        self.overview_page = StatePage(
            overview_box,
            icons=icons,
            theme=theme,
            loading=LoadingState(8, theme=theme),
            data_font=data_font,
        )
        self.overview_page.actionTriggered.connect(self._on_overview_action)

        # Attributes
        self.attributes_model = AttributesModel(self)
        self.attributes_view = AttributesView(theme, data_font)
        self.attributes_view.setModel(self.attributes_model)
        self.attributes_view.showMoreRequested.connect(self._on_show_more)
        self.attributes_view.detailsRequested.connect(self._on_attr_details)
        selection = self.attributes_view.selectionModel()
        selection.currentRowChanged.connect(self._on_attr_current)
        self.attributes_note = TokenLabel("", theme, secondary=True)
        self.attributes_note.setWordWrap(True)
        self.attributes_note.hide()
        attrs_box = StatePane()
        box = QVBoxLayout(attrs_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(Space.HALF)
        box.addWidget(self.attributes_note)
        box.addWidget(self.attributes_view)
        self.attributes_page = StatePage(
            attrs_box,
            icons=icons,
            theme=theme,
            empty=EmptyState("tag", NO_ATTRIBUTES, icons=icons),
            loading=LoadingState(4, theme=theme),
            data_font=data_font,
        )
        self.attributes_page.actionTriggered.connect(self._on_attrs_action)

        # Copy as code
        self.code_view = QPlainTextEdit()
        self.code_view.setReadOnly(True)
        self.code_view.setFont(data_font)
        self.code_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.code_view.setAccessibleName("Code snippet")
        line = self.code_view.fontMetrics().lineSpacing()
        self.code_view.setFixedHeight(CODE_LINES * line + 2 * Space.S1)
        self.copy_code_button = QPushButton("Copy")
        self.copy_code_button.setIcon(icons.icon("copy"))
        self.copy_code_button.setAccessibleName("Copy code")
        self.copy_code_button.setToolTip("Copy the h5py code to the clipboard")
        self.copy_code_button.clicked.connect(self.copy_code)
        code_box = StatePane()
        box = QVBoxLayout(code_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(Space.HALF)
        box.addWidget(self.code_view)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        row.addWidget(self.copy_code_button)
        box.addLayout(row)
        self.code_page = StatePage(
            code_box,
            icons=icons,
            theme=theme,
            empty=EmptyState("code", NO_CODE, icons=icons),
            loading=LoadingState(3, theme=theme),
            data_font=data_font,
        )

        self.overview_heading = SectionHeading("info", "Overview", theme)
        self.attributes_heading = SectionHeading("tag", "Attributes", theme)
        self.code_heading = SectionHeading("code", "Copy as code", theme)
        body = QWidget()
        body.setObjectName("inspectorBody")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(Space.S2, Space.S1, Space.S2, Space.S2)
        layout.setSpacing(Space.HALF)
        for widget in (
            self.overview_heading,
            self.overview_page,
            self.attributes_heading,
            self.attributes_page,
            self.code_heading,
            self.code_page,
        ):
            layout.addWidget(widget)
        layout.addStretch(1)
        for page in (self.overview_page, self.attributes_page, self.code_page):
            fit_to_current(page)
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("inspectorScroll")
        self.scroll_area.setAccessibleName("Inspector contents")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setWidget(body)

        self.empty_state = EmptyState("info", EMPTY_TITLE, icons=icons)
        self.state = StatePage(
            self.scroll_area,
            icons=icons,
            theme=theme,
            empty=self.empty_state,
            loading=LoadingState(10, theme=theme),
            data_font=data_font,
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.state)

        self.popup = AttrValuePopup(theme, data_font, self)
        self.popup.actionTriggered.connect(self._on_popup_action)
        self.popup.closed.connect(self._on_popup_closed)
        self.state.show_empty()
        self._connect(browse)

    # ------------------------------------------------------------------ API
    def show_object(self, file_id: int, path: str) -> None:
        """Inspect ``path`` of file ``file_id`` (bumps ``("inspector", 0)``)."""
        self._select(file_id, normalize_path(path), "object", None)

    def show_file_error(self, error: ErrorInfo) -> None:
        """A failed open (FILE_ERROR row): its ``ErrorState`` with Close and Try Again."""
        file_id = self._file_id_for(error)
        self._browse.bump(VIEW)
        self._reset()
        self._mode = "file_error"
        self._current = (file_id, "/") if file_id is not None else None
        self._file_error = (file_id, error)
        self._set_attr_list(None, None)  # hidden: its bytes go back to the budget
        self.state.show_content()
        self._show_sections(attributes=False)
        shown = error
        if not error.file_path and file_id is not None:
            known = self._known_paths.get(file_id) or self._browse.file_path(file_id)
            if known is not None:  # name the file in "Cannot open '...'"
                shown = dataclasses.replace(error, file_path=known)
        self.overview_page.show_error(ErrorPresenter.present(shown, context="file"))

    def show_page_error(self, file_id: int, path: str, error: ErrorInfo) -> None:
        """An ERROR group row: the Overview shows the page error; attributes still load."""
        self._select(file_id, normalize_path(path), "page_error", error)

    def clear(self) -> None:
        """Nothing selected."""
        self._browse.bump(VIEW)
        self._reset()
        self._grid = None
        self._mode = "empty"
        self._current = None
        self._set_attr_list(None, None)
        self.state.show_empty()

    def current(self) -> tuple[int, str] | None:
        """(file id, path) shown, or ``None``."""
        return self._current

    def set_grid_facts(self, source: Callable[[], GridOpened | None] | None) -> None:
        """Where the Overview finds what the data grid's open of the shown object found (5b,
        5.4: a pandas key's plan, PyTables and CF coordinate facts): the grid's
        ``GridController.opened_payload`` (the window sets it); ``None`` uses none. Nothing is
        kept: it is asked each time the rows are built."""
        self._grid_facts = source

    @guarded
    def grid_opened(self, opened: object) -> None:
        """The data grid opened ``opened`` (a ``GridOpened``): when it is the object shown, or
        the shown pandas key's table, the Overview rows are built again with its facts."""
        if not isinstance(opened, GridOpened) or self._mode != "object":
            return
        if self._info is None or self._current is None or opened.file_id != self._current[0]:
            return
        if normalize_path(opened.path) == self._facts_path():
            self._render_overview()

    def info(self) -> NodeInfo | None:
        """The ``NodeInfo`` shown (cached or fresh), or ``None``."""
        return self._info

    def snippet(self) -> str | None:
        """The Copy as code text shown, or ``None`` (``edit.copy_code`` copies it)."""
        return self._snippet

    def copy_code(self) -> None:
        """Copy the snippet to the clipboard and emit ``copyCodeRequested`` (its attribute is
        ``None`` while the snippet reads a grid selection)."""
        if self._snippet is None or self._current is None:
            return
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._snippet)
        file_id, path = self._current
        self.copyCodeRequested.emit((file_id, path, self._code_attr))

    def set_grid_selection(self, file_id: int, path: str, selection: GridSelection | None) -> None:
        """The Data tab's grid selection of dataset ``path`` in ``file_id`` (M3 4.5.5 [UX22]):
        while it is the object shown here, the code view reads exactly that selection
        (``snippet_for(..., selection=...)``); ``None`` (the Data tab hidden or closed) gives
        back the object's snippet. Updated on a 0 ms coalescing timer, only while the panel is
        visible (a hidden panel updates when it is shown). A selection whose shape is not the
        shown dataset's (a refreshed file whose dataset changed) is ignored."""
        if selection is None:
            changed = self._grid is not None and self._grid[:2] == (file_id, normalize_path(path))
            if changed:
                self._grid = None
        else:
            entry = (file_id, normalize_path(path), selection)
            changed = entry != self._grid
            if changed:
                self._grid = entry
                self._grid_first = True
        if changed:
            self._code_dirty = True
            if self.isVisible():
                self._code_timer.start()

    def cached_entries(self) -> int:
        """NodeInfos in the LRU (tests)."""
        return len(self._lru)

    # ------------------------------------------------------------------ selection
    def _select(self, file_id: int, path: str, mode: _Mode, page_error: ErrorInfo | None) -> None:
        self._browse.bump(VIEW)
        self._reset()
        if self._grid is not None and self._grid[:2] != (file_id, path):
            self._grid = None  # another object: that dataset's grid selection no longer applies
        self._current = (file_id, path)
        self._mode = mode
        self._page_error = page_error
        self.state.show_content()
        self._show_sections(attributes=True)
        if page_error is not None:
            self.overview_page.show_error(ErrorPresenter.present(page_error, context="page"))
        if self._browse.file_info(file_id) is None:
            failure = self._open_failures.get(file_id)
            if failure is not None:
                self.show_file_error(failure)
            elif self._browse.file_path(file_id) is None:
                self.clear()  # not a live file
            else:  # still opening: wait for fileOpened / fileOpenFailed
                self._mode = "waiting"
                self._waiting_mode = mode
                self.state.show_loading()
            return
        self._issue(file_id, path)

    def _issue(self, file_id: int, path: str) -> None:
        cached = self._lru_get(file_id, path)
        if cached is not None:
            self._apply_info(cached, None)
        else:
            if self._mode != "page_error":
                self.overview_page.show_loading()
            self.code_page.show_loading()
        self._inspect.start()
        self._inspect.started(self._browse.inspect(VIEW, file_id, path))
        if cached is None or not self._linkless(cached):
            self._list_attrs(file_id, path)

    def _list_attrs(self, file_id: int, path: str) -> None:
        self.attributes_page.show_loading()
        self._attrs.start()
        self._attrs.started(self._browse.list_attrs(VIEW, file_id, path))

    def _reset(self) -> None:
        """Forget the shown object's requests (their late results are dropped)."""
        self._inspect.clear()
        self._attrs.clear()
        self._storage.clear()
        self._info = None
        self._note = None
        self._page_error = None
        self._file_error = None
        self._storage_failure = None
        self._selected_attr = None
        self._snippet = None
        self._code_attr = None
        self.copy_code_button.setEnabled(False)
        self.note_banner.hide()
        if self.popup.isVisible():
            self.popup.close()
        self._value.clear()

    def _show_sections(self, *, attributes: bool) -> None:
        for widget in (
            self.attributes_heading,
            self.attributes_page,
            self.code_heading,
            self.code_page,
        ):
            widget.setVisible(attributes)

    # ------------------------------------------------------------------ results
    def _connect(self, browse: object) -> None:
        for name, slot in (
            ("inspected", self._on_inspected),
            ("attrsReady", self._on_attrs),
            ("attrPreviewsReady", self._on_attr_previews),
            ("attrValueReady", self._on_attr_value),
            ("requestFailed", self._on_request_failed),
            ("storageSizeReady", self._on_storage_size),
            ("fileOpening", self._on_file_opening),
            ("fileOpened", self._on_file_opened),
            ("fileOpenFailed", self._on_file_open_failed),
            ("fileClosed", self._on_file_closed),
            ("fileRefreshed", self._on_file_refreshed),
            ("workerStateChanged", self._on_worker_state),
        ):
            signal = getattr(browse, name, None)
            if signal is not None:
                signal.connect(slot)

    def _matches(self, file_id: int, path: str) -> bool:
        return self._current is not None and self._current == (file_id, normalize_path(path))

    @guarded
    def _on_inspected(self, ev: Inspected) -> None:
        if ev.view != VIEW or not self._inspect.matches(ev.token):
            return
        if not self._matches(ev.file_id, ev.path):
            return
        self._inspect.clear()
        self._lru_put(ev.file_id, normalize_path(ev.path), ev.info, ev.nbytes)
        self._apply_info(ev.info, ev.note)

    def _apply_info(self, info: NodeInfo, note: str | None) -> None:
        self._info = info
        self._note = note
        if self._linkless(info):  # no object behind it: no attributes to list
            self._attrs.clear()
            self._set_attr_list(None, None)
            self.attributes_page.empty_state.set_text(NO_LINK_ATTRIBUTES)
            self.attributes_page.show_empty()
        if self._mode == "object":
            self._render_overview()
            self.overview_page.show_content()
        self._update_code()
        if (
            info.storage_pending
            and info.is_dataset
            and not self._storage.active
            and self._storage_failure is None
            and self._current is not None
        ):
            file_id, path = self._current
            self._storage.start()
            self._storage.started(self._browse.request_storage_size(file_id, path, view=VIEW))

    @staticmethod
    def _linkless(info: NodeInfo) -> bool:
        """A broken or user-defined link: nothing is behind it, so it has no attributes."""
        return info.kind in (NodeKind.BROKEN_LINK, NodeKind.UNKNOWN_LINK)

    def _render_overview(self) -> None:
        info = self._info
        if info is None:
            return
        table, adapter = self._facts()
        rows: list[OverviewRow] = overview_rows(
            info, budget_total=self._budget.total, table=table, adapter=adapter
        )
        if info.storage_pending and self._storage_failure is not None:
            rows = [
                dataclasses.replace(r, value=self._storage_failure, severity="warning")
                if r.label == "Storage size"
                else r
                for r in rows
            ]
        dtype = info.dtype_info
        members = len(dtype.fields) if dtype is not None and dtype.fields else None
        self.overview.set_rows(rows, fields_members=members)
        # The rows' links and selectable values are new widgets (the window's focus chain puts
        # them at its end): Tab reaches them after the scroll area, before the attributes.
        chain_after(self.scroll_area, tab_stops([self.overview]), self.attributes_view)
        if self._note:
            self.note_banner.set_message(self._note)
            self.note_banner.show()
        else:
            self.note_banner.hide()

    def _facts_path(self) -> str | None:
        """The path whose grid facts the shown object uses: a pandas key's table target, the
        object's own path otherwise (None without an object)."""
        info, current = self._info, self._current
        if info is None or current is None:
            return None
        if info.is_group and info.table_kind is not None:
            return normalize_path(table_target(current[1]))
        return normalize_path(current[1])

    def _facts(self) -> tuple[TablePlan | None, AdapterFacts | None]:
        """``(table, adapter)`` for ``overview_rows``: the grid's open of the shown object (or
        of the shown key's table) when the grid holds it, else ``(None, None)``."""
        source, current = self._grid_facts, self._current
        if source is None or current is None:
            return None, None
        opened = source()
        if opened is None or opened.file_id != current[0]:
            return None, None
        if normalize_path(opened.path) != self._facts_path():
            return None, None
        return opened.table, opened.adapter

    @guarded
    def _on_storage_size(self, ev: StorageSize) -> None:
        if ev.view != VIEW or not self._storage.matches(ev.token):
            return
        if not self._matches(ev.file_id, ev.path) or self._info is None:
            return
        self._storage.clear()
        info = dataclasses.replace(self._info, storage_bytes=ev.nbytes, storage_pending=False)
        self._info = info
        file_id, path = self._current or (ev.file_id, ev.path)
        self._lru_update(file_id, path, info)
        if self._mode == "object":
            self._render_overview()

    @guarded
    def _on_attrs(self, ev: AttrList) -> None:
        if ev.view != VIEW or not self._attrs.matches(ev.token):
            return
        if not self._matches(ev.file_id, ev.path):
            return
        self._attrs.clear()
        # The shown list goes back first: reserving the new one next to it refused lists that
        # fit alone (two of 6.6 MB next to 3 MB of other use at a 256 MiB budget, review).
        self._set_attr_list(None, None)
        lease = self._reserve(ev.nbytes, evict=True)
        if lease is None:
            self.attributes_page.show_error(
                ErrorPresenter.present(self._refusal(ev.nbytes), context="object")
            )
            return
        self._set_attr_list(ev, lease)
        if not ev.rows and ev.total == 0:
            self.attributes_page.empty_state.set_text(NO_ATTRIBUTES)
            self.attributes_page.show_empty()
            return
        if ev.total > len(ev.rows):
            self.attributes_note.setText(partial_text(len(ev.rows), ev.total))
            self.attributes_note.show()
        else:
            self.attributes_note.hide()
        self.attributes_view.fit_height()
        self.attributes_page.show_content()

    @guarded
    def _on_attr_previews(self, ev: AttrList) -> None:
        """The shown listing again, with the worker's previews of its variable-length rows.
        Matched against the shown list's token (the request matcher was cleared when the
        listing arrived); refused by the budget, the shown rows stay ("Show more")."""
        shown = self.attributes_model.attr_list()
        if ev.view != VIEW or shown is None or ev.token != shown.token:
            return
        if (ev.file_id, ev.path) != (shown.file_id, shown.path):
            return
        if not self._matches(ev.file_id, ev.path):
            return
        lease = self._reserve(ev.nbytes, evict=True)
        if lease is None:
            return
        self._set_attr_list(ev, lease, in_place=True)  # same rows: height and widths stay
        if self._selected_attr is not None:
            self._update_code()  # a preview's error changes the attribute's snippet

    def _set_attr_list(
        self, attrs: AttrList | None, lease: BudgetLease | None, *, in_place: bool = False
    ) -> None:
        old, self._attr_lease = self._attr_lease, lease
        if in_place and attrs is not None:
            self.attributes_model.update_list(attrs)
        else:
            self.attributes_model.set_list(attrs)
        if old is not None:
            old.release()
        if attrs is None:
            self.attributes_note.hide()

    @guarded
    def _on_request_failed(self, ev: RequestFailed) -> None:
        if ev.view == VALUE_VIEW:
            request = self._value_request
            if self._value.matches(ev.token) and request is not None:
                self._value.clear()
                self.popup.set_error(with_allowance(ev.error, request[5]), context="attr")
            return
        if ev.view != VIEW or self._current is None or ev.file_id != self._current[0]:
            return
        if ev.op == "inspect" and self._inspect.matches(ev.token):
            self._inspect.clear()
            if self._mode == "object":
                self.overview_page.show_error(ErrorPresenter.present(ev.error, context="object"))
            self._info = None
            self._snippet = None
            self.copy_code_button.setEnabled(False)
            self.code_page.show_empty()
        elif ev.op == "attrs" and self._attrs.matches(ev.token):
            self._attrs.clear()
            self._set_attr_list(None, None)
            if self._info is not None and self._linkless(self._info):
                self.attributes_page.empty_state.set_text(NO_LINK_ATTRIBUTES)
                self.attributes_page.show_empty()  # a link with nothing behind it
                return
            self.attributes_page.show_error(ErrorPresenter.present(ev.error, context="object"))
        elif ev.op == "storage" and self._storage.matches(ev.token):
            self._storage.clear()
            if ev.error.kind == "WorkerUnavailable":
                self._storage_failure = STORAGE_WORKER_STOPPED
            else:
                self._storage_failure = f"Not computed: {ev.error.user_message}"
            if self._mode == "object":
                self._render_overview()

    # ------------------------------------------------------------------ attribute values
    @guarded
    def _on_show_more(self, name: str) -> None:
        i = self.attributes_model.find(name)
        if i is None or self._current is None:
            return
        row = self.attributes_model.row(i)
        self._read_value(name, row.vlen, row.storage_bytes, 0)

    def _read_value(self, name: str, vlen: bool, storage_bytes: int, allowance: int) -> None:
        if self._current is None:
            return
        file_id, path = self._current
        self._value_request = (file_id, path, name, vlen, storage_bytes, allowance)
        self.popup.set_loading(display_text(name))
        self._show_popup(name)
        self._browse.bump(VALUE_VIEW)
        self._value.start()
        self._value.started(
            self._browse.read_attr(
                VALUE_VIEW,
                file_id,
                path,
                name,
                vlen=vlen,
                storage_bytes=storage_bytes,
                allow_temporary_budget=allowance,
            )
        )

    @guarded
    def _on_attr_value(self, ev: AttrValue) -> None:
        request = self._value_request
        if (
            ev.view != VALUE_VIEW
            or not self._value.matches(ev.token)
            or request is None
            or (ev.file_id, ev.name) != (request[0], request[2])
            or not self.popup.isVisible()
        ):
            ev.release()  # a late or foreign value: give its bytes back at once
            return
        self._value.clear()
        self.popup.set_value(ev)

    @guarded
    def _on_attr_details(self, name: str) -> None:
        i = self.attributes_model.find(name)
        if i is None:
            return
        row = self.attributes_model.row(i)
        if row.error is None:
            return
        self._value.clear()
        self._value_request = None
        error = plain_error("UnreadableAttribute", row.error, detail=row.error)
        self.popup.set_error(error, context="attr", title=display_text(name))
        self._show_popup(name)

    def _show_popup(self, name: str) -> None:
        if self.popup.isVisible():
            return
        view = self.attributes_view
        i = self.attributes_model.find(name)
        rect = None
        if i is not None:
            rect = view.visualRect(self.attributes_model.index(i, 0)).united(
                view.visualRect(self.attributes_model.index(i, 2))
            )
        self.popup.show_near(view.viewport(), rect)

    @guarded
    def _on_popup_closed(self) -> None:
        self._value.clear()
        self._browse.bump(VALUE_VIEW)  # a value still on its way is dropped and released

    @guarded
    def _on_popup_action(self, action_id: str) -> None:
        request = self._value_request
        if action_id == RAISE_BUDGET and request is not None:
            error = self.popup.error()
            amount = budget_raise(error) if error is not None else None
            if amount is not None:
                self._read_value(request[2], request[3], request[4], amount)
        elif action_id == RETRY and request is not None:
            self._read_value(request[2], request[3], request[4], 0)
        else:
            self._common_action(action_id)

    @guarded
    def _on_attr_current(self, current, _previous) -> None:
        name: str | None = None
        if current is not None and current.isValid():
            name = self.attributes_model.row(current.row()).name
        if name != self._selected_attr:
            self._selected_attr = name
            self._grid_first = name is None  # the newer choice wins
            self._update_code()

    # ------------------------------------------------------------------ copy as code
    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        try:
            super().showEvent(event)
            if self._code_dirty:
                self._code_timer.start()
        except Exception:
            log_override_error(self, "showEvent")

    @guarded
    def _on_code_timer(self) -> None:
        if not self.isVisible():
            return  # hidden since: showEvent restarts the timer
        self._code_dirty = False
        self._update_code()

    def _grid_selection_for(self, info: NodeInfo) -> GridSelection | None:
        """The grid selection the snippet reads: the Data tab's, when it is for the object
        shown, matches its shape and no newer attribute choice replaced it."""
        grid = self._grid
        if grid is None or not self._grid_first or self._current is None:
            return None
        file_id, path, selection = grid
        if (file_id, path) != self._current or info.shape != selection.spec.shape:
            return None
        return selection

    def _update_code(self) -> None:
        info = self._info
        if info is None or self._current is None:
            self._snippet = None
            self._code_attr = None
            self.copy_code_button.setEnabled(False)
            return
        file_id, _path = self._current
        file_path = self._browse.file_path(file_id)
        if file_path is None:
            return
        opened = self._browse.file_info(file_id)
        kwargs: dict[str, object] = {}
        if opened is not None and not opened.locking:
            kwargs["locking"] = False
        if opened is not None and opened.is_swmr:
            kwargs["swmr"] = True
        selection = self._grid_selection_for(info)
        attr = self._selected_attr if selection is None else None
        unreadable: str | None = None
        if attr is not None:
            i = self.attributes_model.find(attr)
            unreadable = self.attributes_model.row(i).error if i is not None else None
        text = snippet_for(
            file_path,
            info,
            attr=attr,
            open_kwargs=kwargs or None,
            attr_unreadable=unreadable,
            selection=selection,
        )
        self._snippet = text
        self._code_attr = attr
        self.code_view.setPlainText(display_code(text))
        self.copy_code_button.setEnabled(True)
        self.code_page.show_content()

    # ------------------------------------------------------------------ actions
    @guarded
    def _on_link(self, target: str) -> None:
        if self._current is not None:
            self.navigateRequested.emit((self._current[0], target))

    @guarded
    def _on_show_all(self, payload: tuple[str, str]) -> None:
        _title, text = payload
        name = self._info.name if self._info is not None else ""
        self.popup.set_text(f"Fields of {display_text(name)}", text)
        self._value_request = None
        if not self.popup.isVisible():
            self.popup.show_near(self.overview)

    @guarded
    def _on_note_action(self, action_id: str) -> None:
        if action_id == RETRY and self._current is not None:
            self.show_object(*self._current)

    @guarded
    def _on_overview_action(self, action_id: str) -> None:
        if self._mode == "file_error" and self._file_error is not None:
            file_id = self._file_error[0]
            if file_id is None:
                return
            if action_id == RETRY:
                self._browse.refresh_file(file_id)  # a failed open is opened again
            elif action_id in (REMOVE, CLOSE):
                self._browse.close_file(file_id)
            else:
                self._common_action(action_id)
            return
        if action_id == RETRY and self._current is not None:
            if self._mode == "page_error":
                self.retryPageRequested.emit(self._current)
            else:
                self.show_object(*self._current)
            return
        self._common_action(action_id)

    @guarded
    def _on_attrs_action(self, action_id: str) -> None:
        if action_id == RETRY and self._current is not None:
            self._list_attrs(*self._current)
            return
        self._common_action(action_id)

    def _common_action(self, action_id: str) -> None:
        """Handlers shared by every error shown here (contract 4.11)."""
        if self._current is None:
            return
        file_id, path = self._current
        if action_id == REFRESH:
            self._browse.refresh_file(file_id)
        elif action_id in (CLOSE, REMOVE):
            self._browse.close_file(file_id)
        elif action_id == REOPEN:
            file_path = self._browse.file_path(file_id)
            self._browse.close_file(file_id)
            if file_path is not None:
                self._browse.open_file(file_path)
        elif action_id == RESTART_WORKER:
            self._browse.restart_worker()
        elif action_id == GOTO_PARENT:
            self.navigateRequested.emit((file_id, posixpath.dirname(path) or "/"))

    # ------------------------------------------------------------------ files
    @guarded
    def _on_file_opening(self, ev: FileOpening) -> None:
        self._known_paths[ev.file_id] = ev.path
        self._open_failures.pop(ev.file_id, None)
        if (
            self._mode == "file_error"
            and self._file_error is not None
            and self._file_error[0] == ev.file_id
        ):  # Try Again: the failed file is opening again; wait for its result
            self._reset()
            self._current = (ev.file_id, "/")
            self._mode = "waiting"
            self._waiting_mode = "object"
            self._show_sections(attributes=True)
            self.state.show_loading()

    @guarded
    def _on_file_opened(self, ev: FileOpened) -> None:
        self._known_paths[ev.file_id] = ev.path
        self._open_failures.pop(ev.file_id, None)
        if self._mode == "waiting" and self._current is not None:
            file_id, path = self._current
            if file_id == ev.file_id:
                self._mode = self._waiting_mode
                self.state.show_content()
                self._issue(file_id, path)

    @guarded
    def _on_file_open_failed(self, ev: FileOpenFailed) -> None:
        self._open_failures[ev.file_id] = ev.error
        self._known_paths.setdefault(ev.file_id, ev.path)
        waiting = self._mode == "waiting" and self._current is not None
        if waiting and self._current is not None and self._current[0] == ev.file_id:
            self.show_file_error(ev.error)
        elif (
            self._mode == "file_error"
            and self._file_error is not None
            and (
                self._file_error[0] == ev.file_id
                or (self._file_error[0] is None and self._file_error[1] == ev.error)
            )
        ):  # Try Again failed again, or the window showed this failure (its tree row was
            # selected while opening) before this slot recorded it: show it with its file id,
            # else Try Again and Close do nothing
            self.show_file_error(ev.error)

    @guarded
    def _on_file_closed(self, ev: FileClosed) -> None:
        self._drop_file(ev.file_id)
        self._known_paths.pop(ev.file_id, None)
        self._open_failures.pop(ev.file_id, None)
        shown = self._current[0] if self._current is not None else None
        if self._file_error is not None and self._file_error[0] == ev.file_id:
            shown = ev.file_id
        if shown == ev.file_id:
            self.clear()

    @guarded
    def _on_file_refreshed(self, ev: FileOpened) -> None:
        self._drop_file(ev.file_id)
        if self._mode == "file_error" and self._file_error is not None:
            if self._file_error[0] == ev.file_id:  # Try Again succeeded
                self.show_object(ev.file_id, "/")
            return
        if self._current is not None and self._current[0] == ev.file_id:
            file_id, path = self._current
            if self._mode == "page_error" and self._page_error is not None:
                self.show_page_error(file_id, path, self._page_error)
            elif self._mode in ("object", "waiting"):
                self.show_object(file_id, path)

    @guarded
    def _on_worker_state(self, state: WorkerState) -> None:
        if (
            state == "ready"
            and self._storage_failure == STORAGE_WORKER_STOPPED
            and self._info is not None
            and self._info.storage_pending
        ):
            self._storage_failure = None
            self._apply_info(self._info, self._note)

    def _file_id_for(self, error: ErrorInfo) -> int | None:
        for file_id, failure in self._open_failures.items():
            if failure is error:
                return file_id
        for file_id, failure in self._open_failures.items():
            if failure == error:
                return file_id
        if error.file_path:
            want = os.path.normcase(os.path.abspath(error.file_path))
            for file_id, path in self._known_paths.items():
                if os.path.normcase(os.path.abspath(path)) == want:
                    return file_id
        return None

    # ------------------------------------------------------------------ memory
    def _reserve(self, nbytes: int, *, evict: bool) -> BudgetLease | None:
        """A lease of ``nbytes`` in ``decoded_strings`` without borrow (contract 3.6): the LRU's
        oldest entries are evicted first when ``evict``; ``None`` when it still does not fit."""
        nbytes = max(0, nbytes)
        if nbytes > self._budget.limit(DECODED_STRINGS):
            return None  # can never fit: keep the cache rather than evict it for nothing
        lease = self._budget.reserve(DECODED_STRINGS, 0)
        while not lease.grow(nbytes):
            if not evict or not self._lru:
                lease.release()
                return None
            _key, (_info, old) = self._lru.popitem(last=False)
            old.release()
        return lease

    def _refusal(self, nbytes: int) -> ErrorInfo:
        available = self._budget.available(DECODED_STRINGS)
        return ErrorInfo(
            kind="BudgetExceededError",
            user_message=(
                f"Showing this needs {fmt_bytes(nbytes)} of memory, but only "
                f"{fmt_bytes(available)} of the memory budget is free."
            ),
            hint="Close files you are not using.",
            detail=f"decoded_strings: needed {nbytes:,} bytes, available {available:,}",
            technical="",
            internal=False,
            extra=(("needed", nbytes), ("available", available), ("account", DECODED_STRINGS)),
        )

    def _lru_key(self, file_id: int, path: str) -> tuple[int, int, str]:
        return (file_id, self._file_gens.get(file_id, 0), path)

    def _lru_get(self, file_id: int, path: str) -> NodeInfo | None:
        key = self._lru_key(file_id, path)
        entry = self._lru.get(key)
        if entry is None:
            return None
        self._lru.move_to_end(key)
        return entry[0]

    def _lru_put(self, file_id: int, path: str, info: NodeInfo, nbytes: int) -> None:
        key = self._lru_key(file_id, path)
        old = self._lru.pop(key, None)
        if old is not None:
            old[1].release()
        lease = self._reserve(nbytes, evict=True)
        if lease is None:
            return  # shown, not cached
        self._lru[key] = (info, lease)
        while len(self._lru) > LRU_ENTRIES:
            _key, (_info, evicted) = self._lru.popitem(last=False)
            evicted.release()

    def _lru_update(self, file_id: int, path: str, info: NodeInfo) -> None:
        key = self._lru_key(file_id, path)
        entry = self._lru.get(key)
        if entry is not None:
            self._lru[key] = (info, entry[1])

    def _drop_file(self, file_id: int) -> None:
        """Forget a closed or refreshed file's cached NodeInfos (new generation)."""
        self._file_gens[file_id] = self._file_gens.get(file_id, 0) + 1
        for key in [k for k in self._lru if k[0] == file_id]:
            _info, lease = self._lru.pop(key)
            lease.release()

    def release_memory(self) -> None:
        """Release every lease this panel holds (cache, shown list, popup value) and forget the
        grid selection."""
        self._code_timer.stop()
        self._code_dirty = False
        self._grid = None
        for _info, lease in self._lru.values():
            lease.release()
        self._lru.clear()
        self._set_attr_list(None, None)
        if self.popup.isVisible():
            self.popup.close()

"""``GridPanel``: the center's "data" page, one dataset's values (M3 contract 4.5.4, 4.6).

The panel puts the grid's parts together and keeps them in step with the
:class:`~tinyh5.ui.grid.controller.GridController` it owns. Top to bottom:

* the **open-time banner box**: what ``GridOpened`` already says (a virtual dataset with
  missing sources, with [Show Sources]; conversion notes such as "80-bit long double shown as
  float64"), shown with the first skeleton frame, so these banners never move a cell;
* the :class:`~tinyh5.ui.grid.slicebar.SliceBar` of an N-D dataset (dimensions beyond the row
  and column ones get sliders; never for a shape containing 0);
* the body: the :class:`~tinyh5.ui.grid.view.DataGrid`, the
  :class:`~tinyh5.ui.grid.valuecard.ValueCard` of a scalar, the zero-size text under the
  column headers, or a state page (skeleton rows while opening, the null-dataspace state, the
  error state of :class:`~tinyh5.ui.errors.ErrorPresenter` in the ``"data"`` context);
* the **late banner strip**: banners that appear after the grid is shown (some tiles failed,
  copy refused or failed, a temporary raise held, read warnings the metadata could not know).
  It sits below the grid, so the grid gives up height at its bottom only: the cells' top-left
  corner and every cell that stays visible keep their place. It is not laid over the cells:
  Qt blits only widgets no sibling overlaps [GR7], and an overlay would turn every wheel step
  into a full repaint while a banner shows;
* the :class:`~tinyh5.ui.grid.gobar.GoBar` (Go to Row) and the position line
  ("Row 26,843,545,599 of 0–26,843,545,599", the current column, the selection's size).

Per-dataset view state lives in :class:`GridState`, a 32-entry LRU charged to
``decoded_strings``: leaving a dataset (another selection, :meth:`GridPanel.clear`) saves the
controller's snapshot under its epoch ``(file_id, file generation, path)``, and showing the
dataset again restores offsets, current cell, selection, dimensions, slider indices, column
layout and the "Show Times as Numbers" columns [UX25]. Go to Row, scrolling and slice changes
never touch navigation history.

The plot's linked cursor (M4 contract 4.5.3 [UX7]) goes through :meth:`GridPanel.show_point`
(the grid shown, hidden behind another tab, or below the plot) or, when the grid is not ready,
through ``show_dataset(pending_bbox=..., pending_column=...)``, applied once the dataset is open.

The panel follows its file: a refresh or a change on disk (``fileRefreshed``,
``fileStateChanged`` "changed"/"gone") re-opens the view under a new epoch
(``GridController.refresh``), a closed file drops its saved states.

Milestone 5b (contract 4.5 #3): a pandas table target (``"<group>\x00table"``) is shown like
any dataset (its path is only ever shown as its group's, rule 64); :meth:`GridPanel.
set_prefetch_screens` passes Settings > Data > Prefetch to the controller (the panel starts
with ``grid/prefetch_screens``); :meth:`GridPanel.apply_row_labels` applies a late row-label
change (``GridPort.rowLabelsReady``, a CF auxiliary coordinate read by the worker): the panel
listens to the port's signal itself, and a second delivery of the same labels changes nothing.

Everything here runs on the UI thread; the panel never reads HDF5 (rule 0.13): reads go through
the controller to the :class:`~tinyh5.services.ports.GridPort`.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import logging
import operator
import posixpath
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Final, cast

from PySide6.QtCore import QChildEvent, QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QGuiApplication, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QSizePolicy,
    QSplitter,
    QSplitterHandle,
    QVBoxLayout,
    QWidget,
)

from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.util import KiB, fmt_bytes, measure_graph_bytes
from tinyh5.services.codegen import snippet_for
from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.goto import GotoTarget
from tinyh5.services.grid_types import RowLabels
from tinyh5.services.gridgeom import CellRange, LayoutState, SliceSpec
from tinyh5.ui import errors
from tinyh5.ui.errors import ErrorPresenter, Presentation, budget_raise, guarded
from tinyh5.ui.grid.controller import GridController, GridViewState
from tinyh5.ui.grid.gobar import GoBar
from tinyh5.ui.grid.painter import GridMetrics
from tinyh5.ui.grid.scrollbar import SCROLLBAR_PX
from tinyh5.ui.grid.slicebar import SliceBar
from tinyh5.ui.grid.valuecard import ValueCard
from tinyh5.ui.grid.view import DataGrid
from tinyh5.ui.theme import log_override_error
from tinyh5.ui.theme.tokens import Space
from tinyh5.ui.widgets.banner import Banner, Severity
from tinyh5.ui.widgets.focus import chain_after
from tinyh5.ui.widgets.states import EmptyState, LoadingState, StatePage, StatePane
from tinyh5.ui.widgets.valuepopup import ValuePopup

if TYPE_CHECKING:
    from tinyh5.services.cells import NumberFormat
    from tinyh5.services.grid_types import CellValue, GridOpened, GridTile, TileFailure
    from tinyh5.services.ports import BrowsePort, GridPort
    from tinyh5.services.settings import Settings
    from tinyh5.ui.theme.manager import ThemeManager

__all__ = [
    "COPIED_NOTICE",
    "COPY_CANCELLED_NOTICE",
    "COPY_FIRST_COLUMNS",
    "COPY_FIRST_ROWS",
    "COPY_LIMIT_TEXT",
    "EXPORT_SELECTION_TEXT",
    "GRID_STATE_ENTRIES",
    "GRID_STATE_ENTRY_MAX",
    "NULL_MESSAGE",
    "NULL_TITLE",
    "PARTIAL_TEXT",
    "RAISE_HELD_TEXT",
    "GridPanel",
    "GridState",
    "vds_missing_text",
    "zero_size_text",
]

log = logging.getLogger(__name__)

#: Datasets whose view state :class:`GridState` keeps (product decision 7 #15).
GRID_STATE_ENTRIES: Final = 32
#: Largest charge of one saved state; a column layout beyond it is not saved (3.6).
GRID_STATE_ENTRY_MAX: Final = 64 * KiB

# Exact strings of contract 4.6.
NULL_TITLE: Final = "This dataset is empty"
NULL_MESSAGE: Final = "It has a null dataspace: a type and attributes, no values."
PARTIAL_TEXT: Final = "Some values could not be read."
COPY_LIMIT_TEXT: Final = "This selection has {n:,} cells. Copy is limited to 100,000 cells."
COPY_FIRST_ROWS: Final = "Copy First {k:,} Rows"
COPY_FIRST_COLUMNS: Final = "Copy First {k:,} Columns"
RAISE_HELD_TEXT: Final = "Reading with a temporary {size} memory raise."
COPIED_NOTICE: Final = "Copied {rows:,} × {cols:,} cells."
COPY_CANCELLED_NOTICE: Final = "Copy cancelled."
#: The copy-limit banner's export button (M5a contract 5.3): ``exportRequested("selection")``.
EXPORT_SELECTION_TEXT: Final = "Export Selection…"
#: The stats pane's smallest height while shown (its title and one table row).
_STATS_MIN_PX: Final = 80

#: Banner action ids (the panel's own; the error state's ids are ``ui.errors``').
_SHOW_SOURCES: Final = "show_sources"
_DETAILS: Final = "details"
_COPY: Final = "copy"
_RETRY: Final = "retry"
_COPY_FIRST: Final = "copy_first"
_EXPORT_SELECTION: Final = "export_selection"
_STOP_RAISE: Final = "stop_raise"
#: Late banners, in their order in the strip.
_LATE_ORDER: Final = ("raise", "partial", "copy", "warnings")
#: Characters of a column name the position line shows (a name may be of any length).
_NAME_CHARS: Final = 60
#: Distinct errors the Details of a partial failure list.
_DETAILS_ERRORS: Final = 20
#: ``QWIDGETSIZE_MAX``: no maximum height.
_NO_MAX: Final = 16_777_215

type _Epoch = tuple[int, int, str]
type _BBox = tuple[tuple[int, int], ...]


# =================================================================================== texts
def vds_missing_text(count: int) -> str:
    """The open-time banner of a virtual dataset whose sources are missing (core's wording,
    ``slicer.py`` and ``describe``): "1 source file of this virtual dataset is missing or
    cannot be read; its part shows the fill value." [UX4]"""
    one = count == 1
    return (
        f"{count:,} source file{'' if one else 's'} of this virtual dataset "
        f"{'is' if one else 'are'} missing or cannot be read; "
        f"{'its' if one else 'their'} part shows the fill value."
    )


def zero_size_text(shape: Sequence[int], spec: SliceSpec | None, *, compound: bool) -> str:
    """The body text of a zero-size dataset (4.6): "No rows (shape 0 × 5)", "No columns
    (shape 5 × 0)", "No values (shape 0)", "No values (shape 2 × 0 × 3)", or for a compound
    "No rows (shape 0)"."""
    text = " × ".join(f"{int(n):,}" for n in shape)
    if compound:
        return f"No rows (shape {text})"
    if len(shape) == 2:
        rows = spec.row_dim if spec is not None and spec.row_dim >= 0 else 0
        word = "rows" if shape[rows] == 0 else "columns"
        return f"No {word} (shape {text})"
    return f"No values (shape {text})"


def _short(text: str, limit: int = _NAME_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _with_allowance(error: ErrorInfo, allowance: int) -> ErrorInfo:
    """``error`` of a read sent with ``allow_temporary_budget=allowance``, with the raise that
    lets it through as ``extra.required_raise``: core counts the allowance as free memory, so
    ``needed - available`` is only the gap above it (as the Inspector's ``with_allowance``)."""
    if allowance <= 0 or error.kind != "BudgetExceededError":
        return error
    if error.get("required_raise") is not None:
        return error
    needed, available = error.get("needed"), error.get("available")
    if not isinstance(needed, int) or not isinstance(available, int) or needed <= available:
        return error
    extra = (*error.extra, ("required_raise", allowance + needed - available))
    return dataclasses.replace(error, extra=extra)


# =================================================================================== GridState
class GridState:
    """Per-dataset view state for Back/Forward and returning to a dataset (UX25): an LRU of
    at most ``limit`` :class:`~tinyh5.ui.grid.controller.GridViewState`\\ s keyed
    ``(file_id, file generation, path)``.

    Each entry is charged ``measure_graph_bytes(state)`` in ``decoded_strings`` without
    borrowing; a refused charge evicts the oldest entries first, and an entry that still does
    not fit is not kept. An entry above :data:`GRID_STATE_ENTRY_MAX` drops its column layout
    (the state keeps position, selection and slice), then its selection ranges (the current
    cell stays selected). UI thread."""

    def __init__(self, budget: MemoryBudget, limit: int = GRID_STATE_ENTRIES) -> None:
        self._budget = budget
        self._limit = max(1, int(limit))
        self._entries: collections.OrderedDict[_Epoch, tuple[GridViewState, BudgetLease]] = (
            collections.OrderedDict()
        )

    def get(self, file_id: int, gen: int, path: str) -> GridViewState | None:
        """The state saved for the dataset (marked as recently used), or None."""
        key = (int(file_id), int(gen), path)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, file_id: int, gen: int, path: str, state: GridViewState) -> None:
        """Save ``state`` for the dataset (replacing what was saved for it)."""
        key = (int(file_id), int(gen), path)
        self._drop(key)
        fitted = self._fit(state)
        if fitted is None:
            return
        state, nbytes = fitted
        while True:
            try:
                lease = self._budget.reserve(DECODED_STRINGS, nbytes)
            except BudgetExceededError:
                if not self._entries:
                    return  # the account is full of other holders: not kept
                self._pop_oldest()
                continue
            break
        self._entries[key] = (state, lease)
        while len(self._entries) > self._limit:
            self._pop_oldest()

    def drop_file(self, file_id: int) -> None:
        """Forget every state of a file (closed, refreshed or changed on disk)."""
        for key in [k for k in self._entries if k[0] == file_id]:
            self._drop(key)

    def release(self) -> None:
        """Forget everything and return the charge."""
        while self._entries:
            self._pop_oldest()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    @property
    def nbytes(self) -> int:
        """Bytes charged for the saved states."""
        return sum(lease.nbytes for _, lease in self._entries.values())

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _fit(state: GridViewState) -> tuple[GridViewState, int] | None:
        nbytes = measure_graph_bytes(state)
        if nbytes <= GRID_STATE_ENTRY_MAX:
            return state, nbytes
        state = dataclasses.replace(state, layout=LayoutState((), ()))
        nbytes = measure_graph_bytes(state)
        if nbytes <= GRID_STATE_ENTRY_MAX:
            return state, nbytes
        r, c = state.current
        state = dataclasses.replace(state, ranges=(CellRange(r, r + 1, c, c + 1),))
        nbytes = measure_graph_bytes(state)
        if nbytes <= GRID_STATE_ENTRY_MAX:
            return state, nbytes
        return None

    def _drop(self, key: _Epoch) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            entry[1].release()

    def _pop_oldest(self) -> None:
        _key, (_state, lease) = self._entries.popitem(last=False)
        lease.release()


# =================================================================================== GridPanel
class GridPanel(QWidget):
    """The Data tab's page (objectName ``gridPanel``). UI thread.

    Signals: ``showSummaryRequested()`` (the VDS banner's Show Sources: switch to the Summary
    tab); ``referenceActivated`` ``(file_id, path, bbox | None)`` (a reference cell followed,
    or the error state's "Go to Enclosing Group"); ``selectionChanged``
    (``GridSelection | None``, for the Inspector's code view); ``noticeRequested`` (a status
    notice for the window: "Copied 2,000 × 50 cells.", "Copy cancelled."); ``exportRequested``
    (an export scope, M5a 4.5 #4: ``"selection"`` from the copy-limit banner's Export
    Selection…).

    The panel's content sits in the top of :meth:`stats_host`, a vertical splitter whose lower
    part holds the window's Column Statistics pane (:meth:`set_stats_visible`; sizes
    ``grid/stats_sizes``): the pane travels with the grid, also below the plot (M5a 7 #17).
    """

    showSummaryRequested = Signal()  # noqa: N815
    referenceActivated = Signal(object)  # noqa: N815
    selectionChanged = Signal(object)  # noqa: N815
    noticeRequested = Signal(str)  # noqa: N815
    exportRequested = Signal(str)  # noqa: N815

    def __init__(  # noqa: PLR0917  (the signature is contract 4.5.4's)
        self,
        grid: GridPort,
        browse: BrowsePort,
        budget: MemoryBudget,
        settings: Settings,
        theme: ThemeManager,
        data_font: QFont,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("gridPanel")
        self.setAccessibleName("Data")
        self._port = grid
        self._browse = browse
        self._budget = budget
        self._settings = settings
        self._theme = theme
        self._data_font = QFont(data_font)
        self._current: tuple[int, str] | None = None
        #: The file generation the controller will give each file's next epoch (it grows with
        #: every refresh the panel asks for, as the controller's own counter does).
        self._file_gens: dict[int, int] = {}
        self._pending_bbox: _BBox | None = None
        #: the logical column a plotted point makes current once the dataset is open (M4 4.5.3)
        self._pending_column: int | None = None
        self._fatal: ErrorInfo | None = None
        self._open_texts: set[str] = set()
        self._open_notes: tuple[str, ...] = ()
        self._vds_banner: Banner | None = None
        self._late: dict[str, Banner] = {}
        self._copy_headers = False
        #: the last copy was "Copy First … Rows/Columns" (a raise copies the same again)
        self._copy_first = False
        self._copy_failure: ErrorInfo | None = None
        self._value_cell: tuple[int, int] | None = None
        self._value_allowance = 0
        self._value_error: ErrorInfo | None = None
        self._value_title = ""
        self._card_seen: tuple[object, ...] = ()

        metrics = GridMetrics.build(self._data_font)
        #: One dataset view's state and requests.
        self.controller = GridController(grid, browse, budget, metrics=metrics.cell, parent=self)
        self.controller.set_number_format(settings.number_format())
        with contextlib.suppress(AttributeError, ValueError, TypeError):  # an older Settings
            self.controller.set_prefetch_screens(settings.prefetch_screens())
        #: Saved view states (Back/Forward, returning to a dataset).
        self.states = GridState(budget)

        self.open_box = QWidget(self)
        self.open_box.setObjectName("gridOpenBanners")
        self._open_layout = QVBoxLayout(self.open_box)
        self._open_layout.setContentsMargins(0, 0, 0, 0)
        self._open_layout.setSpacing(0)
        self.open_box.hide()
        self.slicebar: SliceBar | None = None

        self._content = StatePane()
        self.grid = DataGrid(self.controller, theme, self._data_font, self._content)
        self.grid.set_index_pinned(settings.pin_index())
        self.zero_label = QLabel(self._content)
        self.zero_label.setObjectName("gridZeroSize")
        self.zero_label.setTextFormat(Qt.TextFormat.PlainText)
        self.zero_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zero_label.setWordWrap(True)
        self.zero_label.setForegroundRole(QPalette.ColorRole.PlaceholderText)  # secondary_text
        self.zero_label.hide()
        self.card = ValueCard(theme, self._data_font, self._content)
        self.card.hide()
        content = QVBoxLayout(self._content)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(0)
        content.addWidget(self.grid, 1)
        content.addWidget(self.zero_label, 1)
        content.addWidget(self.card, 1)

        self.empty_state = EmptyState("info", NULL_TITLE, NULL_MESSAGE, icons=theme.icons)
        self.empty_state.setObjectName("gridNullState")
        self.state = StatePage(
            self._content,
            icons=theme.icons,
            theme=theme,
            empty=self.empty_state,
            loading=LoadingState(theme=theme),
            data_font=self._data_font,
            parent=self,
        )
        self.state.setObjectName("gridStates")

        self.late_strip = QWidget(self)
        self.late_strip.setObjectName("gridLateBanners")
        self._late_layout = QVBoxLayout(self.late_strip)
        self._late_layout.setContentsMargins(0, 0, 0, 0)
        self._late_layout.setSpacing(0)
        self.late_strip.hide()

        self.gobar = GoBar(theme, self)
        self.gobar.set_return_focus(self.grid.cells)

        self.position = QLabel(self)
        self.position.setObjectName("gridPosition")
        self.position.setAccessibleName("Position")
        self.position.setTextFormat(Qt.TextFormat.PlainText)
        self.position.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.position.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.position.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.position.setContentsMargins(Space.S1, 0, Space.S1, 0)
        # One fixed height, so a position line that empties never moves the grid.
        self.position.setFixedHeight(self.position.fontMetrics().height() + Space.HALF * 2)

        #: The popover of a cell's full value (4.5.3).
        self.popup = ValuePopup(
            theme,
            self._data_font,
            self,
            object_name="cellValuePopup",
            accessible_name="Cell value",
        )

        #: Everything above the statistics pane (M5a 4.5 #4).
        self.grid_area = QWidget(self)
        self.grid_area.setObjectName("gridArea")
        area = QVBoxLayout(self.grid_area)
        area.setContentsMargins(0, 0, 0, 0)
        area.setSpacing(0)
        area.addWidget(self.open_box)
        area.addWidget(self.state, 1)
        area.addWidget(self.late_strip)
        area.addWidget(self.gobar)
        area.addWidget(self.position)

        #: The grid above, the window's Column Statistics pane below (:meth:`stats_host`).
        self.stats_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.stats_splitter.setObjectName("gridStatsSplitter")
        self.stats_splitter.setChildrenCollapsible(False)
        self.stats_splitter.addWidget(self.grid_area)
        self.stats_splitter.setStretchFactor(0, 1)
        self._stats_visible = False
        self._stats_sized = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.stats_splitter, 1)

        c = self.controller
        c.opened.connect(self._on_opened)
        c.phaseChanged.connect(self._on_phase)
        c.fatalError.connect(self._on_fatal)
        c.tileErrorsChanged.connect(self._on_tile_errors)
        c.warningsChanged.connect(self._on_warnings)
        c.selectionChanged.connect(self._on_selection)
        c.currentChanged.connect(self._on_current)
        c.sliceShown.connect(self._on_slice_shown)
        c.headersDirty.connect(self._on_headers_dirty)
        c.rectsDirty.connect(self._on_rects_dirty)
        c.valueReady.connect(self._on_value_ready)
        c.valueFailed.connect(self._on_value_failed)
        c.copyFinished.connect(self._on_copy_finished)
        c.raiseChanged.connect(self._on_raise_changed)
        g = self.grid
        g.valueRequested.connect(self._on_value_requested)
        g.referenceActivated.connect(self._on_reference)
        g.gotoTyped.connect(self._on_goto_typed)
        g.sliceStepRequested.connect(self._on_slice_step)
        self.gobar.goRequested.connect(self._on_go)
        self.card.valueRequested.connect(self._on_card_value)
        self.state.actionTriggered.connect(self._on_error_action)
        self.popup.actionTriggered.connect(self._on_popup_action)
        self.popup.closed.connect(self._on_popup_closed)
        self.stats_splitter.splitterMoved.connect(self._on_stats_moved)
        self.stats_splitter.installEventFilter(self)
        for source, name, slot in (
            (browse, "fileClosed", self._on_file_closed),
            (browse, "fileRefreshed", self._on_file_refreshed),
            (browse, "fileStateChanged", self._on_file_state),
            (grid, "pathsReady", self._on_paths),
            (grid, "rowLabelsReady", self._on_row_labels),
        ):
            signal = getattr(source, name, None)
            if signal is not None:
                signal.connect(slot)
        self._update_position()

    # =============================================================================== API
    def show_dataset(
        self,
        file_id: int,
        path: str,
        *,
        pending_bbox: tuple[tuple[int, int], ...] | None = None,
        pending_column: int | None = None,
    ) -> None:
        """Show the dataset at ``path`` of ``file_id`` (the view it had when last shown, from
        :attr:`states`). ``pending_bbox`` (a followed region reference, or a plotted point's
        cell: per dimension ``[start, stop)``) selects that box on the row and column
        dimensions and moves the sliders to its start once the dataset is open;
        ``pending_column`` (a logical column: the plotted compound field, M4 4.5.3 [UX7]) then
        becomes the current column, at the box's first row (with no box: at the current row),
        with only that cell selected. Showing the dataset already shown keeps its view
        (pending targets are still applied)."""
        file_id = int(file_id)
        bbox = None if pending_bbox is None else tuple((int(a), int(b)) for a, b in pending_bbox)
        column = None if pending_column is None else operator.index(pending_column)
        if self._current == (file_id, path) and self.controller.phase != "idle":
            if bbox is not None or column is not None:
                self._pending_bbox = bbox
                self._pending_column = column
                if self.controller.phase == "ready":
                    self._apply_pending()
            return
        self._leave(save=True)
        self._current = (file_id, path)
        self._pending_bbox = bbox
        self._pending_column = column
        state = None
        if bbox is None:
            state = self.states.get(file_id, self._file_gens.get(file_id, 0), path)
        self.state.show_loading()
        self.controller.open(file_id, path, state)

    def show_point(self, index: tuple[int, ...], logical: int | None) -> bool:
        """The linked cursor (M4 4.5.3 [UX7]): with the dataset shown and ready (the grid
        visible, hidden behind another tab, or below the plot), move the sliders to ``index``
        (one position per dimension of the dataset), then go to the row ``index`` gives on the
        row dimension and make ``logical`` the current column (``None`` keeps the current
        column), its cell alone selected; True. Otherwise False: nothing changes and the caller
        keeps a pending target (``show_dataset(pending_bbox=..., pending_column=...)``)."""
        c = self.controller
        spec, geometry = c.spec, c.geometry
        if self._current is None or c.phase != "ready" or spec is None or geometry is None:
            return False
        point = tuple(operator.index(i) for i in index)
        if spec.row_dim < 0 or len(point) != len(spec.shape) or c.rows.count == 0:
            return False
        target = spec
        for dim in spec.sliders:
            target = target.with_index(dim, point[dim])
        if target != spec:
            if self._value_cell is not None:
                self.popup.close()  # its cell belongs to the old slice
                self._value_cell = None
            if self.slicebar is not None:
                self.slicebar.set_spec(target)
            c.set_slice(target)
            self._update_readouts()
        column = None if logical is None else operator.index(logical)
        c.goto(GotoTarget(point[spec.row_dim], column))
        self._update_position()
        return True

    def clear(self) -> None:
        """Leave the dataset: its view state is saved in :attr:`states`, the controller
        closes (its requests end and its reservations are released)."""
        self._leave(save=True)

    def current(self) -> tuple[int, str] | None:
        """``(file_id, path)`` of the dataset shown, or None."""
        return self._current

    def open_goto(self, prefill: str = "") -> None:
        """Open the Go to Row bar (Ctrl/Cmd+G, or a digit typed in the grid as ``prefill``)."""
        c = self.controller
        geometry = c.geometry
        if c.phase != "ready" or geometry is None or geometry.kind == "scalar":
            return
        if c.rows.count == 0 or self.grid.isHidden():
            return
        ncols = c.layout.count if geometry.kind == "matrix" else None
        columns: tuple[str, ...] = ()
        if geometry.kind == "record":
            columns = tuple(display_text(spec.name) for spec in c.columns)
        self.gobar.open(c.rows.count, ncols=ncols, columns=columns, prefill=prefill)
        self._sync_layout()

    def copy(self, *, headers: bool) -> None:
        """Copy the grid's selection as TSV (built off the UI thread; ``noticeRequested`` when
        it is on the clipboard), or a scalar's value at once. Above 100,000 copied cells the
        late strip offers to copy the first rows that fit."""
        c = self.controller
        geometry = c.geometry
        if geometry is None or c.phase != "ready":
            return
        if geometry.kind == "scalar":
            text = self.card.copy_text()
            clipboard = QGuiApplication.clipboard()
            if text and clipboard is not None:
                clipboard.setText(text)
            return
        self._copy_headers = bool(headers)
        self._copy_first = False
        decision = c.copy(headers=bool(headers))
        if decision.action == "too_many":
            if decision.rows_that_fit:
                label = COPY_FIRST_ROWS.format(k=decision.rows_that_fit)
            else:
                label = COPY_FIRST_COLUMNS.format(k=decision.columns_that_fit)
            self._set_late(
                "copy",
                self._banner(
                    "info",
                    COPY_LIMIT_TEXT.format(n=decision.cells),
                    ((_COPY_FIRST, label), (_EXPORT_SELECTION, EXPORT_SELECTION_TEXT)),
                    closable=True,
                    on_action=self._on_copy_banner,
                ),
            )
        elif decision.action in ("started", "copied"):
            self._set_late("copy", None)

    def copy_code(self) -> str | None:
        """The h5py snippet that reads the grid's selection in grid orientation (the whole
        value of a scalar); None before the dataset has opened."""
        c = self.controller
        info, current = c.info, self._current
        if info is None or current is None:
            return None
        file_id = current[0]
        file_path = self._browse.file_path(file_id)
        if file_path is None:
            return None
        opened = self._browse.file_info(file_id)
        kwargs: dict[str, object] = {}
        if opened is not None and not opened.locking:
            kwargs["locking"] = False
        if opened is not None and opened.is_swmr:
            kwargs["swmr"] = True
        return snippet_for(
            file_path, info, open_kwargs=kwargs or None, selection=c.grid_selection()
        )

    def set_number_format(self, fmt: NumberFormat) -> None:
        """New number formats: cells and the value card are formatted again from what was
        read (no I/O)."""
        self.controller.set_number_format(fmt)
        self._update_card(force=True)

    def set_prefetch_screens(self, n: int) -> None:
        """Settings > Data > Prefetch (5b 3.5.4): read ``n`` screens of rows ahead in the
        scroll direction (0, 1, 2 or 4; 0 turns prefetch off); ``ValueError`` for another
        value. Applies to the next scroll."""
        self.controller.set_prefetch_screens(n)

    def prefetch_screens(self) -> int:
        """The prefetch screens in use."""
        return self.controller.prefetch_screens

    def apply_row_labels(self, labels: RowLabels) -> None:
        """A late row-label change for the dataset shown (``GridService.rowLabelsReady``, 5b
        3.6.5): ``GridController.apply_row_labels`` (its view and generation only); the label
        column appears without a re-open."""
        self.controller.apply_row_labels(labels)

    def has_focus_within(self) -> bool:
        """The keyboard focus is on a part of the grid or on the value card (not on the go
        bar's field): Copy and Select All act on the grid then."""
        if self.grid.has_focus_within():
            return True
        focus = QApplication.focusWidget()
        return focus is not None and (focus is self.card or self.card.isAncestorOf(focus))

    def select_all(self) -> None:
        """Select every cell of the grid."""
        c = self.controller
        if c.phase == "ready" and not self.grid.isHidden():
            c.select_all()

    def release(self) -> None:
        """Close the view and give back what the panel holds: stored tiles, the text cache,
        the ``GridOpened`` reservation, the saved states and the popover's value
        (``MainWindow.release()``)."""
        self._leave(save=False)
        self.states.release()
        self._file_gens.clear()

    # -- additions the window's Data menu uses -----------------------------------------------
    def step_slice(self, delta: int) -> None:
        """Previous / Next Slice: move the first slider ``delta`` indices."""
        if self.slicebar is not None:
            self.slicebar.step(int(delta))

    def set_playing(self, on: bool) -> None:
        """Play Slices: start or stop playing the first slider."""
        if self.slicebar is not None:
            self.slicebar.play(bool(on))

    @property
    def playing(self) -> bool:
        return self.slicebar is not None and self.slicebar.playing

    # -- the statistics pane's place (M5a 4.5 #4) -------------------------------------------
    def stats_host(self) -> QSplitter:
        """The vertical splitter holding the grid (its first widget) and, added by the
        window, the Column Statistics pane below it. Moving the handle saves
        ``grid/stats_sizes`` while the pane is shown."""
        return self.stats_splitter

    def set_stats_visible(self, on: bool) -> None:
        """Show or hide the widgets below the grid (the statistics pane); shown, the
        splitter takes the sizes of ``grid/stats_sizes`` the first time and keeps what the
        user dragged afterwards."""
        on = bool(on)
        self._stats_visible = on
        splitter = self.stats_splitter
        for i in range(1, splitter.count()):
            widget = splitter.widget(i)
            if widget is not None:
                widget.setMinimumHeight(_STATS_MIN_PX)
                widget.setVisible(on)
        if on and splitter.count() > 1 and not self._stats_sized:
            grid, pane = self._settings.stats_sizes()
            splitter.setSizes([grid, pane, *([0] * (splitter.count() - 2))])
            self._stats_sized = True

    def stats_visible(self) -> bool:
        """The statistics pane is shown below the grid."""
        return self._stats_visible and self.stats_splitter.count() > 1

    def stats_sizes(self) -> tuple[int, int]:
        """``(grid, pane)`` heights now (what the window saves with its layout); the saved
        ones while the pane is hidden."""
        sizes = self.stats_splitter.sizes()
        if self.stats_visible() and len(sizes) >= 2 and sizes[0] > 0 and sizes[1] > 0:
            return sizes[0], sizes[1]
        return self._settings.stats_sizes()

    def swap_dims(self) -> None:
        """Swap Row and Column Dimensions (non-compound datasets of 2 or more dimensions)."""
        c = self.controller
        spec, geometry = c.spec, c.geometry
        if spec is None or geometry is None or geometry.kind != "matrix" or c.phase != "ready":
            return
        swapped = spec.swapped()
        if swapped == spec:
            return
        if self.slicebar is not None:
            self.slicebar.set_spec(swapped)
            self._chain_slicebar()
        c.set_slice(swapped)
        self._update_readouts()

    # =============================================================================== leaving
    def _leave(self, *, save: bool) -> None:
        """Close the dataset view and reset the page (saving the view state with ``save``)."""
        if save:
            self._save_state()
        self.popup.close()
        self.gobar.close_bar()
        self._current = None
        self._pending_bbox = None
        self._pending_column = None
        self._fatal = None
        self._copy_failure = None
        self._value_cell = None
        self.controller.close()
        self._remove_slicebar()
        self._clear_open_banners()
        self._clear_late()
        self._card_seen = ()
        self.card.set_loading(name="")
        self.card.hide()
        self.zero_label.hide()
        self.grid.setMaximumHeight(_NO_MAX)
        self.grid.show()
        self.state.show_content()
        self._update_position()

    def _save_state(self) -> None:
        c = self.controller
        epoch, snapshot = c.epoch, c.snapshot()
        if epoch is not None and snapshot is not None:
            self.states.put(*epoch, snapshot)

    # =============================================================================== pages
    def _show_content(self) -> None:
        """The grid (or the value card of a scalar)."""
        geometry = self.controller.geometry
        if geometry is None:
            return
        scalar = geometry.kind == "scalar"
        self.zero_label.hide()
        self.grid.setMaximumHeight(_NO_MAX)
        self.grid.setVisible(not scalar)
        self.card.setVisible(scalar)
        if scalar:
            self._update_card(force=True)
        self.state.show_content()
        self._sync_layout()

    def _show_empty(self) -> None:
        """A null dataspace's state, or the zero-size text under the column headers."""
        c = self.controller
        info, geometry = c.info, c.geometry
        if info is None:
            return
        if info.is_empty or info.shape is None or geometry is None:
            self.state.show_empty()
            return
        compound = geometry.kind == "record"
        self.card.hide()
        self.grid.show()
        self.grid.setMaximumHeight(self.grid.metrics.header_px + SCROLLBAR_PX)
        self.zero_label.setText(zero_size_text(info.shape, c.spec, compound=compound))
        self.zero_label.show()
        self.state.show_content()
        self._sync_layout()

    def _sync_layout(self) -> None:
        """Apply layout changes now (pages, banners, the slice bar), so the grid's geometry is
        final before the first tile is painted: nothing moves when values arrive [GR12]."""
        layout = self.layout()
        if layout is not None:
            layout.activate()
        stacked = self.state.layout()
        if stacked is not None:
            stacked.setGeometry(self.state.contentsRect())
        inner = self._content.layout()
        if inner is not None:
            inner.activate()

    # =============================================================================== opened
    def _build_open_banners(self, opened: GridOpened) -> None:
        self._clear_open_banners()
        info = opened.info
        texts: list[str] = []
        if info.missing_source_count > 0:
            text = vds_missing_text(info.missing_source_count)
            banner = self._banner(
                "warning",
                text,
                ((_SHOW_SOURCES, "Show Sources"),),
                closable=True,
                on_action=self._on_vds_action,
            )
            self._vds_banner = banner
            self._open_layout.addWidget(banner)
            texts.append(text)
        notes: dict[str, list[str]] = {}
        for spec in opened.columns:
            note = spec.dtype.conversion_note
            if note:
                notes.setdefault(note, []).append(display_text(spec.name))
        for note, names in notes.items():
            shown = display_text(note)
            named = [n for n in names if n]
            if named:
                more = len(named) - 3
                head = ", ".join(_short(n, 40) for n in named[:3])
                shown = f"{head}{f' and {more:,} more' if more > 0 else ''}: {shown}"
            banner = self._banner("info", shown, (), closable=True)
            self._open_layout.addWidget(banner)
            texts.append(shown)
        self._open_texts = set(texts)
        self._open_notes = tuple(notes)
        self.open_box.setVisible(bool(texts))

    def _clear_open_banners(self) -> None:
        while self._open_layout.count():
            widget = self._open_layout.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._vds_banner = None
        self._open_texts = set()
        self._open_notes = ()
        self.open_box.hide()

    def _dim_label(self, dim: int) -> str:
        """A dimension's label: its own label, else its scale's name, else ``dim {d}``."""
        info = self.controller.info
        if info is not None and dim < len(info.dim_labels) and info.dim_labels[dim]:
            return display_text(info.dim_labels[dim])
        scale = self.controller.scales.get(dim)
        if scale is not None and scale.name:
            return display_text(scale.name)
        return f"dim {dim}"

    def _build_slicebar(self) -> None:
        self._remove_slicebar()
        c = self.controller
        spec, geometry = c.spec, c.geometry
        if spec is None or geometry is None or not spec.shape or 0 in spec.shape:
            return
        compound = geometry.kind == "record"
        if len(spec.shape) - (1 if compound else 2) < 1:
            return
        labels = [self._dim_label(d) for d in range(len(spec.shape))]
        bar = SliceBar(spec, labels, self._theme, compound=compound, parent=self)
        bar.specChanged.connect(self._on_spec_changed)
        layout = self.layout()
        if isinstance(layout, QVBoxLayout):
            layout.insertWidget(1, bar)
        self.slicebar = bar
        self._chain_slicebar()

    def _chain_slicebar(self) -> None:
        """Tab order: … → the slice bar's controls → the grid's cells (6.2).

        The chain starts at the nearest widget before the ``DataGrid`` that can take focus
        and lies outside the grid and the bar. Not the grid itself: ``setTabOrder`` treats it
        as a compound (its focus proxy, the cells, is its child), and starting there split the
        window's focus chain into a ring of the cells and the bar that Tab never left (a
        keyboard trap, found in the window by W3-A2). Not a ``NoFocus`` widget either:
        ``setTabOrder`` ignores those, which left the bar after the status bar."""
        bar = self.slicebar
        if bar is None:
            return
        order = bar.tab_order()
        if not order:
            return
        grid = self.grid
        before = grid.previousInFocusChain()
        while (
            before is not None
            and before is not grid
            and (
                before is bar
                or bar.isAncestorOf(before)
                or grid.isAncestorOf(before)
                or before.focusPolicy() == Qt.FocusPolicy.NoFocus
            )
        ):
            before = before.previousInFocusChain()
        if before is None or before is grid:  # nothing focusable before the grid
            before, order = order[0], order[1:]
        chain_after(before, order, then=grid.cells)

    def _remove_slicebar(self) -> None:
        bar, self.slicebar = self.slicebar, None
        if bar is None:
            return
        bar.play(False)
        bar.specChanged.disconnect(self._on_spec_changed)
        layout = self.layout()
        if layout is not None:
            layout.removeWidget(bar)
        bar.hide()
        bar.deleteLater()

    def _apply_pending(self) -> None:
        """Select a followed region's bounding box (sliders at its start), then make the
        pending column current, once open."""
        bbox, self._pending_bbox = self._pending_bbox, None
        column, self._pending_column = self._pending_column, None
        c = self.controller
        spec, geometry = c.spec, c.geometry
        if spec is None or geometry is None or c.phase != "ready":
            return
        if spec.row_dim < 0 or c.rows.count == 0:
            return
        if bbox is None:
            if column is not None:  # the current row, that column
                c.goto(GotoTarget(c.selection.current[0], column))
                self._update_position()
            return
        if len(bbox) != len(spec.shape):
            return
        target = spec
        for dim in spec.sliders:
            target = target.with_index(dim, bbox[dim][0])
        if target != spec:
            if self.slicebar is not None:
                self.slicebar.set_spec(target)
            c.set_slice(target)
        nrows = c.rows.count
        r0 = min(max(bbox[spec.row_dim][0], 0), nrows - 1)
        r1 = min(max(bbox[spec.row_dim][1], r0 + 1), nrows)
        lay = c.layout
        if lay.visual_count == 0:
            return
        if geometry.kind == "matrix" and spec.col_dim is not None:
            first, stop = bbox[spec.col_dim]
            first = min(max(first, 0), lay.count - 1)
            stop = min(max(stop, first + 1), lay.count)
            visuals = [v for v in (lay.visual(first), lay.visual(stop - 1)) if v is not None]
            if len(visuals) != 2:
                return
            c0, c1 = min(visuals), max(visuals) + 1
        elif geometry.kind == "record":
            c0, c1 = 0, lay.visual_count
        else:
            c0, c1 = 0, 1
        if column is not None:  # a plotted point: its row, the plotted field current
            c.goto(GotoTarget(r0, column))
            self._update_position()
            return
        c.goto(GotoTarget(r0, lay.logical(c0)))
        selection = c.selection
        selection.click(r1 - 1, c1 - 1)
        selection.shift_click(r0, c0)  # the box selected, its first cell current
        self._update_position()

    # =============================================================================== banners
    def _banner(
        self,
        severity: Severity,
        message: str,
        actions: Sequence[tuple[str, str]],
        *,
        closable: bool,
        on_action: Callable[[str], None] | None = None,
    ) -> Banner:
        banner = Banner(
            severity,
            message,
            actions,
            closable=closable,
            icons=self._theme.icons,
        )
        if on_action is not None:
            banner.actionTriggered.connect(on_action)
        return banner

    def _set_late(self, kind: str, banner: Banner | None) -> None:
        """Put ``banner`` in the late strip as its ``kind`` (None removes that kind)."""
        old = self._late.pop(kind, None)
        if old is not None:
            self._late_layout.removeWidget(old)
            old.hide()
            old.deleteLater()
        if banner is not None:
            self._late[kind] = banner
            index = sum(1 for k in _LATE_ORDER[: _LATE_ORDER.index(kind)] if k in self._late)
            self._late_layout.insertWidget(index, banner)
            banner.closed.connect(lambda k=kind, b=banner: self._on_late_closed(k, b))
        self.late_strip.setVisible(bool(self._late))
        self._sync_layout()

    def _clear_late(self) -> None:
        for kind in list(self._late):
            self._set_late(kind, None)

    def late_banner(self, kind: str) -> Banner | None:
        """The late strip's banner of ``kind`` ("raise", "partial", "copy", "warnings")."""
        return self._late.get(kind)

    @guarded
    def _on_late_closed(self, kind: str, banner: Banner) -> None:
        if self._late.get(kind) is banner:
            self._set_late(kind, None)

    def _failure_details(self) -> str:
        """The distinct errors of the tiles that failed (Details and Copy of the partial
        banner)."""
        store = self.controller.store
        seen: dict[str, None] = {}
        for key in store.failed_keys():
            error = store.failed(key)
            if error is None:
                continue
            seen.setdefault(error.full_text(), None)
            if len(seen) >= _DETAILS_ERRORS:
                break
        return "\n\n".join(seen)

    def _show_text_popup(self, title: str, text: str, anchor: QWidget) -> None:
        self.popup.set_text(title, text)
        self.popup.show_near(anchor)

    # ========================================================================== slots: controller
    @guarded
    def _on_opened(self, opened: GridOpened) -> None:
        self._fatal = None
        self._build_open_banners(opened)
        self._build_slicebar()
        if self._pending_bbox is not None or self._pending_column is not None:
            self._apply_pending()
        self._update_readouts()
        self._update_position()
        self._sync_layout()

    @guarded
    def _on_phase(self, phase: object) -> None:
        if phase == "opening":
            self.state.show_loading()
        elif phase == "ready":
            self._fatal = None
            self._show_content()
        elif phase == "empty":
            self._show_empty()
        # "error": the page follows fatalError (sent right after); "idle": _leave resets
        self._update_position()

    @guarded
    def _on_fatal(self, error: ErrorInfo) -> None:
        self._fatal = error
        self.gobar.close_bar()
        self._set_late("partial", None)
        self.state.show_error(self._presentation(_with_allowance(error, self.controller.raised)))
        self._update_position()

    @guarded
    def _on_tile_errors(self, failures: Sequence[TileFailure]) -> None:
        c = self.controller
        geometry = c.geometry
        if c.phase != "ready" or geometry is None:
            return
        if geometry.kind == "scalar":
            if failures:  # the only value cannot be read: the error state
                self._on_fatal(failures[0].error)
            return
        if failures:
            if "partial" not in self._late:
                self._set_late(
                    "partial",
                    self._banner(
                        "warning",
                        PARTIAL_TEXT,
                        ((_DETAILS, "Details"), (_COPY, "Copy"), (_RETRY, "Retry")),
                        closable=False,
                        on_action=self._on_partial_action,
                    ),
                )
        elif not c.store.failed_keys():
            self._set_late("partial", None)

    @guarded
    def _on_warnings(self, warnings: Sequence[str]) -> None:
        late: list[str] = []
        for text in warnings:
            if self._covered(text):
                continue
            if self._vds_banner is not None and "virtual dataset" in text:
                message = self._vds_banner.message()
                if text not in message:
                    self._vds_banner.set_message(f"{message} {text}")
                continue
            late.append(text)
        if late:
            self._set_late("warnings", self._banner("info", "\n".join(late), (), closable=True))

    def _covered(self, text: str) -> bool:
        """A read warning the open-time banners already say."""
        if text in self._open_texts:
            return True
        if any(text.endswith(note) for note in self._open_notes):
            return True
        return self._vds_banner is not None and "missing or cannot be read" in text

    @guarded
    def _on_selection(self, selection: object) -> None:
        self.selectionChanged.emit(selection)
        self._update_position()

    @guarded
    def _on_current(self, _current: object) -> None:
        self._update_position()

    @guarded
    def _on_slice_shown(self) -> None:
        if self.slicebar is not None:
            self.slicebar.slice_shown()
        self._update_readouts()
        self._update_card()

    @guarded
    def _on_headers_dirty(self) -> None:
        self._update_readouts()

    @guarded
    def _on_rects_dirty(self, _rects: object) -> None:
        self._update_card()

    @guarded
    def _on_raise_changed(self, amount: object) -> None:
        nbytes = int(amount) if isinstance(amount, int) else 0
        if nbytes > 0:
            self._set_late(
                "raise",
                self._banner(
                    "info",
                    RAISE_HELD_TEXT.format(size=fmt_bytes(nbytes)),
                    ((_STOP_RAISE, "Stop Raise"),),
                    closable=False,
                    on_action=self._on_raise_action,
                ),
            )
        else:
            self._set_late("raise", None)

    @guarded
    def _on_copy_finished(self, result: object) -> None:
        if isinstance(result, ErrorInfo):
            if result.kind == "Cancelled":
                self.noticeRequested.emit(COPY_CANCELLED_NOTICE)
                return
            # a budget refusal offers the temporary raise (4.6, 13 L-1's bands); the copy then
            # runs again with it, and the view holds it (the "Raise held" banner, Stop Raise)
            error = _with_allowance(result, self.controller.raised)
            self._copy_failure = error
            p = self._presentation(error)
            message = p.message or p.title
            actions = [(_DETAILS, "Details"), (_COPY, "Copy")]
            actions += [a for a in p.actions if a[0] == errors.RAISE_BUDGET]
            self._set_late(
                "copy",
                self._banner(
                    "error" if p.severity == "error" else "warning",
                    message,
                    actions,
                    closable=True,
                    on_action=self._on_copy_failure_action,
                ),
            )
            return
        rows, cols = getattr(result, "rows", 0), getattr(result, "cols", 0)
        self._set_late("copy", None)
        self.noticeRequested.emit(COPIED_NOTICE.format(rows=int(rows), cols=int(cols)))

    # =============================================================================== slots: popover
    @guarded
    def _on_value_requested(self, cell: object) -> None:
        row, logical = cast("tuple[int, int]", cell)
        self._request_value(int(row), int(logical), 0)

    @guarded
    def _on_card_value(self) -> None:
        self._request_value(0, self.card.requested_column(), 0)

    def _request_value(self, row: int, logical: int, allowance: int) -> None:
        """Open the popover of a loaded cell: its full value or tooltip text (4.5.3)."""
        c = self.controller
        if c.phase != "ready" or c.cell_flags(row, logical) is None:
            return
        info = c.info
        self._value_cell = (row, logical)
        self._value_allowance = max(0, int(allowance))
        self._value_error = None
        self._value_title = display_text(info.name) if info is not None else ""
        self.popup.set_loading(self._value_title)
        c.show_value(row, logical, self._value_allowance)
        if self._value_cell != (row, logical):
            return  # the request ended at once (a failure closed the popover)
        self._place_popup(row, logical)

    def _place_popup(self, row: int, logical: int) -> None:
        if self.card.isVisible():
            self.popup.show_near(self.card)
            return
        visual = self.controller.layout.visual(logical)
        vp = self.grid.cells.viewport()
        rect = self.grid.cell_rect(row, visual) if visual is not None else None
        self.popup.show_near(vp, rect)

    @guarded
    def _on_value_ready(self, value: CellValue) -> None:
        # whoever receives a CellValue releases it: the popup owns it once it shows it
        if self._value_cell is None:
            value.release()
            return
        self.popup.set_value(value, title=value.title)

    @guarded
    def _on_value_failed(self, error: ErrorInfo) -> None:
        if self._value_cell is None:
            return
        if error.kind == "Cancelled":  # a slice change or a closed view: the popover closes
            self._value_cell = None
            self.popup.close()
            return
        error = _with_allowance(error, self._value_allowance)
        self._value_error = error
        ceiling = errors.memory_ceiling_bytes()
        total = self._budget.total
        self.popup.set_error(
            error,
            context="data",
            title=self._value_title,
            raise_room=errors.raise_room(total, ceiling),
            raise_warn_room=errors.raise_warn_room(total, ceiling),
        )

    @guarded
    def _on_popup_closed(self) -> None:
        # a value that arrives after the user closed the popover is released at once
        self._value_cell = None
        self._value_error = None

    @guarded
    def _on_popup_action(self, action_id: str) -> None:
        cell = self._value_cell
        if action_id == errors.RESTART_WORKER:
            self._browse.restart_worker()
            return
        if cell is None:
            return
        if action_id == errors.RAISE_BUDGET and self._value_error is not None:
            amount = budget_raise(self._value_error)
            if amount is not None:
                self._request_value(cell[0], cell[1], amount)
        elif action_id == errors.RETRY:
            self._request_value(cell[0], cell[1], self._value_allowance)

    # =============================================================================== slots: actions
    def _presentation(self, error: ErrorInfo) -> Presentation:
        """``error`` in the data context, with the temporary-raise bands of this computer's
        memory (13 L-1)."""
        ceiling = errors.memory_ceiling_bytes()
        total = self._budget.total
        return ErrorPresenter.present(
            error,
            context="data",
            raise_room=errors.raise_room(total, ceiling),
            raise_warn_room=errors.raise_warn_room(total, ceiling),
        )

    @guarded
    def _on_error_action(self, action_id: str) -> None:
        c = self.controller
        current = self._current
        if action_id in (errors.RETRY, errors.RAISE_BUDGET) and c.phase == "ready":
            self._fatal = None
            self._show_content()  # a scalar whose value failed: the card waits for it again
        if action_id == errors.RETRY:
            c.retry()
        elif action_id == errors.RAISE_BUDGET:
            error = self._fatal
            amount = budget_raise(_with_allowance(error, c.raised)) if error is not None else None
            if amount is None or c.info is None:
                c.retry()
            else:
                c.raise_budget(amount)
        elif action_id == errors.REFRESH and current is not None:
            self._browse.refresh_file(current[0])
        elif action_id == errors.CLOSE and current is not None:
            self._browse.close_file(current[0])
        elif action_id == errors.RESTART_WORKER:
            self._browse.restart_worker()
        elif action_id == errors.GOTO_PARENT and current is not None:
            parent = posixpath.dirname(current[1].rstrip("/")) or "/"
            self.referenceActivated.emit((current[0], parent, None))

    @guarded
    def _on_partial_action(self, action_id: str) -> None:
        if action_id == _RETRY:
            self.controller.retry()
        elif action_id in (_DETAILS, _COPY):
            text = self._failure_details()
            if action_id == _COPY:
                clipboard = QGuiApplication.clipboard()
                if clipboard is not None:
                    clipboard.setText(text)
                return
            anchor = self._late.get("partial") or self
            self._show_text_popup("Values that could not be read", text, anchor)

    @guarded
    def _on_copy_failure_action(self, action_id: str) -> None:
        error = self._copy_failure
        if error is None:
            return
        if action_id == errors.RAISE_BUDGET:
            amount = budget_raise(error)
            c = self.controller
            if amount is None or c.phase != "ready":
                return
            self._set_late("copy", None)
            self._copy_failure = None
            c.raise_budget(amount)
            if self._copy_first:
                c.copy_first_rows(headers=self._copy_headers)
            else:
                c.copy(headers=self._copy_headers)
            return
        text = ErrorPresenter.present(error, context="data").copy_text
        if action_id == _COPY:
            clipboard = QGuiApplication.clipboard()
            if clipboard is not None:
                clipboard.setText(text)
        elif action_id == _DETAILS:
            self._show_text_popup("Copy failed", text, self._late.get("copy") or self)

    @guarded
    def _on_copy_banner(self, action_id: str) -> None:
        if action_id == _COPY_FIRST:
            self._set_late("copy", None)
            self._copy_first = True
            self.controller.copy_first_rows(headers=self._copy_headers)
        elif action_id == _EXPORT_SELECTION:
            self._set_late("copy", None)
            self.exportRequested.emit("selection")

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """A widget the window adds below the grid takes the state :meth:`set_stats_visible`
        left (hidden by default) on the next event-loop pass: ``QSplitter.addWidget`` shows
        it after reparenting, so it cannot be hidden here."""
        try:
            if (
                watched is self.stats_splitter
                and event.type() == QEvent.Type.ChildAdded
                and isinstance(event, QChildEvent)
            ):
                child = event.child()
                if (
                    isinstance(child, QWidget)
                    and child is not self.grid_area
                    and not isinstance(child, QSplitterHandle)
                ):
                    QTimer.singleShot(0, self, self._apply_stats_visible)
        except Exception:
            log_override_error(self, "eventFilter")
        return super().eventFilter(watched, event)

    @guarded
    def _apply_stats_visible(self) -> None:
        self.set_stats_visible(self._stats_visible)

    @guarded
    def _on_stats_moved(self, _pos: int, _index: int) -> None:
        if not self.stats_visible():
            return
        sizes = self.stats_splitter.sizes()
        if len(sizes) >= 2 and sizes[0] > 0 and sizes[1] > 0:
            self._settings.set_stats_sizes(sizes[0], sizes[1])

    @guarded
    def _on_raise_action(self, action_id: str) -> None:
        if action_id == _STOP_RAISE:
            self.controller.stop_raise()

    @guarded
    def _on_vds_action(self, action_id: str) -> None:
        if action_id == _SHOW_SOURCES:
            self.showSummaryRequested.emit()

    @guarded
    def _on_reference(self, target: object) -> None:
        self.referenceActivated.emit(target)

    @guarded
    def _on_goto_typed(self, text: str) -> None:
        self.open_goto(text)

    @guarded
    def _on_go(self, target: GotoTarget) -> None:
        self.controller.goto(target)

    @guarded
    def _on_slice_step(self, delta: object) -> None:
        self.step_slice(int(cast("int", delta)))

    @guarded
    def _on_spec_changed(self, spec: SliceSpec) -> None:
        if self._value_cell is not None:
            self.popup.close()  # its cell belongs to the old slice
            self._value_cell = None
        self.controller.set_slice(spec)
        self._chain_slicebar()  # new dimensions rebuild the slider rows
        self._update_readouts()

    # =============================================================================== slots: files
    @staticmethod
    def _file_of(event: object) -> int | None:
        file_id = getattr(event, "file_id", None)
        return int(file_id) if isinstance(file_id, int) else None

    @guarded
    def _on_file_closed(self, event: object) -> None:
        file_id = self._file_of(event)
        if file_id is None:
            return
        self.states.drop_file(file_id)
        self._file_gens.pop(file_id, None)
        if self._current is not None and self._current[0] == file_id:
            self._leave(save=False)

    @guarded
    def _on_file_refreshed(self, event: object) -> None:
        file_id = self._file_of(event)
        if file_id is not None:
            self._reload_file(file_id)

    @guarded
    def _on_file_state(self, event: object) -> None:
        file_id = self._file_of(event)
        if file_id is not None and getattr(event, "state", None) in ("changed", "gone"):
            self._reload_file(file_id)

    def _reload_file(self, file_id: int) -> None:
        """The file was refreshed or changed on disk: its saved states are stale, and a view
        of it opens again under a new epoch (its old tiles never show)."""
        self.states.drop_file(file_id)
        if self._current is None or self._current[0] != file_id:
            return
        if self.controller.phase == "idle":
            return
        self._file_gens[file_id] = self._file_gens.get(file_id, 0) + 1
        self._value_cell = None
        self.popup.close()
        self.gobar.close_bar()
        self._fatal = None
        self._clear_late()
        self.controller.refresh()

    @guarded
    def _on_row_labels(self, labels: object) -> None:
        if isinstance(labels, RowLabels):
            self.controller.apply_row_labels(labels)

    @guarded
    def _on_paths(self, located: object) -> None:
        current = self._current
        if current is not None and getattr(located, "file_id", None) == current[0]:
            self._update_card(force=True)

    # =============================================================================== updates
    def _update_readouts(self) -> None:
        bar = self.slicebar
        if bar is None:
            return
        for dim, row in bar.rows.items():
            row.set_readout(self.controller.slider_readout(dim) or "")

    def _update_card(self, *, force: bool = False) -> None:
        """Show a scalar's value once its tile is stored (again after a format change or when
        reference paths arrive)."""
        c = self.controller
        geometry, info, current = c.geometry, c.info, self._current
        if geometry is None or geometry.kind != "scalar" or info is None or current is None:
            return
        if c.phase != "ready":
            return
        tile: GridTile | None = c.scalar_tile()
        if tile is None:
            if not self._card_seen:
                self.card.set_loading(name=info.name)
                self._card_seen = (None,)
            return
        seen = (id(tile), c.number_format, id(c.columns))
        if not force and seen == self._card_seen:
            return
        self._card_seen = seen
        paths = None  # the worker is unavailable: addresses without links
        if self._port.worker_available():
            paths = dict(self._port.paths_snapshot(current[0]))
        self.card.set_value(c.columns, tile, c.number_format, name=info.name, paths=paths)

    def _position_text(self) -> str:
        """ "Row 26,843,545,599 of 0–26,843,545,599", the current column and the selection's
        size (4.5.4)."""
        c = self.controller
        geometry = c.geometry
        if c.phase != "ready" or geometry is None or geometry.kind == "scalar":
            return ""
        nrows = c.rows.count
        lay = c.layout
        if nrows == 0 or lay.visual_count == 0:
            return ""
        selection = c.selection
        row, visual = selection.current
        row = min(max(row, 0), nrows - 1)
        parts = [f"Row {row:,} of 0–{nrows - 1:,}"]
        if 0 <= visual < lay.visual_count:
            logical = lay.logical(visual)
            if geometry.kind == "matrix":
                parts.append(f"Column {logical:,} of 0–{lay.count - 1:,}")
            elif geometry.kind == "record" and 0 <= logical < len(c.columns):
                parts.append(f"Column {_short(display_text(c.columns[logical].name))}")
        ranges = selection.ranges
        if len(ranges) == 1:
            box = ranges[0]
            if box.cells > 1:
                parts.append(
                    f"Selected {box.r1 - box.r0:,} × {box.c1 - box.c0:,} ({box.cells:,} cells)"
                )
        elif len(ranges) > 1:
            parts.append(f"Selected {selection.count():,} cells in {len(ranges):,} ranges")
        return " · ".join(parts)

    def _update_position(self) -> None:
        text = self._position_text()
        if text != self.position.text():
            self.position.setText(text)
            self.position.setAccessibleDescription(text)

    def position_text(self) -> str:
        """The position line's text."""
        return self.position.text()

    def open_banner_texts(self) -> list[str]:
        """The messages of the open-time banners, top to bottom."""
        out: list[str] = []
        for i in range(self._open_layout.count()):
            widget = self._open_layout.itemAt(i).widget()
            if isinstance(widget, Banner):
                out.append(widget.message())
        return out

    def late_kinds(self) -> list[str]:
        """The kinds of the late strip's banners, top to bottom."""
        return [k for k in _LATE_ORDER if k in self._late]

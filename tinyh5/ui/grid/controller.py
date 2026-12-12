"""One dataset view of the data grid: state, requests and cell lookups (M3 contract 4.4.4).

:class:`GridController` sits between the painted grid (``DataGrid``, the painter, the a11y
model) and the grid service (a :class:`~tinyh5.services.ports.GridPort`). It owns the view's
state: the open dataset's :class:`~tinyh5.services.grid_types.GridOpened` (reserved in
``decoded_strings`` while open, 3.6), the slice, the two 64-bit axes (:attr:`rows`,
:attr:`cols`), the :class:`~tinyh5.services.gridgeom.ColumnLayout`, the 64-bit
:class:`~tinyh5.services.gridgeom.Selection64`, the :class:`TileStore` of delivered tiles and the
:class:`TextCache` of formatted chunks.

Requests follow contract 3.3:

* :meth:`GridController.viewport_changed` computes the visible rows and columns (Python ints),
  the tiles they need (``TileGeometry.tiles``, O(visible tiles)) and the missing ones (needed −
  stored − in flight − failed). A non-empty missing set gives **one** visible request at
  ``Priority.VISIBLE`` with key ``("grid-vis", view)`` holding every needed tile that is not
  stored, failed or prefetching, ordered by distance from the viewport centre (scale tiles
  first); the coalescing key stops the previous visible request at its next tile.
* Heavy datasets (``TileGeometry.heavy``) wait until the viewport has been still for
  ``QUIET_MS``, unless every missing tile's read box is among the last ``DELIVERED_BOXES``
  delivered boxes (BlockCache hits) [RD14].
* After a scroll (not a jump) towards a tile edge, **one** prefetch request at
  ``Priority.PREFETCH`` with key ``("grid-pre", view)`` asks for the next tile row (or column) in
  the scroll direction [RD13].
* The generation is bumped only when what the cells mean changes: a new dataset, a slice or
  dimension change, a refresh, a granted or stopped raise (never on scroll [RD14]).

Painting reads only the stores (rule 0.13): :meth:`GridController.column_cells` returns cached
texts or formats one chunk of ``TEXT_CHUNK_ROWS`` rows with ``cells.format_column`` and keeps it.
Arriving tiles emit :attr:`GridController.rectsDirty` for their rectangles inside the viewport
only; reference addresses they hold go to ``GridPort.locate`` in one call.

:meth:`GridController.plot_selection` tells Plot Selected which columns the selection spans
(:class:`PlotSelection`, M4 contract 4.5.3): counted from the ranges and the layout's runs before
any column is listed, so a selection of 10^6 columns costs microseconds [UX5].

Milestone 5a (contract 4.5 #3) adds what the statistics pane and the export dialog read, built
the same way: :meth:`GridController.column_ref` (a column as a plot ``ColumnRef``),
:meth:`GridController.stats_selection` (:class:`StatsSelection`: the selected columns or the
current one, counted before listed) and :meth:`GridController.export_selection` /
:meth:`GridController.export_rows` (:class:`ExportSelection`: Copy's merged spans with the
columns as ``ColumnLayout.logical_runs`` runs and one shared spec for a matrix), so 10^6 matrix
columns cost O(runs), never a per-column tuple on the UI thread.

Milestone 5b (contract 4.5 #3, 3.6.4, 3.6.5):

* **Table targets** (``"<group>\x00table"``, a pandas key shown as one table) open like any
  1-D compound: ``GridOpened.table`` holds the plan, and the specs are rebuilt (Show Times as
  Numbers) with ``colspec.table_column_specs`` / ``table_index_spec``, so every column keeps its
  ``source``, its kind hint and its name. :meth:`GridController.column_ref` builds every series
  through ``services.tables.column_ref`` (rule 65): a table column is a ref of its source dataset
  named by the column, a pickled ("refused") column and every column of a table without rows
  have none, and no ref ever names a target. A PyTables table's header notes
  (``GridOpened.adapter.column_notes``) survive a rebuild (``colspec.with_notes``).
* :meth:`GridController.set_prefetch_screens` (``grid/prefetch_screens``, 3.5.4): the prefetch
  margin is ``max(PREFETCH_MIN_ROWS, n × visible rows)`` for ``n`` ≥ 1; 0 turns prefetch off.
* :meth:`GridController.apply_row_labels` (``GridService.rowLabelsReady``, 3.6.5): the CF
  auxiliary coordinate the worker found for a variable-length ``coordinates`` becomes the row
  scale of the open view (same view and generation) unless a dimension scale labels the rows;
  the old row-label tiles are dropped and the new ones requested. :meth:`row_scale_tooltip` is
  the corner's tooltip (the row labels' spec: "Row labels from the auxiliary coordinate …").

The controller never touches HDF5 and never formats more than a chunk per column per paint.

Thread: UI only.
"""

from __future__ import annotations

import bisect
import collections
import contextlib
import logging
import math
import operator
import posixpath
import time
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication

from tinyh5.core.adapters import split_target
from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import BudgetExceededError
from tinyh5.core.nodeinfo import NodeInfo, NodeKind
from tinyh5.core.refs import RefCell
from tinyh5.core.scrollmap import Axis
from tinyh5.core.util import fmt_bytes
from tinyh5.services import cells, tables, timefmt
from tinyh5.services.cells import NumberFormat
from tinyh5.services.colspec import (
    DEFAULT_WIDTH_CHARS,
    TIME_KINDS,
    ColumnSpec,
    column_specs,
    table_column_specs,
    table_index_spec,
    with_notes,
)
from tinyh5.services.describe import display_text
from tinyh5.services.errorinfo import ErrorInfo, error_info, plain_error
from tinyh5.services.goto import GotoTarget
from tinyh5.services.grid_types import (
    CellRequest,
    CellValue,
    Conventions,
    CopyRequest,
    CopyText,
    GridFailed,
    GridOpened,
    GridTile,
    GridTiles,
    LocatedAddrs,
    RowLabels,
    ScaleSpec,
    TileFailure,
    TileRequest,
)
from tinyh5.services.gridgeom import (
    AUTO_COLUMN_MAX_PX,
    DELIVERED_BOXES,
    MAX_COLUMN_PX,
    MIN_COLUMN_PX,
    PREFETCH_MIN_ROWS,
    QUIET_MS,
    CellMetrics,
    CellRange,
    ColumnCells,
    ColumnLayout,
    GridSelection,
    LayoutState,
    Selection64,
    SliceSpec,
    TileGeometry,
    TileKey,
)
from tinyh5.services.io_context import attr_text_nbytes
from tinyh5.services.plot_axes import plottable
from tinyh5.services.plot_types import MAX_SERIES, ColumnRef
from tinyh5.services.ports import BrowsePort, GridPort
from tinyh5.services.preferences import validate_prefetch_screens
from tinyh5.services.requests import Priority, ViewKey
from tinyh5.services.stats_types import STATS_MAX_COLUMNS
from tinyh5.ui.errors import guarded
from tinyh5.ui.grid.textcache import (
    TEXT_CHUNK_ROWS,
    TEXT_CHUNK_ROWS_SEQ,
    TextCache,
    TextKey,
)
from tinyh5.ui.grid.tilestore import Epoch, TileStore

__all__ = [
    "COPY_MAX_CELLS",
    "DATASET_ERROR_KINDS",
    "PAINT_TRACE_ENTRIES",
    "CopyDecision",
    "ExportSelection",
    "GridController",
    "GridPhase",
    "GridViewState",
    "PaintTrace",
    "PlotSelection",
    "StatsSelection",
]

log = logging.getLogger(__name__)

type GridPhase = Literal["idle", "opening", "ready", "empty", "error"]

#: Copy refuses more copied cells than this (``grid_jobs.COPY_MAX_CELLS``, 7 #4).
COPY_MAX_CELLS: Final = 100_000
#: Entries :class:`PaintTrace` keeps.
PAINT_TRACE_ENTRIES: Final = 512
#: Error kinds that put the Data tab into its error state when every tile of the first visible
#: request of a dataset (or slice) fails with one of them (contract 4.6 "Error").
DATASET_ERROR_KINDS: Final = frozenset(
    {
        "FilterUnavailableError",
        "UnsupportedDtypeError",
        "ChunkTooLargeError",
        "BudgetExceededError",
        "CorruptFileError",
        "FileChangedError",
        "FileGoneError",
    }
)
#: The file changed or went away: the stored cells may be stale and are dropped.
_FILE_ERROR_KINDS: Final = frozenset({"FileChangedError", "FileGoneError"})
#: ``GridService.DISCARDED``: a long read's "Discard Result" bumped the view behind the
#: controller's back; its tiles fail and the controller takes a new generation.
_DISCARDED_KIND: Final = "Discarded"
#: Kinds whose texts are numbers: right-aligned.
_RIGHT_KINDS: Final = frozenset({"float", "int", "bitfield", "complex", "timedelta64"})
_SEQ_KINDS: Final = frozenset({"array", "vlen"})
_REF_KINDS: Final = frozenset({"object_ref", "region_ref"})
_TIME_TEXT_KINDS: Final = frozenset(
    {"datetime64", "pandas_datetime", "cf_time", "time64", "unix_time"}
)
_ERROR_TEXT: Final = "⚠"
#: What a popover read stopped by a slice change ends with (as ``GridPort.cancel_cell``'s).
_CANCELLED: Final = plain_error("Cancelled", "The request was cancelled.")
#: A table of at most this many columns is described whole again when its specs are rebuilt
#: (Show Times as Numbers); a wider one only in its switched columns (5b).
_TABLE_REBUILD_ALL: Final = 256
#: Sources of scale tiles (``TileKey.source``).
_ROW_SCALE: Final = 1
_COL_SCALE: Final = 2
_SLIDER_SCALE: Final = 3


# =================================================================================== records
@dataclass(frozen=True, slots=True)
class GridViewState:
    """What ``GridState`` keeps per dataset for Back/Forward (UX25)."""

    spec: SliceSpec
    row_offset: int
    col_offset: int
    current: tuple[int, int]
    ranges: tuple[CellRange, ...]
    layout: LayoutState
    times_as_numbers: frozenset[int]


@dataclass(frozen=True, slots=True)
class CopyDecision:
    """What :meth:`GridController.copy` did. ``"copied"``: a scalar's value, synchronously;
    ``"too_many"``: more than :data:`COPY_MAX_CELLS` copied cells, with ``rows_that_fit``
    (``COPY_MAX_CELLS // columns``, at least 1) or, when one row alone is wider,
    ``columns_that_fit`` (``COPY_MAX_CELLS``) and the other 0."""

    action: Literal["started", "too_many", "nothing", "copied"]
    cells: int
    rows_that_fit: int
    columns_that_fit: int
    ranges: int


@dataclass(frozen=True, slots=True)
class PlotSelection:
    """What Plot Selected plots (M4 contract 4.5.3, 7 #2 [UX5]): ``columns`` are the plottable
    logical columns the selection spans, in file order (``None`` when there are more than the
    limit, so the caller shows the "at most 8 series" notice without a list); ``count`` is the
    number of distinct plottable columns, counted before listing; ``skipped`` the selected
    columns that cannot be plotted (``plot_axes.plottable`` gives a kind); ``rows`` is
    ``(min r0, max r1)`` of the ranges when they do not cover every row (the plot zooms X to
    them), else ``None``. Positions are Python ints."""

    columns: tuple[int, ...] | None
    count: int
    skipped: int
    rows: tuple[int, int] | None


#: Plot Selected with nothing to plot (no dataset open, a scalar, an empty grid).
_NO_PLOT_SELECTION: Final = PlotSelection((), 0, 0, None)


@dataclass(frozen=True, slots=True)
class StatsSelection:
    """What the Column Statistics pane computes (M5a contract 4.5 #3): the selected columns
    when the selection spans two or more columns, else the current column, in visible order.
    ``refs`` are the numeric ones (complex columns through ``Selector.ABS``), ``None`` when
    there are more than the limit (so the pane says "at most 8" without a list) and ``()`` when
    none is numeric; ``labels`` the grid's header names, one per ref; ``count`` the numeric
    columns, counted before any is listed; ``skipped`` the target's columns without statistics
    (text, opaque, references, ...). Positions are Python ints."""

    refs: tuple[ColumnRef, ...] | None
    labels: tuple[str, ...]
    count: int
    skipped: int


#: Statistics of nothing (no dataset open, a scalar, an empty grid).
_NO_STATS_SELECTION: Final = StatsSelection((), (), 0, 0)


@dataclass(frozen=True, slots=True)
class ExportSelection:
    """What an export of the grid writes (M5a contract 4.5 #3, ``ExportSpec``'s fields), in
    O(spans + runs + leaves): never one entry per matrix column on the UI thread.

    ``row_spans`` and ``col_spans`` are Copy's merged spans (grid rows, visible column
    positions; M3 7 #4); ``ranges`` the selected ranges in visible positions (``()`` for a row
    export); ``col_runs`` the exported columns as ``(logical start, length)`` runs in visible
    order (``ColumnLayout.logical_runs``); ``columns`` one spec per exported leaf of a compound,
    else exactly one (a matrix's columns share it); ``header_texts`` Copy with Headers' names
    (compounds and vectors; ``()`` for a matrix, whose header line the worker reads from the
    column scale); ``precisions`` the datetime precision shown, one per entry of ``columns``;
    ``cells`` the exported cells (Σ row spans × Σ column spans); ``rectangular`` whether the
    ranges cover that whole product (NPY needs it)."""

    row_spans: tuple[tuple[int, int], ...]
    ranges: tuple[CellRange, ...]
    col_spans: tuple[tuple[int, int], ...]
    col_runs: tuple[tuple[int, int], ...]
    columns: tuple[ColumnSpec, ...]
    header_texts: tuple[str, ...]
    precisions: tuple[str | None, ...]
    cells: int
    rectangular: bool


class PaintTrace:
    """Ring of the last ``capacity`` ``(part, started_ns, duration_ms)`` entries of paints and
    tile applications (the watchdog's stall report and the debug overlay read it). UI
    thread."""

    __slots__ = ("_ring",)

    def __init__(self, capacity: int = PAINT_TRACE_ENTRIES) -> None:
        self._ring: collections.deque[tuple[str, int, float]] = collections.deque(
            maxlen=max(1, operator.index(capacity))
        )

    def record(self, part: str, started_ns: int, duration_ms: float) -> None:
        self._ring.append((part, int(started_ns), float(duration_ms)))

    def entries(self) -> list[tuple[str, int, float]]:
        """The entries, oldest first."""
        return list(self._ring)

    def __len__(self) -> int:
        return len(self._ring)


class _WatchedSelection(Selection64):
    """A :class:`Selection64` that reports every change (a method call, or an assignment of
    ``anchor``, ``current`` or ``ranges``) once, so the controller emits ``selectionChanged``
    and ``currentChanged`` whoever changed it (the view's keys and mouse, the controller)."""

    __slots__ = ("_depth", "_notify")
    _depth: int
    _notify: Callable[[], None]

    def __init__(self, rows: int, cols: int, notify: Callable[[], None]) -> None:
        object.__setattr__(self, "_depth", 1)
        object.__setattr__(self, "_notify", notify)
        super().__init__(rows, cols)
        object.__setattr__(self, "_depth", 0)

    def __setattr__(self, name: str, value: object) -> None:
        object.__setattr__(self, name, value)
        if self._depth == 0 and name in ("anchor", "current", "ranges"):
            self._notify()

    @contextlib.contextmanager
    def _batch(self) -> Iterator[None]:
        object.__setattr__(self, "_depth", self._depth + 1)
        try:
            yield
        finally:
            object.__setattr__(self, "_depth", self._depth - 1)
        if self._depth == 0:
            self._notify()

    def set_extent(self, rows: int, cols: int) -> None:
        with self._batch():
            super().set_extent(rows, cols)

    def click(self, r: int, c: int) -> None:
        with self._batch():
            super().click(r, c)

    def shift_click(self, r: int, c: int) -> None:
        with self._batch():
            super().shift_click(r, c)

    def ctrl_click(self, r: int, c: int) -> None:
        with self._batch():
            super().ctrl_click(r, c)

    def drag(self, r: int, c: int) -> None:
        with self._batch():
            super().drag(r, c)

    def select_all(self) -> None:
        with self._batch():
            super().select_all()

    def select_rows(self, r0: int, r1: int) -> None:
        with self._batch():
            super().select_rows(r0, r1)

    def select_cols(self, c0: int, c1: int) -> None:
        with self._batch():
            super().select_cols(c0, c1)

    def collapse(self) -> None:
        with self._batch():
            super().collapse()

    def restore(self, current: tuple[int, int], ranges: Iterable[CellRange]) -> None:
        """Set the current cell (also the anchor) and the ranges, clipped to the extent."""
        with self._batch():
            kept = (g.clip(0, self.rows, 0, self.cols) for g in ranges)
            self.ranges = [g for g in kept if g is not None]
            self.anchor = self.current = self._cell(*current)


@dataclass(frozen=True, slots=True)
class _Visible:
    """The viewport in logical terms."""

    rows: tuple[int, int]  #: [r0, r1)
    columns: tuple[tuple[int, int, int, int], ...]  #: ColumnLayout.visible()
    logical: frozenset[int]
    runs: tuple[tuple[int, int], ...]  #: contiguous runs [c0, c1) of visible logical columns


def _runs(logicals: Iterable[int]) -> tuple[tuple[int, int], ...]:
    """Contiguous ``[start, stop)`` runs of a sequence of logical columns (in their order)."""
    out: list[list[int]] = []
    for c in logicals:
        if out and out[-1][1] == c:
            out[-1][1] = c + 1
        else:
            out.append([c, c + 1])
    return tuple((a, b) for a, b in out)


def _clip_span(a: int, b: int, lo: int, hi: int) -> tuple[int, int] | None:
    s, e = max(a, lo), min(b, hi)
    return (s, e) if s < e else None


# =================================================================================== controller
class GridController(QObject):
    """One dataset view's state and requests (see the module notes). UI thread.

    Signals (each ``Signal(object)`` unless noted; rows and columns are Python ints):
    ``opened`` (``GridOpened``, after columns, layout and axes are built), ``phaseChanged``
    (``GridPhase``), ``rectsDirty`` (logical ``(r0, r1, c0, c1)`` rectangles to repaint),
    ``headersDirty()``, ``warningsChanged`` (distinct read warnings), ``tileErrorsChanged``
    (``TileFailure``\\ s in the viewport), ``fatalError`` (``ErrorInfo``: the data cannot be
    shown), ``sliceShown()``, ``selectionChanged`` (``GridSelection | None``), ``currentChanged``
    (``(row, visual column)``), ``valueReady`` (``CellValue``: the receiver releases it),
    ``valueFailed`` (``ErrorInfo``), ``copyFinished`` (``CopyText`` already on the clipboard, or
    ``ErrorInfo``), and ``raiseChanged`` (bytes of the held temporary raise, 0 when none).
    """

    opened = Signal(object)
    phaseChanged = Signal(object)  # noqa: N815
    rectsDirty = Signal(object)  # noqa: N815
    headersDirty = Signal()  # noqa: N815
    warningsChanged = Signal(object)  # noqa: N815
    tileErrorsChanged = Signal(object)  # noqa: N815
    fatalError = Signal(object)  # noqa: N815
    sliceShown = Signal()  # noqa: N815
    selectionChanged = Signal(object)  # noqa: N815
    currentChanged = Signal(object)  # noqa: N815
    valueReady = Signal(object)  # noqa: N815
    valueFailed = Signal(object)  # noqa: N815
    copyFinished = Signal(object)  # noqa: N815
    raiseChanged = Signal(object)  # noqa: N815

    def __init__(
        self,
        grid: GridPort,
        browse: BrowsePort,
        budget: MemoryBudget,
        *,
        metrics: CellMetrics,
        view: ViewKey = ("grid", 0),
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._grid = grid
        self._browse = browse
        self._budget = budget
        self._metrics = metrics
        self._view: ViewKey = view
        self._vis_key: Hashable = ("grid-vis", view)
        self._pre_key: Hashable = ("grid-pre", view)
        self._fmt = NumberFormat()
        #: Screens of rows read ahead in the scroll direction (``grid/prefetch_screens``, 5b
        #: 3.5.4): 0 none, else the prefetch margin is that many visible screens.
        self._prefetch_screens = 1
        self._store = TileStore()
        self._text = TextCache(budget)
        self._trace = PaintTrace()
        self._file_gens: dict[int, int] = {}
        self._quiet = QTimer(self)
        self._quiet.setSingleShot(True)
        self._quiet.setTimerType(Qt.TimerType.PreciseTimer)
        self._quiet.setInterval(QUIET_MS)
        self._quiet.timeout.connect(self._on_quiet)
        self._shown = QTimer(self)
        self._shown.setSingleShot(True)
        self._shown.setInterval(0)
        self._shown.timeout.connect(self._on_slice_shown_timer)
        #: The 64-bit axes and the selection live as long as the controller (the view may keep
        #: references); a new dataset or new dimensions reset them in place.
        self.rows = Axis(0, metrics.row_px, 0)
        self.cols = Axis(0, 1, 0)
        self.selection: Selection64 = _WatchedSelection(0, 0, self._on_selection_touched)
        self.layout = ColumnLayout(0, metrics.width_for(DEFAULT_WIDTH_CHARS))
        self._building = 0
        self._reset()
        for name, slot in (
            ("opened", self._on_opened),
            ("tilesReady", self._on_tiles),
            ("conventionsReady", self._on_conventions),
            ("pathsReady", self._on_paths),
            ("cellReady", self._on_cell),
            ("copyReady", self._on_copy_ready),
            ("failed", self._on_failed),
        ):
            signal = getattr(grid, name, None)
            if signal is not None:
                signal.connect(slot)

    def _reset(self) -> None:
        """Forget the dataset (the stores are cleared by the caller)."""
        self._phase: GridPhase = "idle"
        self._file_id: int | None = None
        self._path: str | None = None
        self._gen: int | None = -1
        self._epoch: Epoch | None = None
        self._restore: GridViewState | None = None
        self._opened_payload: GridOpened | None = None
        self._opened_lease: BudgetLease | None = None
        self._info: NodeInfo | None = None
        self._spec: SliceSpec | None = None
        self._base_spec: SliceSpec | None = None
        self._geometry: TileGeometry | None = None
        self._base_geometry: TileGeometry | None = None
        #: specs as the attributes give them; ``_columns`` with "Show Times as Numbers" applied
        self._plain_columns: tuple[ColumnSpec, ...] = ()
        self._columns: tuple[ColumnSpec, ...] = ()
        self._numbers_spec: ColumnSpec | None = None
        #: ``_plain_columns`` (by identity) and the running count of its plottable columns
        self._plottable_memo: (
            tuple[tuple[ColumnSpec, ...], np.ndarray[Any, Any], np.ndarray[Any, Any]] | None
        ) = None
        self._attrs: dict[str, dict[str, object]] = {}
        self._root_attrs: dict[str, object] = {}
        self._pending: dict[str, frozenset[str]] = {}
        self._conventions_wanted = False
        #: (path, coordinates) of the late row labels the service was asked for (3.6.5) and
        #: has not answered for the current generation: asked again after a bump of this view
        #: (gate 3, review finding 5)
        self._labels_wanted: tuple[str, str] | None = None
        self._scales: dict[int, ScaleSpec] = {}
        self._scales_version = 0
        self._sources_memo: (
            tuple[SliceSpec, TileGeometry, int, dict[int, tuple[ScaleSpec, TileGeometry]]] | None
        ) = None
        self._times: set[int] = set()
        self._precision: dict[tuple[int, int], str] = {}
        self._group_starts: list[int] = []
        self._index_width = self._metrics.width_for(1)
        self._vis_inflight: set[TileKey] = set()
        self._pre_inflight: set[TileKey] = set()
        self._needed: tuple[TileKey, ...] = ()
        self._needed_set: frozenset[TileKey] = frozenset()
        self._protected: frozenset[TileKey] = frozenset()
        self._visible = _Visible((0, 0), (), frozenset(), ())
        self._boxes: collections.OrderedDict[tuple[int, int, int, int, int], None] = (
            collections.OrderedDict()
        )
        self._warnings: tuple[str, ...] = ()
        self._tile_errors: tuple[TileFailure, ...] = ()
        self._raise = 0
        self._probing = False
        self._probe_sent = False
        self._probe_ok = 0
        self._probe_failures: list[ErrorInfo] = []
        self._slice_pending = False
        self._cell_request: CellRequest | None = None
        self._copy_active = False
        self._last_first_row = 0
        self._last_col_offset = 0
        self._last_current: tuple[int, int] | None = None
        self._last_selection: tuple[tuple[int, int], tuple[CellRange, ...]] | None = None

    # =============================================================================== properties
    @property
    def phase(self) -> GridPhase:
        return self._phase

    @property
    def info(self) -> NodeInfo | None:
        """The open dataset's NodeInfo (the Slicer's, shared with the Inspector)."""
        return self._info

    @property
    def spec(self) -> SliceSpec | None:
        return self._spec

    @property
    def columns(self) -> tuple[ColumnSpec, ...]:
        """The column specs (one per leaf of a compound, else one for every grid column)."""
        return self._columns

    @property
    def paint_trace(self) -> PaintTrace:
        return self._trace

    @property
    def metrics(self) -> CellMetrics:
        return self._metrics

    @property
    def number_format(self) -> NumberFormat:
        return self._fmt

    @property
    def view_key(self) -> ViewKey:
        return self._view

    @property
    def file_id(self) -> int | None:
        return self._file_id

    @property
    def path(self) -> str | None:
        return self._path

    @property
    def epoch(self) -> Epoch | None:
        """``(file_id, file generation, path)`` of the open dataset; the file generation grows
        with every :meth:`refresh`."""
        return self._epoch

    @property
    def geometry(self) -> TileGeometry | None:
        """The tile geometry of the current slice."""
        return self._geometry

    @property
    def opened_payload(self) -> GridOpened | None:
        """The ``GridOpened`` the view was built from (conventions not applied)."""
        return self._opened_payload

    @property
    def scales(self) -> Mapping[int, ScaleSpec]:
        """The dimension scales by dimension (conventions applied)."""
        return dict(self._scales)

    @property
    def index_width(self) -> int:
        """Width of the index column, fixed for the dataset: ``len(f"{nrows - 1:,}")``
        characters [GR12]."""
        return self._index_width

    @property
    def row_label_width(self) -> int:
        """Width of the row-label column (0 without a row scale)."""
        source = self._sources().get(_ROW_SCALE)
        if source is None or source[0].column is None:
            return 0
        chars = cells.width_chars(source[0].column, self._fmt)
        return min(self._metrics.width_for(chars), AUTO_COLUMN_MAX_PX)

    @property
    def raised(self) -> int:
        """Bytes of the temporary raise every read of the view carries (0: none)."""
        return self._raise

    @property
    def times_as_numbers(self) -> frozenset[int]:
        """Logical columns switched to "Show Times as Numbers" (session only)."""
        return frozenset(self._times)

    @property
    def prefetch_screens(self) -> int:
        """Screens of rows read ahead in the scroll direction (0: no prefetch)."""
        return self._prefetch_screens

    @property
    def store(self) -> TileStore:
        """The delivered tiles (read only: the controller manages them)."""
        return self._store

    @property
    def text_cache(self) -> TextCache:
        """The formatted chunks (read only: the controller manages them)."""
        return self._text

    @property
    def warnings(self) -> tuple[str, ...]:
        return self._warnings

    @property
    def tile_errors(self) -> tuple[TileFailure, ...]:
        """Failed tiles in the viewport."""
        return self._tile_errors

    @property
    def needed(self) -> tuple[TileKey, ...]:
        """Tiles the viewport needs (scale tiles first), as of the last viewport change."""
        return self._needed

    @property
    def in_flight(self) -> frozenset[TileKey]:
        """Tiles requested and not delivered yet (visible and prefetch requests)."""
        return frozenset(self._vis_inflight | self._pre_inflight)

    @property
    def filled(self) -> bool:
        """Every tile the viewport needs is stored or failed and no visible request or quiet
        wait is pending (the "viewport filled" of the scenarios)."""
        if self._phase != "ready" or self._vis_inflight or self._quiet.isActive():
            return self._phase in ("empty", "error")
        store = self._store
        return all(k in store or store.failed(k) is not None for k in self._needed)

    # =============================================================================== dataset
    def set_metrics(self, metrics: CellMetrics) -> None:
        """A font or theme change: default widths and the index width are recomputed (widths
        the user set stay), the row height follows, everything repaints."""
        if metrics == self._metrics:
            return
        first = self.rows.first_item
        self._metrics = metrics
        self.rows.item_px = max(1, metrics.row_px)
        self.rows.set_offset(first * self.rows.item_px)
        if self._geometry is not None and self._spec is not None:
            self.layout.set_defaults(*self._default_widths())
            self.cols.resize(count=self.layout.total_px)
            self._index_width = self._metrics.width_for(len(f"{max(self._nrows() - 1, 0):,}"))
        self.headersDirty.emit()
        self._dirty_all()
        self.viewport_changed(jump=True)

    def open(self, file_id: int, path: str, state: GridViewState | None = None) -> None:
        """Show the dataset at ``path``: bumps the view and asks the service to open it
        (phase ``"opening"`` until ``opened``); ``state`` restores a view of it (Back/Forward)."""
        self.close()
        self._file_id = operator.index(file_id)
        self._path = path
        self._restore = state
        self._gen = None  # a synchronous port may answer inside open()
        self._set_phase("opening")
        gen = self._grid.open(self._view, self._file_id, path)
        if self._gen is None:
            self._gen = gen

    def close(self) -> None:
        """Close the view: its requests, popover read, copy and raise end, every stored tile,
        the text cache and the ``GridOpened`` reservation are released (3.9)."""
        if self._file_id is None and self._phase == "idle":
            return
        view = self._view
        had_dataset = self._spec is not None
        self._quiet.stop()
        self._shown.stop()
        self._grid.bump(view)
        self._grid.cancel_tiles(view)
        if self._cell_request is not None:
            self._cell_request = None  # its Cancelled reply is not reported
            self._grid.cancel_cell(view)
        if self._copy_active:
            self._copy_active = False
            self._grid.cancel_copy(view)
        raised = self._drop_raise()
        self._store.clear()
        self._store.clear_failed()
        self._text.release()
        if self._opened_lease is not None:
            self._opened_lease.release()
        self._building += 1
        try:
            self._reset()
            self.layout = ColumnLayout(0, self._metrics.width_for(DEFAULT_WIDTH_CHARS))
            self.rows.resize(count=0)
            self.rows.set_offset(0)
            self.cols.resize(count=0)
            self.cols.set_offset(0)
            self.selection.set_extent(0, 0)
            self.selection.ranges = []
            self.selection.anchor = self.selection.current = (0, 0)
        finally:
            self._building -= 1
        if raised:
            self.raiseChanged.emit(0)
        self.phaseChanged.emit("idle")
        if had_dataset:
            self.selectionChanged.emit(None)

    def refresh(self) -> None:
        """Re-open after the file was refreshed or changed on disk: a new epoch (tiles of the
        old file never show), failed keys cleared, the view state kept."""
        if self._file_id is None or self._path is None:
            return
        file_id, path = self._file_id, self._path
        state = self.snapshot() or self._restore
        self._file_gens[file_id] = self._file_gens.get(file_id, 0) + 1
        self.open(file_id, path, state)

    # =============================================================================== viewport
    def set_viewport(self, width_px: int, height_px: int) -> None:
        """The cells viewport's size in pixels."""
        width_px = max(0, operator.index(width_px))
        height_px = max(0, operator.index(height_px))
        if width_px == self.cols.view_px and height_px == self.rows.view_px:
            return
        self.rows.resize(view_px=height_px)
        self.cols.resize(view_px=width_px)
        self.viewport_changed(jump=True)

    def viewport_changed(self, *, jump: bool) -> None:
        """The viewport moved, resized or its columns changed: request what it needs (3.3).
        ``jump`` (thumb drag, Go to Row, Home/End, resize) makes no prefetch."""
        if self._phase != "ready" or self._geometry is None or self._spec is None:
            return
        geometry = self._geometry
        vis = self._compute_visible()
        self._visible = vis
        data, scales = self._needed_keys(vis)
        needed = (*scales, *data)
        self._needed = needed
        self._needed_set = frozenset(needed)
        first = self.rows.first_item
        d_rows = first - self._last_first_row
        d_cols = self.cols.offset - self._last_col_offset
        self._last_first_row = first
        self._last_col_offset = self.cols.offset
        prefetch: list[TileKey] = []
        direction: Literal["down", "up", "right", "left"] | None = None
        if d_rows:
            direction = "down" if d_rows > 0 else "up"
        elif d_cols:
            direction = "right" if d_cols > 0 else "left"
        if not jump and direction is not None and abs(d_rows) <= geometry.tile_rows:
            prefetch = self._prefetch_keys(vis, direction)
        self._protected = self._needed_set | frozenset(prefetch)
        self._request_visible(needed, from_timer=False)
        if prefetch:
            self._request_prefetch(prefetch)
        self._update_tile_errors()
        self._check_slice_shown()

    def set_slice(self, spec: SliceSpec) -> None:
        """Show another slice (slider indices) or other row/column dimensions. Bumps the view;
        tiles of other slices stay in the store. A slider change keeps the offsets, layout,
        current cell and selection; a dimension change rebuilds the axes and the layout and
        collapses the selection to the current cell (transposed on a swap)."""
        old = self._spec
        if old is None or self._info is None or spec == old:
            return
        if spec.shape != old.shape:
            raise ValueError(f"slice {spec} does not fit the shape {old.shape}")
        dims_changed = (spec.row_dim, spec.col_dim) != (old.row_dim, old.col_dim)
        # The state first (a slot of any signal below may already ask for the new viewport) ...
        raised = self._drop_raise()
        self._new_generation()
        self._store.clear_failed()
        self._spec = spec
        self._start_probe()
        self._slice_pending = True
        if dims_changed:
            old_row, old_col = self.selection.current
            old_logical = self._logical_of(old_col)
            swap = spec.col_dim is not None and (spec.row_dim, spec.col_dim) == (
                old.col_dim,
                old.row_dim,
            )
            self._geometry = self._geometry_for(spec)
            self._precision.clear()
            self._building += 1
            try:
                self._build_view()
                if swap and old_logical is not None:
                    self._place_current(old_logical, old_row)
            finally:
                self._building -= 1
        # ... then what it tells the world.
        request = self._cell_request
        if request is not None:
            self._grid.cancel_cell(self._view)  # answered with failed(op="cell"): Cancelled
            if self._cell_request is request:  # not answered at once: the popover closes anyway
                self._cell_request = None
                self.valueFailed.emit(_CANCELLED)
        if raised:
            self.raiseChanged.emit(0)
        if dims_changed:
            self._on_selection_touched()
        self._request_conventions()
        if self._phase == "error":
            self._set_phase(self._content_phase())
        self.headersDirty.emit()
        self._dirty_all()
        self.viewport_changed(jump=True)
        if self._phase != "ready":
            self._schedule_slice_shown()

    def set_prefetch_screens(self, n: int) -> None:
        """Read ``n`` screens of rows ahead in the scroll direction (Settings > Data >
        Prefetch, 3.5.4): one of ``preferences.PREFETCH_CHOICES`` (0, 1, 2, 4), else
        ``ValueError``. The next scroll uses it; nothing is read or dropped now. 0 turns
        prefetch off (visible tiles are still read)."""
        self._prefetch_screens = validate_prefetch_screens(n)

    def set_number_format(self, fmt: NumberFormat) -> None:
        """New number formats: texts are formatted again from the stored tiles and the default
        widths of the columns the user has not resized follow (5.2). No value is read again."""
        if fmt == self._fmt:
            return
        self._fmt = fmt
        self._text.clear()
        if self._geometry is not None and self._spec is not None:
            self.layout.set_defaults(*self._default_widths())
            self.cols.resize(count=self.layout.total_px)
        self.headersDirty.emit()
        self._dirty_all()
        self.viewport_changed(jump=True)

    def set_times_as_numbers(self, logical: int, on: bool) -> None:
        """Show one time column's stored numbers instead of timestamps (session only)."""
        if self._info is None or self._geometry is None:
            return
        logical = operator.index(logical)
        if not 0 <= logical < self.layout.count:
            return
        if on:
            if self._base_spec_of(logical).kind not in TIME_KINDS or logical in self._times:
                return
            self._times.add(logical)
        else:
            if logical not in self._times:
                return
            self._times.discard(logical)
        self._rebuild_specs()
        self._text.clear()
        self.headersDirty.emit()
        self._dirty_all()

    def is_time_column(self, logical: int) -> bool:
        """The column shows times (or is a time column shown as numbers)."""
        if self._info is None or not 0 <= logical < self.layout.count:
            return False
        return logical in self._times or self._base_spec_of(logical).kind in TIME_KINDS

    def move_column(self, delta: int) -> None:
        """Move the current column ``delta`` visual places (keyboard Move Column Left/Right);
        the current cell stays on it."""
        n = self.layout.visual_count
        if n < 2 or not delta:
            return
        row, v = self.selection.current
        target = min(max(v + operator.index(delta), 0), n - 1)
        if target == v:
            return
        self.layout.move(v, target)
        self._building += 1
        try:
            self.selection.current = (row, target)
            self.selection.collapse()
        finally:
            self._building -= 1
        self._ensure_column_visible(target)
        self._after_layout_change()
        self._on_selection_touched()

    def resize_column(self, delta_chars: int) -> None:
        """Widen or narrow the current column by ``delta_chars`` characters (``ceil(advance)``
        px each) within ``[MIN_COLUMN_PX, MAX_COLUMN_PX]``, as a user resize."""
        if self.layout.visual_count == 0 or not delta_chars:
            return
        logical = self._logical_of(self.selection.current[1])
        if logical is None:
            return
        step = max(1, math.ceil(self._metrics.advance))
        width = self.layout.width(logical)
        new = min(max(width + operator.index(delta_chars) * step, MIN_COLUMN_PX), MAX_COLUMN_PX)
        if new == width and self.layout.user_resized(logical):
            return
        self.layout.set_width(logical, new, user=True)
        self._after_layout_change()

    def select_all(self) -> None:
        """Select every cell (10^16 at 10^10 × 10^6: the selection is ranges, not cells)."""
        self.selection.select_all()
        self._dirty_all()

    def plot_selection(self, limit: int = MAX_SERIES) -> PlotSelection:
        """The columns Plot Selected plots (:class:`PlotSelection`, M4 4.5.3 [UX5]): the
        distinct columns the selection's ranges span (hidden columns are not selected), counted
        before they are listed, so Select All of 10^6 columns costs O(ranges + layout runs),
        never O(columns); only plottable columns count against ``limit``. A matrix's columns
        share one type; a compound's leaves are checked one by one (once per spec set). With no
        dataset open, a scalar or an empty grid: no columns, count 0."""
        limit = operator.index(limit)
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        geometry = self._geometry
        if self._phase != "ready" or geometry is None or self._spec is None:
            return _NO_PLOT_SELECTION
        nrows, visual_count = self.rows.count, self.layout.visual_count
        if geometry.kind == "scalar" or nrows == 0 or visual_count == 0 or not self._plain_columns:
            return _NO_PLOT_SELECTION
        row_spans, col_spans = self.selection.spans()
        spans = self._logical_spans(col_spans)
        total = sum(b - a for a, b in spans)
        if total == 0:
            return _NO_PLOT_SELECTION
        rows: tuple[int, int] | None = None
        if row_spans and row_spans != ((0, nrows),):
            rows = (row_spans[0][0], row_spans[-1][1])
        if self._multi():
            ok, running = self._plottable_columns()
            count = sum(int(running[b]) - int(running[a]) for a, b in spans)
            columns: tuple[int, ...] | None = None
            if count <= limit:
                columns = tuple(a + int(i) for a, b in spans for i in np.flatnonzero(ok[a:b]))
            return PlotSelection(columns, count, total - count, rows)
        if plottable(self._plain_columns[0]) is not None:
            return PlotSelection((), 0, total, rows)
        listed = None
        if total <= limit:
            listed = tuple(c for a, b in spans for c in range(a, b))
        return PlotSelection(listed, total, 0, rows)

    # =============================================================================== statistics
    def column_ref(self, logical: int, path: str) -> ColumnRef | None:
        """The series of logical column ``logical`` along the grid's row dimension at the
        grid's slice, as a :class:`ColumnRef` of the dataset at ``path`` (the window's
        ``_grid_ref`` rule, M4 7 #6): a compound's field, a matrix column or a 1-D dataset.
        None without an open dataset, for a scalar or a column outside the grid.

        Built by ``services.tables.column_ref`` (5b rule 65): a table target's column is the
        ref of its source dataset (a block column, a ``table`` field, an element of a values
        block) named by the column; a pickled column and a column of a table without rows
        give None (nothing to plot or count). A ref never names a table target."""
        spec, columns = self._spec, self._columns
        if spec is None or self._info is None or not columns or not path or spec.row_dim < 0:
            return None
        logical = operator.index(logical)
        if not 0 <= logical < self.layout.count:
            return None
        if len(columns) > 1:
            if logical >= len(columns):  # pragma: no cover - a compound's count is its leaves
                return None
            column = columns[logical]
        else:
            column = columns[0]
        index = list(spec.index)
        if not column.member_path and column.source is None and spec.col_dim is not None:
            if not 0 <= logical < spec.shape[spec.col_dim]:
                return None
            index[spec.col_dim] = logical
        try:
            return tables.column_ref(path, column, spec.row_dim, tuple(index))
        except ValueError:  # a malformed source (a hostile plan): nothing to plot or count
            log.warning("no series for column %d of %r", logical, path, exc_info=True)
            return None

    def stats_selection(self, limit: int = STATS_MAX_COLUMNS) -> StatsSelection:
        """The columns the statistics pane computes (:class:`StatsSelection`, M5a 4.5 #3): the
        selected columns in visible order when the selection spans two or more columns, else
        the current column. They are counted from the layout's runs before any is listed, so a
        selection of 10^6 matrix columns costs O(ranges + runs); only numeric columns (the
        plot's ``plottable`` rule) count against ``limit``. No dataset, a scalar or an empty
        grid select nothing."""
        limit = operator.index(limit)
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        geometry, path = self._geometry, self._path
        if self._phase != "ready" or geometry is None or self._spec is None or path is None:
            return _NO_STATS_SELECTION
        visual_count = self.layout.visual_count
        if geometry.kind == "scalar" or self.rows.count == 0 or visual_count == 0:
            return _NO_STATS_SELECTION
        if not self._plain_columns:
            return _NO_STATS_SELECTION
        _, col_spans = self.selection.spans()
        runs: list[tuple[int, int]] = []
        if sum(b - a for a, b in col_spans) >= 2:
            for a, b in col_spans:
                runs.extend(self.layout.logical_runs(a, b))
        else:
            current = self.selection.current[1]
            if not 0 <= current < visual_count:
                return _NO_STATS_SELECTION
            runs.append((self.layout.logical(current), 1))
        total = sum(n for _, n in runs)
        if self._multi():
            ok, running = self._plottable_columns()
            count = sum(int(running[a + n]) - int(running[a]) for a, n in runs)
            if count > limit:
                return StatsSelection(None, (), count, total - count)
            logicals = [a + int(i) for a, n in runs for i in np.flatnonzero(ok[a : a + n])]
        else:
            if plottable(self._plain_columns[0]) is not None:
                return StatsSelection((), (), 0, total)
            count = total
            if count > limit:
                return StatsSelection(None, (), count, 0)
            logicals = [c for a, n in runs for c in range(a, a + n)]
        refs: list[ColumnRef] = []
        labels: list[str] = []
        for logical in logicals:
            ref = self.column_ref(logical, path)
            if ref is None:  # pragma: no cover - every listed column is inside the grid
                continue
            if self._base_spec_of(logical).kind == "complex":
                ref = replace(ref, part=Selector.ABS)
            refs.append(ref)
            labels.append(self._stats_label(logical))
        return StatsSelection(tuple(refs), tuple(labels), count, total - count)

    def _stats_label(self, logical: int) -> str:
        """A column's name in the statistics pane: its header's first line (a matrix column
        whose column-scale value is still loading: its index)."""
        line1, _ = self.header(logical)
        return line1 if line1 is not None else f"{logical:,}"

    # =============================================================================== export
    def export_selection(self) -> ExportSelection | None:
        """What Export Selection writes (:class:`ExportSelection`, M5a 4.5 #3): Copy's merged
        row and column spans of the selection's ranges (M3 7 #4), the columns as runs. None
        without a ready dataset, for a scalar, an empty grid or no selected cell."""
        geometry = self._geometry
        if self._phase != "ready" or geometry is None or self._spec is None:
            return None
        if geometry.kind == "scalar" or self.rows.count == 0 or self.layout.visual_count == 0:
            return None
        nrows, visual_count = self.rows.count, self.layout.visual_count
        clipped = (g.clip(0, nrows, 0, visual_count) for g in self.selection.ranges)
        ranges = tuple(g for g in clipped if g is not None)
        if not ranges:
            return None
        box = Selection64(nrows, visual_count)
        box.ranges = list(ranges)
        row_spans, col_spans = box.spans()
        runs: list[tuple[int, int]] = []
        for a, b in col_spans:
            runs.extend(self.layout.logical_runs(a, b))
        cells_n = box.copy_cells()
        rectangular = len(ranges) == 1 or box.count() == cells_n
        return self._export(row_spans, ranges, col_spans, _join_runs(runs), cells_n, rectangular)

    def export_rows(self, r0: int, r1: int) -> ExportSelection:
        """Rows ``[r0, r1)`` (clamped to the grid) of every visible column (hidden columns are
        left out), for the export dialog's Rows and Whole-dataset scopes and its context
        (O(runs + leaves)). Works on a ready dataset, a scalar (one row) and an empty one;
        raises ``RuntimeError`` when no dataset is open or it failed to open."""
        geometry = self._geometry
        if self._phase not in ("ready", "empty") or geometry is None or self._spec is None:
            raise RuntimeError("the grid has no open dataset to export")
        nrows = self.rows.count
        a = min(max(operator.index(r0), 0), nrows)
        b = min(max(operator.index(r1), 0), nrows)
        row_spans = ((a, b),) if b > a else ()
        visual_count = self.layout.visual_count
        col_spans = ((0, visual_count),) if visual_count else ()
        runs = self.layout.logical_runs(0, visual_count)
        cells_n = (b - a) * visual_count if b > a else 0
        return self._export(row_spans, (), col_spans, runs, cells_n, True)

    def _export(  # noqa: PLR0917  (the ExportSelection fields)
        self,
        row_spans: tuple[tuple[int, int], ...],
        ranges: tuple[CellRange, ...],
        col_spans: tuple[tuple[int, int], ...],
        runs: tuple[tuple[int, int], ...],
        cells_n: int,
        rectangular: bool,
    ) -> ExportSelection:
        """The :class:`ExportSelection` of these spans and runs, with the columns, header
        texts and precisions they need (one shared spec for a matrix)."""
        geometry, _ = self._open_state()
        if geometry.kind == "matrix":
            spec = self._matrix_export_spec(runs)
            precision = self._runs_precision(runs) if spec.kind in _TIME_TEXT_KINDS else None
            columns: tuple[ColumnSpec, ...] = (spec,)
            texts: tuple[str, ...] = ()
            precisions: tuple[str | None, ...] = (precision,)
        else:
            plain = self._plain_columns
            if len(plain) > 1 or (plain and plain[0].member is not None):
                logicals = [a + k for a, n in runs for k in range(n)]  # one per leaf
            else:
                logicals = [runs[0][0] if runs else 0]  # a vector's (or a scalar's) one column
            columns = tuple(self._spec_of(c) for c in logicals)
            texts = tuple(self._copy_header(c) for c in logicals)
            precisions = tuple(self._precision.get((0, c)) for c in logicals)
        return ExportSelection(
            row_spans=tuple(row_spans),
            ranges=tuple(ranges),
            col_spans=tuple(col_spans),
            col_runs=tuple(runs),
            columns=columns,
            header_texts=texts,
            precisions=precisions,
            cells=cells_n,
            rectangular=rectangular,
        )

    def _matrix_export_spec(self, runs: Sequence[tuple[int, int]]) -> ColumnSpec:
        """The one spec a matrix exports with: the dataset's, or its numbers spec when every
        exported column is shown with "Show Times as Numbers" (O(times × log runs))."""
        plain = self._plain_columns[0]
        times = self._times
        if not times:
            return plain
        index = _RunIndex(runs)
        inside = sum(1 for c in times if c in index)
        if inside and inside == index.count:
            return self._spec_of(next(iter(times)))
        return plain

    def _runs_precision(self, runs: Sequence[tuple[int, int]]) -> str | None:
        """The finest datetime precision shown in the exported matrix columns (Copy's
        precision per column, shared by the one spec), or None when none is known."""
        index = _RunIndex(runs)
        found: str | None = None
        for (source, logical), precision in self._precision.items():
            if source == 0 and logical in index:
                found = timefmt.finer(found, precision)
        return found

    # =============================================================================== CellSource
    def column_cells(self, visual: int, logical: int, r0: int, r1: int) -> ColumnCells:
        """Texts and styles of rows ``[r0, r1)`` of one column: cached chunks, or one chunk
        formatted now and kept; ``None`` texts for tiles not loaded (placeholders), ``"⚠"`` for
        tiles that failed. No I/O (rule 0.13)."""
        del visual
        n = max(0, r1 - r0)
        texts: list[str | None] = [None] * n
        styles = bytearray(n)
        geometry, spec = self._geometry, self._spec
        if geometry is None or spec is None or n == 0 or not 0 <= logical < self.layout.count:
            return ColumnCells(texts, styles, False)
        column = self._spec_of(logical)
        right = column.kind in _RIGHT_KINDS
        if column.pending:
            return ColumnCells(texts, styles, right)
        dims = (spec.row_dim, spec.col_dim)
        tc = self._tile_col(logical)
        self._fill(
            texts,
            styles,
            (r0, r1),
            logical=logical,
            spec=column,
            geometry=geometry,
            source=0,
            dims=dims,
            index=spec.index,
            tc=tc,
        )
        return ColumnCells(texts, styles, right)

    def row_labels(self, r0: int, r1: int) -> ColumnCells | None:
        """Row-scale values of rows ``[r0, r1)``, or None when the row dimension has no scale
        with values."""
        source = self._sources().get(_ROW_SCALE)
        spec = self._spec
        if source is None or spec is None or source[0].column is None:
            return None
        geometry = source[1]
        column = source[0].column
        n = max(0, r1 - r0)
        texts: list[str | None] = [None] * n
        styles = bytearray(n)
        right = column.kind in _RIGHT_KINDS
        if n == 0 or column.pending:
            return ColumnCells(texts, styles, right)
        dims = (spec.row_dim, spec.col_dim)
        self._fill(
            texts,
            styles,
            (r0, r1),
            logical=0,
            spec=column,
            geometry=geometry,
            source=_ROW_SCALE,
            dims=dims,
            index=(),
            tc=0,
        )
        return ColumnCells(texts, styles, right)

    def header(self, logical: int) -> tuple[str | None, str]:
        """``(line 1, line 2)`` of a column header: the leaf name, the dataset name, the column
        index or the column scale's value (None while its tile loads); the type text."""
        info, geometry = self._info, self._geometry
        if info is None or geometry is None or not self._columns:
            return ("", "")
        spec = self._spec_of(logical)
        line2 = spec.type_text
        if geometry.kind == "matrix":
            if self._sources().get(_COL_SCALE) is not None:
                return (self._scale_text(_COL_SCALE, logical), line2)
            return (f"{logical:,}", line2)
        if spec.name:
            return (display_text(spec.name), line2)
        return (display_text(info.name), line2)

    def corner_text(self) -> str:
        """The row dimension's label: ``"row"`` for 1-D, else the dimension label, the scale's
        name or ``"dim {d}"``."""
        info, spec = self._info, self._spec
        if info is None or spec is None or spec.row_dim < 0:
            return ""
        if len(spec.shape) <= 1:
            return "row"
        d = spec.row_dim
        label = info.dim_labels[d] if d < len(info.dim_labels) else ""
        if label:
            return display_text(label)
        scale = self._scales.get(d)
        if scale is not None:
            return display_text(scale.name)
        return f"dim {d}"

    def header_tooltip(self, logical: int) -> str:
        """A header's tooltip: its full first line and the column spec's tooltip."""
        if self._info is None or not self._columns:
            return ""
        line1, _ = self.header(logical)
        spec = self._spec_of(logical)
        parts = [line1] if line1 and line1 != spec.tooltip.split("\n", 1)[0] else []
        if spec.tooltip:
            parts.append(spec.tooltip)
        return "\n".join(parts)

    def slider_readout(self, dim: int) -> str | None:
        """``"{scale} = {value}"`` of a slider dimension's scale at its index, or None (no
        scale, or its tile not loaded yet)."""
        spec = self._spec
        if spec is None or dim not in spec.sliders:
            return None
        source = _SLIDER_SCALE + dim
        if source not in self._sources():
            return None
        text = self._scale_text(source, spec.index[dim])
        if text is None:
            return None
        return f"{display_text(self._scales[dim].name)} = {text}"

    def row_scale_tooltip(self) -> str:
        """The corner's tooltip while the rows have labels: the row scale's spec tooltip (an
        auxiliary coordinate's starts with "Row labels from the auxiliary coordinate {name}",
        5.4; a table's index names its column), "" without row labels."""
        found = self._sources().get(_ROW_SCALE)
        if found is None or found[0].column is None:
            return ""
        scale, _geometry = found
        tooltip = scale.column.tooltip if scale.column is not None else ""
        return tooltip or display_text(scale.name)

    def apply_row_labels(self, labels: RowLabels) -> None:
        """A late row-label change (``GridService.rowLabelsReady``, 5b 3.6.5): the CF
        auxiliary coordinate the worker found for a variable-length ``coordinates`` becomes the
        row scale of the open view. Applied only to this view's current generation and path,
        to a scale of the dataset's row-dimension length, and never over a dimension scale with
        values (M3's rows keep their labels); a phantom dimension (a netCDF name without
        values) is replaced. Row-label tiles of a replaced auxiliary coordinate are dropped
        (the view takes a new generation so none of them lands late), the headers repaint and
        the new labels' tiles are requested. ``labels.scale`` None changes nothing (the
        coordinate names are in the header tooltips once the conventions are applied)."""
        if labels.view != self._view or labels.gen != self._gen or labels.path != self._path:
            return
        info, spec, scale = self._info, self._spec, labels.scale
        if info is None or spec is None or self._phase not in ("ready", "empty"):
            return  # still wanted: asked again after the next bump of this view
        self._labels_wanted = None
        if scale is None:
            return
        shape = info.shape or ()
        if not 0 <= scale.dim < len(shape) or shape[scale.dim] != scale.length:
            return
        if scale.phantom or scale.column is None:
            return
        if scale.column.pending:
            # the coordinate's own variable-length conventions are not read for a late label
            # (11.2): its stored numbers are shown rather than placeholders that never fill
            scale = replace(scale, column=replace(scale.column, pending=False))
        old = self._scales.get(scale.dim)
        if old is not None and not old.phantom and old.column is not None:
            if not old.auxiliary or old == scale:
                return  # a dimension scale labels these rows (M3), or it is applied already
            self._new_generation()  # a former coordinate's tiles in flight become stale
        self._scales[scale.dim] = scale
        self._scales_version += 1
        for key in self._store.discard_source(_ROW_SCALE):
            self._text.drop_tile(key)
        self.headersDirty.emit()
        self._dirty_all()
        self.viewport_changed(jump=True)

    def scalar_tile(self) -> GridTile | None:
        """The value of a scalar dataset (the value card shows it), once delivered."""
        geometry, spec = self._geometry, self._spec
        if geometry is None or spec is None or geometry.kind != "scalar":
            return None
        return self._store.get(TileKey(0, (spec.row_dim, spec.col_dim), spec.index, 0, 0))

    # =============================================================================== cell queries
    def tooltip(self, row: int, logical: int) -> str | None:
        """A loaded cell's tooltip (at most 1,000 characters), the error of a failed tile, or
        None. No I/O."""
        cell = self._cell(row, logical)
        if cell is None:
            return None
        tile, key, local, i = cell
        where = self._where(row, logical)
        if tile is None:
            error = self._store.failed(key)
            if error is None:
                return None
            return "\n".join(part for part in (where, error.user_message) if part)
        spec = self._spec_of(logical)
        if spec.pending:
            return None
        value, length, ref = self._value(tile, local, i)
        return cells.tooltip(
            value, spec, self._fmt, where=where, length=length, ref=ref, path=self._path_for(ref)
        )

    def cell_flags(self, row: int, logical: int) -> int | None:
        """Style code and flags of a loaded cell (``ERROR`` for a failed tile), None when it is
        not loaded."""
        cell = self._cell(row, logical)
        if cell is None:
            return None
        tile, key, local, i = cell
        if tile is None:
            return cells.ERROR if self._store.failed(key) is not None else None
        spec = self._spec_of(logical)
        if spec.pending:
            return None
        ch = self._chunk_rows(spec)
        _, styles = self._chunk(tile, local, i // ch, spec=spec, logical=logical, source=0)
        return styles[i % ch]

    def reference(
        self, row: int, logical: int
    ) -> tuple[int, str, tuple[tuple[int, int], ...] | None] | None:
        """``(file_id, target path, region bounding box or None)`` of a reference cell whose
        target has a path (a link), else None."""
        cell = self._cell(row, logical)
        if cell is None or self._file_id is None:
            return None
        tile, _, local, i = cell
        if tile is None:
            return None
        refs = tile.refs.get(local)
        if not refs or i >= len(refs):
            return None
        ref = refs[i]
        if ref.kind not in ("object", "region") or ref.addr < 0:
            return None
        path = self._grid.path_of(self._file_id, ref.addr)
        if not path:
            return None
        return (self._file_id, path, ref.bbox if ref.kind == "region" else None)

    # =============================================================================== commands
    def goto(self, target: GotoTarget) -> None:
        """Go to a row (centred), make its cell current and collapse the selection to it;
        ``target.column`` picks the column (an index, or a compound leaf's dotted name)."""
        if self._phase != "ready" or self._spec is None:
            return
        nrows = self.rows.count
        if nrows == 0:
            return
        row = min(max(operator.index(target.row), 0), nrows - 1)
        visual = self.selection.current[1]
        if target.column is not None:
            logical = self._column_for(target.column)
            if logical is not None:
                found = self.layout.visual(logical)
                if found is not None:
                    visual = found
        self.rows.scroll_to_item(row, "center")
        self.selection.click(row, visual)
        self._ensure_column_visible(self.selection.current[1])
        self._dirty_all()
        self.viewport_changed(jump=True)

    def show_value(self, row: int, logical: int, allow_temporary_budget: int = 0) -> None:
        """The popover of a loaded cell: its full value (read again, on the I/O thread up to
        64 KiB, else in the worker) when its text is cut, else its tooltip text with no I/O.
        ``valueReady`` (``CellValue``, released by the receiver) or ``valueFailed``."""
        if self._phase != "ready" or self._file_id is None or self._path is None:
            return
        cell = self._cell(row, logical)
        if cell is None or cell[0] is None:
            return
        tile, _, local, i = cell
        if tile is None:
            return
        spec = self._spec_of(logical)
        if spec.pending:
            return
        ch = self._chunk_rows(spec)
        _, styles = self._chunk(tile, local, i // ch, spec=spec, logical=logical, source=0)
        flags = styles[i % ch]
        title = self._value_title(row, logical)
        gen = self._gen if self._gen is not None else -1
        if not flags & cells.F_TRUNC:
            value, length, ref = self._value(tile, local, i)
            text = cells.tooltip(
                value, spec, self._fmt, where="", length=length, ref=ref, path=self._path_for(ref)
            )
            nbytes = attr_text_nbytes(text)
            try:
                lease = self._budget.reserve(DECODED_STRINGS, nbytes)
            except BudgetExceededError as exc:
                self.valueFailed.emit(error_info(exc))
                return
            self.valueReady.emit(
                CellValue(
                    self._view, gen, self._file_id, self._path, title, text, False, nbytes, lease
                )
            )
            return
        request = CellRequest(
            view=self._view,
            gen=gen,
            file_id=self._file_id,
            path=self._path,
            index=self._dataset_index(row, logical),
            member=spec.member,
            leaf=spec.member_path,
            title=title,
            stored_bytes=self._stored_bytes(tile, local, i, spec),
            allow_temporary_budget=max(0, operator.index(allow_temporary_budget)) or self._raise,
        )
        self._cell_request = request
        self._grid.read_cell(request)

    def copy(self, *, headers: bool) -> CopyDecision:
        """Copy the selection as TSV: the merged row spans × the merged column spans of its
        ranges (7 #4), built off the UI thread (``copyFinished`` when it is on the clipboard);
        a scalar's value synchronously; nothing above :data:`COPY_MAX_CELLS` copied cells."""
        nranges = len(self.selection.ranges)
        if self._phase != "ready" or self._geometry is None:
            return CopyDecision("nothing", 0, 0, 0, nranges)
        if self._geometry.kind == "scalar":
            text = self._scalar_copy_text()
            if text is None:
                return CopyDecision("nothing", 0, 0, 0, nranges)
            QGuiApplication.clipboard().setText(text)
            return CopyDecision("copied", max(1, self.layout.count), 0, 0, nranges)
        row_spans, col_spans = self.selection.spans()
        ncols = sum(e - s for s, e in col_spans)
        n = sum(e - s for s, e in row_spans) * ncols
        if n == 0:
            return CopyDecision("nothing", 0, 0, 0, nranges)
        if n > COPY_MAX_CELLS:
            if ncols <= COPY_MAX_CELLS:
                return CopyDecision("too_many", n, max(1, COPY_MAX_CELLS // ncols), 0, nranges)
            return CopyDecision("too_many", n, 0, COPY_MAX_CELLS, nranges)
        self._submit_copy(tuple(self.selection.ranges), headers=headers)
        return CopyDecision("started", n, 0, 0, nranges)

    def copy_first_rows(self, *, headers: bool) -> None:
        """Copy the first rows of the copied grid that fit in :data:`COPY_MAX_CELLS` cells, or
        the first :data:`COPY_MAX_CELLS` columns of its first row when one row is wider."""
        if self._phase != "ready" or self._geometry is None:
            return
        row_spans, col_spans = self.selection.spans()
        ncols = sum(e - s for s, e in col_spans)
        if not row_spans or ncols == 0:
            return
        ranges = self.selection.ranges
        if ncols <= COPY_MAX_CELLS:
            stop = _cut(row_spans, max(1, COPY_MAX_CELLS // ncols))
            clipped = [g.clip(0, stop, 0, self.selection.cols) for g in ranges]
        else:
            first = row_spans[0][0]
            stop = _cut(col_spans, COPY_MAX_CELLS)
            clipped = [g.clip(first, first + 1, 0, stop) for g in ranges]
        kept = tuple(g for g in clipped if g is not None)
        if kept:
            self._submit_copy(kept, headers=headers)

    def grid_selection(self) -> GridSelection | None:
        """What Copy as Code reads: the selection's bounding box (or the current cell) in the
        dataset's terms; None before the dataset opened, for a scalar or an empty dataset."""
        if self._spec is None or self._geometry is None or self._phase not in ("ready", "error"):
            return None
        if self._geometry.kind == "scalar" or self.rows.count == 0 or self.layout.count == 0:
            return None
        box = self.selection.bounding()
        if box is None:
            r, c = self.selection.current
            box = CellRange(r, r + 1, c, c + 1)
        return self._selection_of(box)

    def raise_budget(self, amount: int) -> None:
        """Read again with a temporary raise of ``amount`` bytes (approved by the user): every
        request of the view carries it until :meth:`stop_raise`, a slice or dimension change, a
        refresh or close. Bumps the view and re-issues the visible tiles."""
        amount = max(0, operator.index(amount))
        if self._file_id is None or self._info is None or amount == 0:
            return
        self._raise = amount
        self._new_generation()
        self._store.clear_failed()
        self._start_probe()
        self._set_phase(self._content_phase())
        self.raiseChanged.emit(amount)
        self._dirty_all()
        self.viewport_changed(jump=True)

    def stop_raise(self) -> None:
        """End the held raise (``GridPort.end_raise`` drops the raised chunk cache), bump the
        view and read what is missing without it."""
        if not self._raise:
            return
        self._drop_raise()
        self._new_generation()
        self._store.clear_failed()
        self._start_probe()
        self.raiseChanged.emit(0)
        self._dirty_all()
        self.viewport_changed(jump=True)

    def retry(self) -> None:
        """Read the failed tiles again (or open again when the open itself failed)."""
        if self._file_id is None or self._path is None:
            return
        if self._info is None:
            self.open(self._file_id, self._path, self._restore)
            return
        self._store.clear_failed()
        self._start_probe()
        self._set_phase(self._content_phase())
        self._dirty_all()
        self.viewport_changed(jump=True)

    def snapshot(self) -> GridViewState | None:
        """The view's state for ``GridState`` (None before the dataset opened)."""
        if self._spec is None or self._info is None:
            return None
        return GridViewState(
            spec=self._spec,
            row_offset=self.rows.offset,
            col_offset=self.cols.offset,
            current=self.selection.current,
            ranges=tuple(self.selection.ranges),
            layout=self.layout.snapshot(),
            times_as_numbers=frozenset(self._times),
        )

    def drop_tiles(self) -> None:
        """Forget every stored tile and formatted chunk (tests and ``measure_m3`` only: the
        next paint reads again)."""
        self._store.clear()
        self._text.clear()
        self._boxes.clear()

    # =============================================================================== slots
    @guarded
    def _on_opened(self, opened: GridOpened) -> None:
        if opened.view != self._view or opened.file_id != self._file_id:
            return
        if opened.path != self._path or self._phase != "opening":
            return
        if self._gen is None:
            self._gen = opened.gen
        elif opened.gen != self._gen:
            return
        started = time.perf_counter_ns()
        self._opened_payload = opened
        self._opened_lease = self._budget.reserve(
            DECODED_STRINGS, max(0, opened.nbytes), force=True
        )
        file_id = opened.file_id
        self._epoch = (file_id, self._file_gens.get(file_id, 0), opened.path)
        self._store.set_epoch(self._epoch)
        info = opened.info
        self._info = info
        self._attrs = {}
        for path, name, value in opened.attrs:
            self._attrs.setdefault(path, {})[name] = value
        self._root_attrs = dict(opened.root_attrs)
        self._pending = {path: frozenset(names) for path, names in opened.pending if names}
        self._conventions_wanted = bool(self._pending)
        self._plain_columns = opened.columns
        self._columns = opened.columns
        self._scales = {s.dim: s for s in opened.scales}
        self._scales_version += 1
        self._base_spec = opened.spec
        self._base_geometry = opened.geometry
        spec = opened.spec
        state, self._restore = self._restore, None
        if state is not None and self._restorable(state.spec, opened.spec):
            spec = state.spec
        self._spec = spec
        self._geometry = self._geometry_for(spec)
        if state is not None:
            self._times = {
                c
                for c in state.times_as_numbers
                if 0 <= c < self._geometry.ncols and self._base_spec_of(c).kind in TIME_KINDS
            }
            if self._times:
                self._rebuild_specs()
        self._building += 1
        try:
            self._build_view()
            if state is not None:
                self._apply_state(state)
        finally:
            self._building -= 1
        self._start_probe()
        self._slice_pending = True
        self._last_first_row = self.rows.first_item
        self._last_col_offset = self.cols.offset
        # The state is complete: a slot of the signals below may set the viewport at once.
        phase = self._content_phase()
        self._set_phase(phase)
        self._request_conventions()
        self.opened.emit(opened)
        self._on_selection_touched()
        self.headersDirty.emit()
        self._dirty_all()
        self.viewport_changed(jump=True)
        if phase != "ready":
            self._schedule_slice_shown()
        self._trace.record("open", started, (time.perf_counter_ns() - started) / 1e6)

    @guarded
    def _on_tiles(self, delivery: GridTiles) -> None:
        if delivery.view != self._view:
            return
        current = (
            delivery.gen == self._gen
            and delivery.file_id == self._file_id
            and delivery.path == self._path
            and self._geometry is not None
            and self._epoch is not None
        )
        if not current:
            delivery.release()
            return
        started = time.perf_counter_ns()
        geometry, _ = self._open_state()
        rects: list[tuple[int, int, int, int]] = []
        headers = False
        precision_changed = False
        warnings = list(self._warnings)
        addrs: set[int] = set()
        for tile in delivery.tiles:
            key = tile.key
            self._vis_inflight.discard(key)
            self._pre_inflight.discard(key)
            self._text.drop_tile(key)
            for evicted in self._store.put(tile, self._protected, epoch=self._epoch):
                self._text.drop_tile(evicted)
            if key.source == 0:
                self._remember_box(key)
                if self._probing:
                    self._probe_ok += 1
                rects.append(self._tile_rect(tile))
            elif key.source == _ROW_SCALE:
                rects.append((tile.rows[0], tile.rows[1], 0, self.layout.count))
            else:
                headers = True
            for text in tile.warnings:
                if text not in warnings:
                    warnings.append(text)
            for refs in tile.refs.values():
                addrs.update(r.addr for r in refs if r.kind in ("object", "region") and r.addr >= 0)
            if self._note_precision(tile):
                precision_changed = True
        for failure in delivery.failed:
            key = failure.key
            self._vis_inflight.discard(key)
            self._pre_inflight.discard(key)
            self._store.set_failed(key, failure.error)
            if self._probing and key.source == 0:
                self._probe_failures.append(failure.error)
            if key.source == 0 and key.dims == self._dims() and key.index == self._index():
                r0, r1, c0, c1 = geometry.tile_rect(key)
                rects.append((r0, r1, c0, c1))
            elif key.source == _ROW_SCALE:
                found = self._sources().get(_ROW_SCALE)
                if found is not None:
                    step = found[1].tile_rows
                    rects.append((key.tr * step, (key.tr + 1) * step, 0, self.layout.count))
            else:
                headers = True
        if addrs:
            self._locate(addrs)
        if tuple(warnings) != self._warnings:
            self._warnings = tuple(warnings)
            self.warningsChanged.emit(self._warnings)
        if precision_changed:
            self._text.clear()
            self._dirty_all()
        else:
            self._emit_rects(rects)
        if headers:
            self.headersDirty.emit()
        self._update_tile_errors()
        self._evaluate_probe()
        self._check_slice_shown()
        self._trace.record("tiles", started, (time.perf_counter_ns() - started) / 1e6)

    @guarded
    def _on_conventions(self, conventions: Conventions) -> None:
        if (
            conventions.view != self._view
            or conventions.gen != self._gen
            or conventions.file_id != self._file_id
            or self._info is None
        ):
            return
        self._apply_conventions(conventions.values)

    @guarded
    def _on_paths(self, located: LocatedAddrs) -> None:
        if located.file_id != self._file_id or self._geometry is None:
            return
        addrs = {a for a, _ in located.paths}
        addrs.update(located.missing)
        if not addrs:
            return
        rects: list[tuple[int, int, int, int]] = []
        headers = False
        for tile in self._store.tiles():
            if not tile.refs:
                continue
            if any(r.addr in addrs for refs in tile.refs.values() for r in refs):
                self._text.drop_tile(tile.key)
                if tile.key.source == 0:
                    rects.append(self._tile_rect(tile))
                elif tile.key.source == _ROW_SCALE:
                    rects.append((tile.rows[0], tile.rows[1], 0, self.layout.count))
                else:
                    headers = True
        self._emit_rects(rects)
        if headers:
            self.headersDirty.emit()

    @guarded
    def _on_cell(self, value: CellValue) -> None:
        if value.view != self._view:
            return
        request = self._cell_request
        if (
            request is None
            or value.gen != request.gen
            or value.file_id != request.file_id
            or value.path != request.path
        ):
            value.release()
            return
        self._cell_request = None
        self.valueReady.emit(value)

    @guarded
    def _on_copy_ready(self, copied: CopyText) -> None:
        if copied.view != self._view:
            return
        if not self._copy_active:
            copied.release()
            return
        self._copy_active = False
        try:
            QGuiApplication.clipboard().setText(copied.text)
            self.copyFinished.emit(copied)
        finally:
            copied.release()

    @guarded
    def _on_failed(self, failed: GridFailed) -> None:
        if failed.view != self._view:
            return
        op = failed.op
        if op == "cell":
            request = self._cell_request
            if request is not None and failed.gen == request.gen:
                self._cell_request = None
                self.valueFailed.emit(failed.error)
            return
        if op == "copy":
            if self._copy_active:
                self._copy_active = False
                self.copyFinished.emit(failed.error)
            return
        if op == "locate" or failed.file_id != self._file_id or failed.path != self._path:
            return
        if op == "open":
            if self._phase != "opening":
                return
            if self._gen is None:
                self._gen = failed.gen
            elif failed.gen != self._gen:
                return
            self._fatal(failed.error)
            return
        if failed.gen != self._gen:
            return
        if op == "conventions":
            values = tuple(
                (path, name, None, failed.error.kind)
                for path, names in self._pending.items()
                for name in names
            )
            self._apply_conventions(values)
            return
        # op == "tiles": the whole request failed.
        if failed.error.kind in _FILE_ERROR_KINDS:
            self._fatal(failed.error)
            return
        keys = self._vis_inflight | self._pre_inflight
        if failed.error.kind == _DISCARDED_KIND:
            self._new_generation()  # the service bumped the view: later requests need a new one
        self._vis_inflight.clear()
        self._pre_inflight.clear()
        for key in keys:
            self._store.set_failed(key, failed.error)
            if self._probing and key.source == 0:
                self._probe_failures.append(failed.error)
        self._dirty_all()
        self._update_tile_errors()
        self._evaluate_probe()
        self._check_slice_shown()

    @guarded
    def _on_quiet(self) -> None:
        if self._phase != "ready" or self._geometry is None:
            return
        self._request_visible(self._needed, from_timer=True)

    @guarded
    def _on_slice_shown_timer(self) -> None:
        self.sliceShown.emit()

    def _on_selection_touched(self) -> None:
        if self._building:
            return
        current = self.selection.current
        state = (current, tuple(self.selection.ranges))
        if state == self._last_selection:
            return
        self._last_selection = state
        if current != self._last_current:
            self._last_current = current
            self.currentChanged.emit(current)
        self.selectionChanged.emit(self.grid_selection())

    # =============================================================================== building
    def _content_phase(self) -> GridPhase:
        info = self._info
        if info is None:
            return "error"
        if info.is_empty or info.shape is None:
            return "empty"
        if info.shape != () and info.size == 0:
            return "empty"
        return "ready"

    def _open_state(self) -> tuple[TileGeometry, SliceSpec]:
        """The geometry and slice of the open dataset (internal callers run only then)."""
        geometry, spec = self._geometry, self._spec
        if geometry is None or spec is None:
            raise RuntimeError("the grid has no open dataset")
        return geometry, spec

    def _nrows(self) -> int:
        geometry, spec = self._geometry, self._spec
        if geometry is None or spec is None:
            return 0
        return 1 if geometry.kind == "scalar" else geometry.nrows

    def _dims(self) -> tuple[int, int | None]:
        spec = self._spec
        return (spec.row_dim, spec.col_dim) if spec is not None else (-1, None)

    def _index(self) -> tuple[int, ...]:
        return self._spec.index if self._spec is not None else ()

    def _restorable(self, saved: SliceSpec, base: SliceSpec) -> bool:
        """A saved spec fits the dataset as it is now (same shape, same kind of columns)."""
        return saved.shape == base.shape and (saved.col_dim is None) == (base.col_dim is None)

    def _geometry_for(self, spec: SliceSpec) -> TileGeometry:
        """The tile geometry of ``spec``: ``GridOpened``'s for its dimensions, else computed
        here with the same variable-length estimate and chunk-cache bypass (no HDF5 call)."""
        base_spec, base, info = self._base_spec, self._base_geometry, self._info
        if base_spec is None or base is None or info is None:
            raise RuntimeError("the grid has no open dataset")
        if (spec.row_dim, spec.col_dim) == (base_spec.row_dim, base_spec.col_dim):
            return base
        limit = self._budget.limit("block_cache")
        bare = TileGeometry.for_dataset(
            info, base_spec, block_cache_limit=limit, elem_bytes=0, cache_bypass=base.heavy
        )
        estimate = max(0, base.elem_bytes - bare.elem_bytes)
        return TileGeometry.for_dataset(
            info, spec, block_cache_limit=limit, elem_bytes=estimate, cache_bypass=base.heavy
        )

    def _build_view(self) -> None:
        """Layout, axes, index width and selection extent for the current spec (offsets 0,
        the current cell (0, 0) selected). Widths never change when values arrive [GR12]."""
        geometry, _ = self._open_state()
        groups = geometry.group_cols or ()
        self._group_starts = [g[0] for g in groups]
        nrows = self._nrows()
        default_px, widths = self._default_widths()
        self.layout = ColumnLayout(geometry.ncols, default_px, widths)
        self.rows.item_px = max(1, self._metrics.row_px)
        self.rows.resize(count=nrows)
        self.rows.set_offset(0)
        self.cols.resize(count=self.layout.total_px)
        self.cols.set_offset(0)
        self._index_width = self._metrics.width_for(len(f"{max(nrows - 1, 0):,}"))
        self.selection.set_extent(nrows, self.layout.visual_count)
        self.selection.click(0, 0)
        self._last_first_row = 0
        self._last_col_offset = 0

    def _apply_state(self, state: GridViewState) -> None:
        with contextlib.suppress(ValueError):
            self.layout.restore(state.layout)
            self.cols.resize(count=self.layout.total_px)
        self.selection.set_extent(self.rows.count, self.layout.visual_count)
        if isinstance(self.selection, _WatchedSelection):
            self.selection.restore(state.current, state.ranges)
        else:  # pragma: no cover - the controller always makes a _WatchedSelection
            self.selection.click(*state.current)
        self.rows.set_offset(state.row_offset)
        self.cols.set_offset(state.col_offset)

    def _default_widths(self) -> tuple[int, dict[int, int] | None]:
        """``(default px, per-column px)`` of the 5.2 widths in the current number format: a
        matrix has one default (the dtype, the column scale and the largest column index);
        other datasets one width per column (dtype and header)."""
        geometry, _ = self._open_state()
        metrics, fmt = self._metrics, self._fmt
        if geometry.kind == "matrix":
            spec = self._columns[0]
            chars = max(
                cells.width_chars(spec, fmt),
                len(f"{max(geometry.ncols - 1, 0):,}"),
                cells.char_cells(spec.type_text),
            )
            source = self._sources().get(_COL_SCALE)
            if source is not None and source[0].column is not None:
                chars = max(chars, cells.width_chars(source[0].column, fmt))
            return min(metrics.width_for(chars), AUTO_COLUMN_MAX_PX), None
        widths: list[int] = []
        for logical in range(geometry.ncols):
            spec = self._spec_of(logical)
            line1, line2 = self.header(logical)
            header_chars = max(cells.char_cells(line1 or ""), cells.char_cells(line2))
            px = max(
                metrics.width_for(cells.width_chars(spec, fmt)), metrics.width_for(header_chars)
            )
            widths.append(min(px, AUTO_COLUMN_MAX_PX))
        if not widths:
            return metrics.width_for(DEFAULT_WIDTH_CHARS), None
        default = collections.Counter(widths).most_common(1)[0][0]
        return default, {i: w for i, w in enumerate(widths) if w != default}

    def _place_current(self, row: int, logical: int) -> None:
        """Make ``(row, logical column)`` current, selected and visible (a dimension swap)."""
        visual = self.layout.visual(min(max(logical, 0), max(0, self.layout.count - 1)))
        self.selection.click(row, 0 if visual is None else visual)
        r, v = self.selection.current
        self.rows.ensure_visible(r)
        self._ensure_column_visible(v)

    def _after_layout_change(self) -> None:
        self.cols.resize(count=self.layout.total_px)
        self.headersDirty.emit()
        self._dirty_all()
        self.viewport_changed(jump=True)

    def _ensure_column_visible(self, visual: int) -> None:
        if not 0 <= visual < self.layout.visual_count:
            return
        x = self.layout.x(visual)
        w = self.layout.width(self.layout.logical(visual))
        off, view = self.cols.offset, self.cols.view_px
        if x < off:
            self.cols.set_offset(x)
        elif x + w > off + view:
            self.cols.set_offset(min(x, x + w - view))

    # =============================================================================== specs
    def _multi(self) -> bool:
        """The dataset has one spec per grid column (a compound's leaves)."""
        return len(self._plain_columns) > 1

    def _dataset_attrs(self) -> dict[str, object]:
        info = self._info
        if info is None:
            return {}
        attrs = self._attrs.get(info.path)
        if attrs is None and self._path is not None:
            attrs = self._attrs.get(self._path)
        return dict(attrs or {})

    def _dataset_pending(self) -> frozenset[str]:
        info = self._info
        if info is None:
            return frozenset()
        pending = self._pending.get(info.path, frozenset())
        if self._path is not None and self._path != info.path:
            pending |= self._pending.get(self._path, frozenset())
        return pending

    def _rebuild_specs(self) -> None:
        """Column specs again from the attributes known now (UI thread, ≤ about 7 ms for the
        2,340-field compound [RN11]); a table target's from its plan (5b)."""
        info = self._info
        if info is None:
            return
        plain = self._specs_now(frozenset())
        self._plain_columns = plain
        self._columns = plain
        if self._multi() and self._times:
            self._columns = self._specs_now(frozenset(self._times))
        self._numbers_spec = None

    def _table_part(self) -> str | None:
        """``"table"`` or ``"index"`` while a table target with its plan is open, else None."""
        opened, path = self._opened_payload, self._path
        if opened is None or opened.table is None or path is None:
            return None
        target = split_target(path)
        return None if target is None else target[1]

    @staticmethod
    def _table_specs(
        opened: GridOpened, info: NodeInfo, numbers_for: frozenset[int]
    ) -> tuple[ColumnSpec, ...]:
        """A table's column specs with ``numbers_for`` shown as numbers: the open's own specs
        (the plan has no convention to read later), and each switched column described again
        from the plan. A table of at most :data:`_TABLE_REBUILD_ALL` columns is described
        whole (``colspec.table_column_specs``, exactly as the open); a wider one only in its
        switched columns (a one-column plan each: about 10 µs a column on this thread, so a
        100,000-column frame is never described whole here)."""
        plan = opened.table
        base = opened.columns
        if plan is None or not numbers_for:
            return base
        if len(plan.columns) <= _TABLE_REBUILD_ALL or len(base) != len(plan.columns):
            return table_column_specs(plan, info, opened.table_labels, numbers_for=numbers_for)
        out = list(base)
        for i in sorted(numbers_for):
            if not 0 <= i < len(plan.columns):
                continue
            one = replace(plan, columns=(plan.columns[i],))
            (spec,) = table_column_specs(one, info, opened.table_labels, numbers_for=frozenset({0}))
            out[i] = replace(spec, index=base[i].index, source=base[i].source)
        return tuple(out)

    def _column_notes(self) -> dict[str, str]:
        """The PyTables header lines of the open dataset's columns (``AdapterFacts``)."""
        opened = self._opened_payload
        adapter = opened.adapter if opened is not None else None
        return dict(adapter.column_notes) if adapter is not None else {}

    def _specs_now(self, numbers_for: frozenset[int]) -> tuple[ColumnSpec, ...]:
        """The open dataset's column specs as the attributes known now give them, with
        ``numbers_for`` shown as numbers: a table target's from its plan (sources, kind hints,
        names and categorical labels kept, 5b 3.6.4), a dataset's from ``colspec.column_specs``
        with its PyTables notes (3.6.5). The specs shown stay when a plan cannot describe the
        synthetic NodeInfo (logged)."""
        info, opened = self._info, self._opened_payload
        if info is None:
            return self._plain_columns
        part = self._table_part()
        if part is not None and opened is not None and opened.table is not None:
            try:
                if part == "index":
                    spec = table_index_spec(opened.table, info, numbers=0 in numbers_for)
                    return (spec,) if spec is not None else self._plain_columns
                return self._table_specs(opened, info, numbers_for)
            except ValueError:
                log.warning("the table specs of %r cannot be rebuilt", self._path, exc_info=True)
                return self._plain_columns
        specs = column_specs(
            info,
            self._dataset_attrs(),
            self._root_attrs,
            pending=self._dataset_pending(),
            numbers_for=numbers_for,
        )
        notes = self._column_notes()
        return with_notes(specs, notes) if notes else specs

    def _base_spec_of(self, logical: int) -> ColumnSpec:
        """The spec of a column without "Show Times as Numbers"."""
        plain = self._plain_columns
        if self._multi():
            return plain[min(max(logical, 0), len(plain) - 1)]
        return plain[0]

    def _spec_of(self, logical: int) -> ColumnSpec:
        """The spec that renders a logical column."""
        if self._multi():
            columns = self._columns
            return columns[min(max(logical, 0), len(columns) - 1)]
        if logical in self._times:
            if self._numbers_spec is None:
                if self._info is None:
                    return self._plain_columns[0]
                self._numbers_spec = self._specs_now(frozenset({0}))[0]
            return self._numbers_spec
        return self._plain_columns[0]

    def _apply_conventions(self, values: Sequence[tuple[str, str, str | None, str | None]]) -> None:
        """The worker read the variable-length conventions (or failed: every value None with
        the error): rebuild the specs; widths stay (they were reserved, 5.2)."""
        self._conventions_wanted = False
        for path, name, text, error in values:
            attrs = self._attrs.setdefault(path, {})
            if error is not None:
                attrs[name] = None
            elif text is not None:
                attrs[name] = text
                if name == "coordinates" and text and path == self._path:
                    self._labels_wanted = (path, text)  # GridService asks for the row labels
        self._pending = {}
        self._rebuild_specs()
        for dim, scale in list(self._scales.items()):
            if scale.column is None or scale.source is not None:
                continue  # a table's index keeps its plan's spec (no convention of its own)
            scale_info = NodeInfo(
                scale.path,
                posixpath.basename(scale.path) or "/",
                NodeKind.DATASET,
                shape=(scale.length,),
                maxshape=(scale.length,),
                dtype_info=scale.column.dtype,
            )
            column = column_specs(scale_info, dict(self._attrs.get(scale.path, {})), {})[0]
            if scale.auxiliary:  # keep "Row labels from the auxiliary coordinate …" (5.4)
                line = scale.column.tooltip.split("\n", 1)[0]
                column = replace(column, tooltip=f"{line}\n{column.tooltip}")
            self._scales[dim] = replace(scale, column=column)
        self._scales_version += 1
        self._text.clear()
        self._precision.clear()
        for tile in self._store.tiles():
            self._note_precision(tile)
        self.headersDirty.emit()
        self._dirty_all()

    def _request_conventions(self) -> None:
        """Ask for the variable-length conventions (again after a bump: a reply for an older
        generation is dropped by the service)."""
        if not self._conventions_wanted or self._file_id is None or self._gen is None:
            return
        pending = tuple((path, tuple(sorted(names))) for path, names in self._pending.items())
        if pending:
            self._grid.request_conventions(self._view, self._gen, self._file_id, pending)

    # =============================================================================== scales
    def _sources(self) -> dict[int, tuple[ScaleSpec, TileGeometry]]:
        """Scale sources of the current spec: 1 the row scale, 2 the column scale (matrix), 3 +
        d the slider scale of dimension d; only scales with values (not phantom). Memoized per
        spec and scale set (headers ask for it on every paint)."""
        spec, geometry = self._spec, self._geometry
        if spec is None or geometry is None or geometry.kind == "scalar":
            return {}
        memo = self._sources_memo
        if (
            memo is not None
            and memo[0] is spec
            and memo[1] is geometry
            and memo[2] == self._scales_version
        ):
            return memo[3]
        out: dict[int, tuple[ScaleSpec, TileGeometry]] = {}
        for dim, scale in self._scales.items():
            if scale.phantom or scale.column is None:
                continue
            if scale.auxiliary and dim != spec.row_dim:
                continue  # a CF auxiliary coordinate labels rows only (5b cut 1.3 #12)
            if dim == spec.row_dim:
                source = _ROW_SCALE
            elif dim == spec.col_dim and geometry.kind == "matrix":
                source = _COL_SCALE
            elif dim in spec.sliders:
                source = _SLIDER_SCALE + dim
            else:
                continue
            out[source] = (scale, TileGeometry.for_scale(scale.length))
        self._sources_memo = (spec, geometry, self._scales_version, out)
        return out

    def _scale_text(self, source: int, item: int) -> str | None:
        """The display text of a scale's value ``item``: None while its tile loads."""
        found = self._sources().get(source)
        spec = self._spec
        if found is None or spec is None or found[0].column is None:
            return None
        scale, geometry = found
        column = scale.column
        if column is None:
            return None
        if column.pending or not 0 <= item < geometry.nrows:
            return None
        key = TileKey(source, (spec.row_dim, spec.col_dim), (), item // geometry.tile_rows, 0)
        tile = self._store.get(key)
        if tile is None:
            return _ERROR_TEXT if self._store.failed(key) is not None else None
        i = item - tile.rows[0]
        ch = self._chunk_rows(column)
        texts, _ = self._chunk(tile, 0, i // ch, spec=column, logical=0, source=source)
        return texts[i % ch]

    # =============================================================================== cells
    def _chunk_rows(self, spec: ColumnSpec) -> int:
        return TEXT_CHUNK_ROWS_SEQ if spec.kind in _SEQ_KINDS else TEXT_CHUNK_ROWS

    def _tile_col(self, logical: int) -> int:
        geometry = self._geometry
        if geometry is None:
            return 0
        if geometry.kind == "matrix":
            return logical // max(1, geometry.tile_cols)
        if geometry.kind == "record" and len(self._group_starts) > 1:
            return max(0, bisect.bisect_right(self._group_starts, logical) - 1)
        return 0

    def _fill(
        self,
        texts: list[str | None],
        styles: bytearray,
        rows: tuple[int, int],
        *,
        logical: int,
        spec: ColumnSpec,
        geometry: TileGeometry,
        source: int,
        dims: tuple[int, int | None],
        index: tuple[int, ...],
        tc: int,
    ) -> None:
        """Copy the texts of rows ``[r0, r1)`` of one column into ``texts``/``styles`` from the
        stored tiles (``"⚠"`` for failed tiles, None where nothing is loaded)."""
        r0, r1 = rows
        tile_rows = max(1, geometry.tile_rows)
        ch = self._chunk_rows(spec)
        store = self._store
        last = geometry.nrows if geometry.kind != "scalar" else 1
        r1 = min(r1, last)
        r = max(0, r0)
        while r < r1:
            tr = 0 if geometry.kind == "scalar" else r // tile_rows
            seg_end = r1 if geometry.kind == "scalar" else min(r1, (tr + 1) * tile_rows)
            key = TileKey(source, dims, index, tr, tc)
            tile = store.get(key)
            if tile is None:
                if store.failed(key) is not None:
                    for k in range(r - r0, seg_end - r0):
                        texts[k] = _ERROR_TEXT
                        styles[k] = cells.ERROR
                r = seg_end
                continue
            local = logical - tile.cols[0] if source == 0 else 0
            if not 0 <= local < max(1, tile.cols[1] - tile.cols[0]):
                r = seg_end
                continue
            t0 = tile.rows[0]
            seg_end = min(seg_end, tile.rows[1])
            if seg_end <= r:
                break
            while r < seg_end:
                i = r - t0
                ci = i // ch
                chunk_texts, chunk_styles = self._chunk(
                    tile, local, ci, spec=spec, logical=logical, source=source
                )
                a = i - ci * ch
                b = min(len(chunk_texts), seg_end - t0 - ci * ch)
                if b <= a:
                    break
                o = r - r0
                texts[o : o + b - a] = chunk_texts[a:b]
                styles[o : o + b - a] = chunk_styles[a:b]
                r += b - a
            r = max(r, seg_end)

    def _chunk(
        self, tile: GridTile, local: int, ci: int, *, spec: ColumnSpec, logical: int, source: int
    ) -> tuple[list[str], bytearray]:
        """Texts and styles of chunk ``ci`` of one tile column: cached, or formatted now."""
        key: TextKey = (tile.key, local, ci)
        hit = self._text.get(key)
        if hit is not None:
            return hit
        ch = self._chunk_rows(spec)
        a = ci * ch
        b = min(a + ch, tile.rows[1] - tile.rows[0])
        values = tile.column(local)[a:b]
        lengths = tile.lengths.get(local)
        refs = tile.refs.get(local)
        part_refs = refs[a:b] if refs is not None else None
        texts, styles = cells.format_column(
            values,
            spec,
            self._fmt,
            lengths=lengths[a:b] if lengths is not None else None,
            refs=part_refs,
            paths=self._paths_for(part_refs) if part_refs is not None else None,
            precision=self._precision.get((source, logical)),
        )
        self._text.put(key, texts, styles, self._text_protected)
        return texts, styles

    def _text_protected(self, key: TextKey) -> bool:
        """A formatted chunk under the viewport (kept when the budget is tight)."""
        tile_key, local, ci = key
        if tile_key not in self._needed_set:
            return False
        tile = self._store.peek(tile_key)
        if tile is None:
            return False
        if tile_key.source == 0:
            logical = tile.cols[0] + local
            if logical not in self._visible.logical:
                return False
            ch = self._chunk_rows(self._spec_of(logical))
        else:
            ch = TEXT_CHUNK_ROWS
        r0 = tile.rows[0] + ci * ch
        v0, v1 = self._visible.rows
        if tile.kind == "scalar":
            return True
        return r0 < v1 and r0 + ch > v0

    def _paths_for(self, refs: Sequence[RefCell]) -> dict[int, str]:
        """``address -> path`` of the references' targets for the renderers: a found path,
        ``NO_PATH`` (no link leads there), ``UNLOCATABLE`` (worker unavailable); addresses
        still being located are left out."""
        out: dict[int, str] = {}
        for ref in refs:
            if ref.addr in out:
                continue
            path = self._path_for(ref)
            if path is not None:
                out[ref.addr] = path
        return out

    def _path_for(self, ref: RefCell | None) -> str | None:
        if ref is None or ref.kind not in ("object", "region") or self._file_id is None:
            return None
        path = self._grid.path_of(self._file_id, ref.addr)
        if path is not None:
            return path
        if self._grid.is_missing(self._file_id, ref.addr):
            return cells.NO_PATH
        if not self._grid.worker_available():
            return cells.UNLOCATABLE
        return None

    def _cell(self, row: int, logical: int) -> tuple[GridTile | None, TileKey, int, int] | None:
        """``(tile or None, key, local column, local row)`` of a cell inside the grid."""
        geometry, spec = self._geometry, self._spec
        if geometry is None or spec is None:
            return None
        row, logical = operator.index(row), operator.index(logical)
        if not 0 <= logical < self.layout.count or not 0 <= row < self._nrows():
            return None
        dims = (spec.row_dim, spec.col_dim)
        if geometry.kind == "scalar":
            key = TileKey(0, dims, spec.index, 0, 0)
        else:
            key = TileKey(
                0, dims, spec.index, row // max(1, geometry.tile_rows), self._tile_col(logical)
            )
        tile = self._store.get(key)
        if tile is None:
            return None, key, 0, 0
        local = logical - tile.cols[0]
        i = row - tile.rows[0]
        if not 0 <= local < max(1, tile.cols[1] - tile.cols[0]) or not 0 <= i < max(
            1, tile.rows[1] - tile.rows[0]
        ):
            return None, key, 0, 0
        return tile, key, local, i

    @staticmethod
    def _value(tile: GridTile, local: int, i: int) -> tuple[object, int | None, RefCell | None]:
        """The raw value of a tile cell, its full length when it was clipped, its RefCell."""
        value = tile.column(local)[i]
        lengths = tile.lengths.get(local)
        length = None
        if lengths is not None and i < len(lengths) and int(lengths[i]) >= 0:
            length = int(lengths[i])
        refs = tile.refs.get(local)
        ref = refs[i] if refs is not None and i < len(refs) else None
        return value, length, ref

    def _where(self, row: int, logical: int) -> str:
        geometry = self._geometry
        if geometry is None or geometry.kind == "scalar":
            return ""
        if geometry.kind == "matrix":
            return f"row {row:,} · c{logical:,}"
        if geometry.kind == "record":
            return f"row {row:,} · {display_text(self._spec_of(logical).name)}"
        return f"row {row:,}"

    def _dataset_index(self, row: int, logical: int) -> tuple[int, ...]:
        spec, geometry = self._spec, self._geometry
        if spec is None or geometry is None or spec.row_dim < 0:
            return ()
        index = list(spec.index)
        index[spec.row_dim] = row
        if geometry.kind == "matrix" and spec.col_dim is not None:
            index[spec.col_dim] = logical
        return tuple(index)

    def _value_title(self, row: int, logical: int) -> str:
        info = self._info
        name = display_text(info.name) if info is not None else ""
        index = self._dataset_index(row, logical)
        title = f"{name}[{', '.join(f'{i:,}' for i in index)}]" if index else name
        spec = self._spec_of(logical)
        if spec.name:
            title += f" · {display_text(spec.name)}"
        return title

    @staticmethod
    def _stored_bytes(tile: GridTile, local: int, i: int, spec: ColumnSpec) -> int:
        """Full stored bytes of a cell's value when they are known (-1 otherwise): routes its
        popover read to the I/O thread (≤ 64 KiB) or the worker."""
        lengths = tile.lengths.get(local)
        if lengths is not None and i < len(lengths) and int(lengths[i]) >= 0:
            full = int(lengths[i])
            if spec.kind in ("vlen", "vlunicode", "pickled"):
                rd = spec.dtype.read_dtype
                base = rd.metadata.get("vlen") if rd is not None and rd.metadata else None
                if isinstance(base, np.dtype) and base.kind != "O":
                    return full * base.itemsize
                return -1
            return full
        value = tile.column(local)[i]
        if isinstance(value, (bytes, np.bytes_)):
            return len(value)
        if isinstance(value, str):
            return len(value.encode("utf-8", "surrogatepass"))
        if isinstance(value, np.ndarray):
            return int(value.nbytes)
        if isinstance(value, np.generic):
            return int(value.itemsize)
        return -1

    def _scalar_copy_text(self) -> str | None:
        """The canonical text of a scalar's value (compound: one ``name<TAB>value`` line per
        field), as the value card copies it."""
        tile = self.scalar_tile()
        if tile is None or self._file_id is None:
            return None
        paths = dict(self._grid.paths_snapshot(self._file_id))
        lines: list[str] = []
        record = len(self._columns) > 1 or bool(self._columns and self._columns[0].name)
        for local, spec in enumerate(self._columns):
            values = tile.column(local)
            refs = tile.refs.get(local)
            text = cells.copy_texts(
                values, spec, refs=refs, paths=paths, precision=self._precision.get((0, local))
            )
            value = text[0] if text else ""
            lines.append(f"{display_text(spec.name)}\t{value}" if record else value)
        return "\n".join(lines)

    # =============================================================================== requests
    def _compute_visible(self) -> _Visible:
        rows = self.rows.visible_range()
        columns = tuple(self.layout.visible(self.cols.offset, self.cols.view_px))
        logicals = [c[1] for c in columns]
        return _Visible(rows, columns, frozenset(logicals), _runs(logicals))

    def _needed_keys(self, vis: _Visible) -> tuple[list[TileKey], list[TileKey]]:
        """``(data keys, scale keys)`` the viewport needs, in a stable order."""
        geometry, spec = self._open_state()
        r0, r1 = vis.rows
        data: list[TileKey] = []
        if geometry.kind == "scalar":
            return geometry.tiles((0, 1), (0, max(1, geometry.ncols)), spec), []
        if r1 <= r0 or not vis.runs:
            return [], []
        for run in vis.runs:
            data.extend(geometry.tiles((r0, r1), run, spec))
        data = list(dict.fromkeys(data))
        scales: list[TileKey] = []
        for source, (_, scale_geometry) in sorted(self._sources().items()):
            if source == _COL_SCALE:
                for run in vis.runs:
                    scales.extend(scale_geometry.tiles((r0, r1), run, spec, source))
            else:
                scales.extend(scale_geometry.tiles((r0, r1), (0, 1), spec, source))
        return data, list(dict.fromkeys(scales))

    def _prefetch_keys(
        self, vis: _Visible, direction: Literal["down", "up", "right", "left"]
    ) -> list[TileKey]:
        """The next tile row (or column) in the scroll direction, with the row-scale tiles of
        the prefetched rows (3.3 #4), once the viewport is within the margin of its tile's edge:
        ``max(PREFETCH_MIN_ROWS, n × visible rows)`` for ``n`` prefetch screens (5b 3.5.4);
        nothing with prefetch off."""
        geometry, spec = self._open_state()
        r0, r1 = vis.rows
        if r1 <= r0 or not vis.runs or geometry.kind == "scalar":
            return []
        screens = self._prefetch_screens
        if screens <= 0:
            return []  # Settings > Data > Prefetch: Off (5b 3.5.4)
        margin_rows = max(PREFETCH_MIN_ROWS, screens * (r1 - r0))
        margin_cols = len(vis.columns)
        keys: list[TileKey] = []
        if direction in ("down", "up"):
            for run in vis.runs:
                keys.extend(
                    geometry.prefetch((r0, r1), run, spec, direction, margin_rows, margin_cols)
                )
        elif len(vis.runs) == 1 and not self.layout.reordered():
            keys.extend(
                geometry.prefetch((r0, r1), vis.runs[0], spec, direction, margin_rows, margin_cols)
            )
        keys = list(dict.fromkeys(keys))
        if keys and direction in ("down", "up"):
            row_source = self._sources().get(_ROW_SCALE)
            if row_source is not None:
                rects = [geometry.tile_rect(k) for k in keys]
                lo, hi = min(r[0] for r in rects), max(r[1] for r in rects)
                keys.extend(
                    k
                    for k in row_source[1].tiles((lo, hi), (0, 1), spec, _ROW_SCALE)
                    if k not in keys
                )
        return keys

    def _request_visible(self, needed: Sequence[TileKey], *, from_timer: bool) -> None:
        """One visible request when something the viewport needs is missing (3.3 #2-#3)."""
        geometry, _ = self._open_state()
        store = self._store
        failed = store.failed_keys()
        busy = self._vis_inflight | self._pre_inflight
        missing = [k for k in needed if k not in store and k not in busy and k not in failed]
        if not missing:
            self._quiet.stop()
            if self._probing and not self._vis_inflight and not self._probe_sent:
                self._probing = False  # everything was stored: nothing to judge
            return
        if geometry.heavy and not from_timer:
            data_missing = [k for k in missing if k.source == 0]
            if data_missing and not all(geometry.box_key(k) in self._boxes for k in data_missing):
                self._quiet.start()  # wait until the viewport has been still for QUIET_MS
                return
        self._quiet.stop()
        keys = [
            k for k in needed if k not in store and k not in failed and k not in self._pre_inflight
        ]
        self._vis_inflight = set(keys)
        if self._probing:
            self._probe_sent = True
        label = None
        if geometry.heavy or self._raise:
            label = self._task_label()
        self._submit(self._ordered(keys), Priority.VISIBLE, self._vis_key, label)

    def _request_prefetch(self, keys: Sequence[TileKey]) -> None:
        store = self._store
        failed = store.failed_keys()
        wanted = [
            k
            for k in keys
            if k not in store
            and k not in failed
            and k not in self._vis_inflight
            and k not in self._pre_inflight
        ]
        if not wanted:
            return
        self._pre_inflight = set(wanted)
        self._submit(wanted, Priority.PREFETCH, self._pre_key, None)

    def _submit(
        self, keys: Sequence[TileKey], priority: Priority, key: Hashable, label: str | None
    ) -> None:
        geometry, spec = self._open_state()
        if self._file_id is None or self._path is None or self._gen is None:
            return
        used = {k.source for k in keys if k.source}
        sources = tuple(
            (source, scale.path, scale_geometry)
            for source, (scale, scale_geometry) in sorted(self._sources().items())
            if source in used
        )
        request = TileRequest(
            view=self._view,
            gen=self._gen,
            file_id=self._file_id,
            path=self._path,
            spec=spec,
            geometry=geometry,
            keys=tuple(keys),
            sources=sources,
            allow_temporary_budget=self._raise,
        )
        self._grid.request_tiles(request, priority=priority, key=key, task_label=label)

    def _ordered(self, keys: Sequence[TileKey]) -> list[TileKey]:
        """Scale tiles first, then data tiles by distance from the viewport centre."""
        geometry, _ = self._open_state()
        r0, r1 = self._visible.rows
        centre_row = (r0 + r1) // 2
        logicals = sorted(self._visible.logical)
        centre_col = logicals[len(logicals) // 2] if logicals else 0
        tile_rows = max(1, geometry.tile_rows)
        tile_cols = max(1, geometry.tile_cols)

        def distance(k: TileKey) -> tuple[int, int]:
            if k.source:
                return (0, k.tr)
            a, b, c, d = geometry.tile_rect(k)
            dr = 0 if a <= centre_row < b else min(abs(a - centre_row), abs(b - 1 - centre_row))
            dc = 0 if c <= centre_col < d else min(abs(c - centre_col), abs(d - 1 - centre_col))
            return (1, dr // tile_rows + dc // tile_cols)

        return sorted(keys, key=distance)

    def _task_label(self) -> str:
        info = self._info
        name = display_text(info.name) if info is not None else ""
        chunk = info.chunk_bytes if info is not None else None
        if chunk:
            return (
                f"Reading {name}: decoding one {fmt_bytes(chunk)} chunk; other panels wait until "
                "it finishes"
            )
        return f"Reading {name}; other panels wait until it finishes"

    def _remember_box(self, key: TileKey) -> None:
        geometry = self._geometry
        if geometry is None or key.dims != self._dims():
            return
        box = geometry.box_key(key)
        self._boxes[box] = None
        self._boxes.move_to_end(box)
        while len(self._boxes) > DELIVERED_BOXES:
            self._boxes.popitem(last=False)

    def _locate(self, addrs: Iterable[int]) -> None:
        file_id = self._file_id
        if file_id is None or not self._grid.worker_available():
            return
        wanted = sorted(
            a
            for a in addrs
            if self._grid.path_of(file_id, a) is None and not self._grid.is_missing(file_id, a)
        )
        if wanted:
            self._grid.locate(file_id, wanted)

    def _note_precision(self, tile: GridTile) -> bool:
        """Keep the finer datetime precision of each time column of a delivered tile; True when
        a column's precision got finer (its texts change)."""
        source = tile.key.source
        if source == 0:
            if self._geometry is None or tile.key.dims != self._dims():
                return False
            ncols = tile.cols[1] - tile.cols[0]
            columns = [(local, tile.cols[0] + local) for local in range(ncols)]
            if (
                self._geometry.kind == "matrix"
                and len(self._columns) == 1
                and self._columns[0].kind not in _TIME_TEXT_KINDS
            ):
                return False
        else:
            columns = [(0, 0)]
        changed = False
        for local, logical in columns:
            if source == 0:
                spec = self._spec_of(logical)
            else:
                found = self._sources().get(source)
                if found is None or found[0].column is None:
                    return False
                spec = found[0].column
            if spec.kind not in _TIME_TEXT_KINDS or spec.pending:
                continue
            precision = cells.time_precision(tile.column(local), spec)
            if precision is None:
                continue
            old = self._precision.get((source, logical))
            new = timefmt.finer(old, precision)
            if new != old:
                self._precision[(source, logical)] = new
                changed = True
        return changed

    # =============================================================================== copy
    def _copy_columns(
        self, col_spans: Sequence[tuple[int, int]]
    ) -> tuple[list[int], list[ColumnSpec]]:
        logicals: list[int] = []
        for c0, c1 in col_spans:
            logicals.extend(self.layout.logical(v) for v in range(c0, c1))
        return logicals, [self._spec_of(c) for c in logicals]

    def _submit_copy(self, ranges: tuple[CellRange, ...], *, headers: bool) -> None:
        geometry, info = self._geometry, self._info
        if geometry is None or info is None or self._file_id is None or self._path is None:
            return
        row_spans = _merge([(g.r0, g.r1) for g in ranges])
        col_spans = _merge([(g.c0, g.c1) for g in ranges])
        logicals, specs = self._copy_columns(col_spans)
        bound = CellRange(
            min(g.r0 for g in ranges),
            max(g.r1 for g in ranges),
            min(g.c0 for g in ranges),
            max(g.c1 for g in ranges),
        )
        header_texts: tuple[str, ...] = ()
        row_label: str | None = None
        if headers:
            header_texts = tuple(self._copy_header(c) for c in logicals)
            row_label = "row"
            source = self._sources().get(_ROW_SCALE)
            if source is not None:
                row_label = display_text(source[0].name)
        request = CopyRequest(
            view=self._view,
            gen=self._gen if self._gen is not None else -1,
            file_id=self._file_id,
            path=self._path,
            selection=self._selection_of(bound),
            columns=tuple(specs),
            column_index=tuple(logicals),
            ranges=ranges,
            headers=headers,
            header_texts=header_texts,
            row_label=row_label,
            precisions=tuple(self._precision.get((0, c)) for c in logicals),
            paths=self._grid.paths_snapshot(self._file_id),
            allowance=self._raise,  # a held raise covers the copy's reads as well (4.6)
        )
        cells_n = sum(b - a for a, b in row_spans) * len(logicals)
        self._copy_active = True
        self._grid.copy(request, label=f"Copying {cells_n:,} cells")

    def _copy_header(self, logical: int) -> str:
        """The first line of Copy with Headers for one column (the canonical scale value of a
        matrix column with a loaded column scale, else its name or index)."""
        geometry = self._geometry
        if geometry is not None and geometry.kind == "matrix":
            found = self._sources().get(_COL_SCALE)
            if found is not None and found[0].column is not None and self._spec is not None:
                scale_geometry = found[1]
                key = TileKey(_COL_SCALE, self._dims(), (), logical // scale_geometry.tile_rows, 0)
                tile = self._store.peek(key)
                if tile is not None:
                    i = logical - tile.rows[0]
                    texts = cells.copy_texts(tile.column(0)[i : i + 1], found[0].column)
                    if texts:
                        return texts[0]
            return str(logical)
        line1, _ = self.header(logical)
        return line1 or ""

    def _logical_of(self, visual: int) -> int | None:
        if not 0 <= visual < self.layout.visual_count:
            return None
        return self.layout.logical(visual)

    def _column_for(self, column: int | str) -> int | None:
        """The logical column a go-to target names (an index, or a leaf's dotted name)."""
        if isinstance(column, str):
            wanted = column.casefold()
            for spec in self._columns:
                if spec.name.casefold() == wanted or display_text(spec.name).casefold() == wanted:
                    return spec.index
            return None
        count = self.layout.count
        if count == 0:
            return None
        return min(max(operator.index(column), 0), count - 1)

    def _selection_of(self, box: CellRange) -> GridSelection:
        """A box of rows × visual columns as a :class:`GridSelection` of the dataset."""
        geometry, spec = self._open_state()
        rows = (box.r0, box.r1)
        reordered = self.layout.reordered()
        if geometry.kind == "matrix":
            lo, hi = self._logical_extent(box.c0, box.c1)
            return GridSelection(spec, rows, (lo, hi), None, (), reordered)
        if geometry.kind != "record":
            return GridSelection(spec, rows, None, None, (), reordered)
        logicals = sorted(
            {self.layout.logical(v) for v in range(box.c0, min(box.c1, self.layout.visual_count))}
        )
        if len(logicals) == len(self._columns):
            return GridSelection(spec, rows, None, None, (), reordered)
        chosen = [self._columns[c] for c in logicals]
        fields = tuple(dict.fromkeys(s.member or s.name for s in chosen))
        members = set(fields)
        all_of_fields = [s for s in self._columns if (s.member or s.name) in members]
        leaves: tuple[str, ...] = ()
        if len(all_of_fields) != len(chosen):
            leaves = tuple(s.name for s in chosen)
        return GridSelection(spec, rows, None, fields, leaves, reordered)

    def _logical_spans(self, col_spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        """Merged, sorted logical ``[a, b)`` spans of visual column spans: one pass over the
        layout's runs (O(runs × spans), never per column)."""
        visual_count = self.layout.visual_count
        clipped = [(max(a, 0), min(b, visual_count)) for a, b in col_spans]
        clipped = [(a, b) for a, b in clipped if a < b]
        if not clipped:
            return []
        if not self.layout.reordered():
            return _merge(clipped)
        out: list[tuple[int, int]] = []
        v = 0
        for start, length in self.layout.snapshot().runs:
            for a, b in clipped:
                span = _clip_span(v, v + length, a, b)
                if span is not None:
                    out.append((start + span[0] - v, start + span[1] - v))
            v += length
        return _merge(out)

    def _plottable_columns(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Per logical column of a compound: whether it can be plotted, and the running count
        (``running[c]`` plottable columns before ``c``); computed once per spec set."""
        plain = self._plain_columns
        memo = self._plottable_memo
        if memo is not None and memo[0] is plain:
            return memo[1], memo[2]
        ok = np.fromiter((plottable(spec) is None for spec in plain), dtype=bool, count=len(plain))
        running = np.zeros(len(plain) + 1, dtype=np.int64)
        np.cumsum(ok, out=running[1:])
        self._plottable_memo = (plain, ok, running)
        return ok, running

    def _logical_extent(self, c0: int, c1: int) -> tuple[int, int]:
        """The smallest logical range holding the logical columns of visual ``[c0, c1)``
        (O(runs) for a reordered layout, never per column)."""
        c1 = min(c1, self.layout.visual_count)
        if c1 <= c0:
            return (0, 0)
        if not self.layout.reordered():
            return (self.layout.logical(c0), self.layout.logical(c1 - 1) + 1)
        lo, hi = None, None
        v = 0
        for start, length in self.layout.snapshot().runs:
            span = _clip_span(v, v + length, c0, c1)
            if span is not None:
                a = start + span[0] - v
                b = start + span[1] - v
                lo = a if lo is None else min(lo, a)
                hi = b if hi is None else max(hi, b)
            v += length
        return (lo or 0, hi or 0)

    # =============================================================================== bookkeeping
    def _set_phase(self, phase: GridPhase) -> None:
        if phase != self._phase:
            self._phase = phase
            self.phaseChanged.emit(phase)

    def _new_generation(self) -> None:
        self._gen = self._grid.bump(self._view)
        self._quiet.stop()
        self._vis_inflight.clear()
        self._pre_inflight.clear()
        wanted = self._labels_wanted
        if wanted is not None and self._file_id is not None and self._gen is not None:
            # the bump made the outstanding row-label answer stale (the service drops it)
            self._grid.request_row_labels(self._view, self._gen, self._file_id, *wanted)

    def _drop_raise(self) -> bool:
        """End a held raise (``GridPort.end_raise``) without a signal; True when one was held
        (the caller emits ``raiseChanged(0)`` once its state is complete)."""
        if not self._raise:
            return False
        if self._file_id is not None and self._path is not None:
            self._grid.end_raise(self._view, self._file_id, self._path)
        self._raise = 0
        return True

    def _start_probe(self) -> None:
        self._probing = True
        self._probe_sent = False
        self._probe_ok = 0
        self._probe_failures = []

    def _evaluate_probe(self) -> None:
        """When the first visible request of a dataset or slice has answered: every tile of it
        failed with one dataset-level kind -> the error state (4.6). A retry of a partial
        failure asks only for the failed tiles; when data tiles the viewport needs are stored,
        those read fine, so failing again keeps the partial state (unless the file changed or
        went away: then the stored cells may be stale)."""
        if not self._probing or not self._probe_sent or self._vis_inflight:
            return
        self._probing = False
        failures = self._probe_failures
        self._probe_failures = []
        if self._probe_ok or not failures:
            return
        kinds = {f.kind for f in failures}
        kind = next(iter(kinds))
        if len(kinds) != 1 or kind not in DATASET_ERROR_KINDS:
            return
        if kind not in _FILE_ERROR_KINDS and any(
            k.source == 0 and k in self._store for k in self._needed
        ):
            return
        self._fatal(failures[0])

    def _fatal(self, error: ErrorInfo) -> None:
        """The data cannot be shown: the error state; for a changed or deleted file the stored
        cells are dropped (they may be stale) and the browse service checks the file."""
        self._quiet.stop()
        if error.kind in _FILE_ERROR_KINDS:
            self._vis_inflight.clear()
            self._pre_inflight.clear()
            self._store.clear()
            self._text.clear()
            self._boxes.clear()
            with contextlib.suppress(Exception):
                self._browse.check_files()
        self._set_phase("error")
        self.fatalError.emit(error)
        self._dirty_all()
        self._schedule_slice_shown()

    def _update_tile_errors(self) -> None:
        failed = self._store.failed_keys()
        found = tuple(
            TileFailure(k, error)
            for k in self._needed
            if k in failed and (error := self._store.failed(k)) is not None
        )
        if tuple(f.key for f in found) != tuple(f.key for f in self._tile_errors):
            self._tile_errors = found
            self.tileErrorsChanged.emit(found)

    def _check_slice_shown(self) -> None:
        """``sliceShown`` once every tile the viewport needs is stored or failed."""
        if not self._slice_pending or self._vis_inflight:
            return
        store = self._store
        if any(k not in store and store.failed(k) is None for k in self._needed):
            return
        self._schedule_slice_shown()

    def _schedule_slice_shown(self) -> None:
        if self._slice_pending:
            self._slice_pending = False
            self._shown.start()  # deferred: a slot may set the next slice at once

    def _tile_rect(self, tile: GridTile) -> tuple[int, int, int, int]:
        return (tile.rows[0], tile.rows[1], tile.cols[0], tile.cols[1])

    def _emit_rects(self, rects: Sequence[tuple[int, int, int, int]]) -> None:
        """Repaint the parts of ``rects`` inside the viewport (rule 0.14)."""
        v0, v1 = self._visible.rows
        logicals = self._visible.logical
        if not rects or v1 <= v0:
            return
        lo = min(logicals) if logicals else 0
        hi = max(logicals) + 1 if logicals else 0
        out: list[tuple[int, int, int, int]] = []
        for r0, r1, c0, c1 in rects:
            rows = _clip_span(r0, r1, v0, v1)
            if rows is None:
                continue
            cols = (c0, c1) if c1 - c0 >= self.layout.count else _clip_span(c0, c1, lo, hi)
            if cols is None:
                continue
            out.append((rows[0], rows[1], cols[0], cols[1]))
        if out:
            self.rectsDirty.emit(tuple(out))

    def _dirty_all(self) -> None:
        """A full repaint of the viewport."""
        r0, r1 = self.rows.visible_range()
        if r1 > r0:
            self.rectsDirty.emit(((r0, r1, 0, self.layout.count),))


def _merge(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(s for s in spans if s[1] > s[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _join_runs(runs: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """``(logical start, length)`` runs in order with consecutive ones joined (the runs of
    neighbouring column spans may continue each other) and empty ones dropped."""
    out: list[tuple[int, int]] = []
    for a, n in runs:
        if n <= 0:
            continue
        if out and out[-1][0] + out[-1][1] == a:
            out[-1] = (out[-1][0], out[-1][1] + n)
        else:
            out.append((a, n))
    return tuple(out)


class _RunIndex:
    """Membership of logical columns in ``(start, length)`` runs: the runs' merged intervals,
    sorted, answered by bisection (O(runs log runs) to build, O(log runs) per column)."""

    __slots__ = ("count", "ends", "starts")

    def __init__(self, runs: Iterable[tuple[int, int]]) -> None:
        merged = _merge((a, a + n) for a, n in runs)
        self.starts = [a for a, _ in merged]
        self.ends = [b for _, b in merged]
        self.count = sum(b - a for a, b in merged)

    def __contains__(self, logical: object) -> bool:
        if not isinstance(logical, int):
            return False
        i = bisect.bisect_right(self.starts, logical) - 1
        return i >= 0 and logical < self.ends[i]


def _cut(spans: Sequence[tuple[int, int]], count: int) -> int:
    """The stop of the first ``count`` items of merged ``spans`` (in order)."""
    left = count
    for a, b in spans:
        if b - a >= left:
            return a + left
        left -= b - a
    return spans[-1][1] if spans else 0

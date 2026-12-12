"""Payloads of the data grid (Qt-free; M3 contract 4.2.6).

The records that cross from the I/O thread (``grid_jobs``) and the worker to the UI thread
(``GridService``, ``GridController``), and the requests the UI sends the other way. Every one
holds plain values only: strings, Python ints, NumPy arrays without h5py objects (references
are resolved into :class:`~tinyh5.core.refs.RefCell` records and replaced by ``None`` before a
tile leaves the I/O thread, rule 0.21), core's frozen records (:class:`NodeInfo`,
:class:`~tinyh5.services.colspec.ColumnSpec`, the geometry of ``gridgeom``) and
:class:`ErrorInfo`. All of them pass ``check_plain(value, max_items=None)``; they pickle,
except that a :class:`~tinyh5.core.budget.BudgetLease` (a reservation in this process's
budget) cannot be copied, so a payload pickles once its ``lease`` is ``None``.

Payloads that hold memory carry its lease: a :class:`GridTile` its read's ``read_scratch``
lease, resized to the tile's measured bytes (3.6); a :class:`CellValue` and a
:class:`CopyText` a ``decoded_strings`` lease. Their ``release()`` returns it and is
idempotent; a result dropped as stale is released by ``IoService`` (``_release``).

Positions are Python ints (rule 0.12): rows, columns and indices given as NumPy integers are
converted where they are stored (:class:`GridTile`, :class:`CellRequest`,
:class:`CopyProgress`, :class:`LocatedAddrs`); a float raises ``TypeError``.

Milestone 5b (contract 4.2.7, 3.6.4-3.6.5): a :class:`ScaleSpec` may carry its ``source`` (a
table target's index, read as its source dataset by plots) and be ``auxiliary`` (a CF auxiliary
coordinate labelling the rows); :class:`RowLabels` is a late row-label change (a
variable-length ``coordinates`` read by the worker); :class:`GridOpened` carries the plan of a
table target (``table``, its categorical labels) and the adapter facts of a dataset
(``adapter``: PyTables, CF coordinates).

Thread: built on the I/O thread or the UI thread, read on the UI thread; immutable.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from tinyh5.core.adapters import TablePlan
from tinyh5.core.budget import BudgetLease
from tinyh5.core.nodeinfo import NodeInfo, SourceRef
from tinyh5.core.refs import RefCell
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.describe import AdapterFacts
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.gridgeom import (
    CellRange,
    GridSelection,
    SliceSpec,
    TileGeometry,
    TileKey,
    TileKind,
)
from tinyh5.services.requests import ViewKey

__all__ = [
    "CellRequest",
    "CellValue",
    "Conventions",
    "CopyProgress",
    "CopyRequest",
    "CopyText",
    "GridFailed",
    "GridOp",
    "GridOpened",
    "GridTile",
    "GridTiles",
    "LocatedAddrs",
    "RowLabels",
    "ScaleSpec",
    "TileFailure",
    "TileRequest",
]

#: What a :class:`GridFailed` reports the failure of.
type GridOp = Literal["open", "tiles", "cell", "copy", "conventions", "locate"]


def _ints(values: tuple[Any, ...]) -> tuple[int, ...]:
    """``values`` as Python ints (NumPy integers converted; floats raise ``TypeError``)."""
    return tuple(operator.index(v) for v in values)


def _release(lease: BudgetLease | None) -> None:
    if lease is not None:
        lease.release()


# ================================================================================ open
@dataclass(frozen=True, slots=True)
class ScaleSpec:
    """The single attached 1-D dimension scale of one dimension, of that dimension's length:
    it labels rows (``dim`` is the row dimension), columns (header line 1) or a slider's
    readout [UX29]."""

    dim: int
    path: str  #: the scale dataset (a path the bounded link lookup of ``nodeinfo`` found)
    #: its NAME; for a netCDF phantom scale the scale dataset's own name
    name: str
    length: int
    phantom: bool  #: a netCDF dimension that is not a variable: its name only, no values
    column: ColumnSpec | None  #: how its values render; None for a phantom scale
    #: Milestone 5b: where a table target's row labels (its index) are stored, so plots read
    #: the source dataset (rule 65; ``services.tables.scale_ref``); None for a dataset's scale
    source: SourceRef | None = None
    #: Milestone 5b: a CF auxiliary coordinate (``coordinates``) labels the rows, not a
    #: dimension scale (3.6.5)
    auxiliary: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class GridOpened:
    """``job_grid_open``'s result: everything the grid needs before the first tile. The
    controller reserves ``nbytes`` in ``decoded_strings`` while the view is open (3.6)."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    info: NodeInfo  #: the Slicer's snapshot, shared with the Inspector (4.2.8)
    spec: SliceSpec  #: ``SliceSpec.default`` of the dataset
    geometry: TileGeometry
    columns: tuple[ColumnSpec, ...]
    scales: tuple[ScaleSpec, ...]  #: at most one per dimension
    #: ``(path, name, value)`` of the fixed-size convention attributes read (dataset, scales)
    attrs: tuple[tuple[str, str, object], ...]
    root_attrs: tuple[tuple[str, object], ...]
    #: ``(path, names)`` of variable-length conventions left to ``WOp.CONVENTIONS``
    pending: tuple[tuple[str, tuple[str, ...]], ...]
    #: ``measure_graph_bytes((columns, scales))``, plus ``measure_graph_bytes((table,
    #: table_labels, adapter))`` when any of them is set (5b)
    nbytes: int
    #: Milestone 5b: a table target's plan (``core.adapters.TablePlan``), else None
    table: TablePlan | None = None
    #: Milestone 5b: categorical labels of the plan's columns, by categories dataset path
    #: (code -> label, display text), as ``colspec.table_column_specs`` takes them
    table_labels: Mapping[str, Mapping[int, str]] = field(default_factory=dict)
    #: Milestone 5b: PyTables and CF coordinate facts of a dataset (Inspector and summary)
    adapter: AdapterFacts | None = None


@dataclass(frozen=True, slots=True)
class RowLabels:
    """A late change of a grid's row labels (Milestone 5b, 3.6.5): the CF auxiliary
    coordinate that labels the rows of the dataset at ``path`` once the worker read its
    variable-length ``coordinates`` (``job_grid_row_labels``). ``scale`` is the new row scale
    (``auxiliary`` set), ``None`` when no listed coordinate can label the rows (the rows keep
    their numbers or dimension scale); ``coordinates`` are every listed name (resolved or
    not), for the header tooltips and the Inspector. Applies only to ``gen`` of ``view``."""

    view: ViewKey
    gen: int
    path: str
    scale: ScaleSpec | None
    coordinates: tuple[str, ...]


# ================================================================================ tiles
@dataclass(frozen=True, slots=True)
class TileRequest:
    """One visible or prefetch read: the tiles of ``keys`` in that order, each through its read
    box (3.4). Scale tiles (``key.source >= 1``) are read from the scale of ``sources``."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    spec: SliceSpec
    geometry: TileGeometry
    keys: tuple[TileKey, ...]  #: in the order to read
    sources: tuple[tuple[int, str, TileGeometry], ...] = ()  #: scales: (source, path, geometry)
    allow_temporary_budget: int = 0  #: bytes of an approved raise (every read of the view)


@dataclass(frozen=True, slots=True, eq=False)
class GridTile:
    """The values of one tile, post-processed on the I/O thread (3.4): variable-length strings
    cut at ``TILE_TEXT_BYTES``, sequences at ``TILE_SEQ_ITEMS`` elements (``lengths`` keeps the
    full size of each clipped cell), references replaced by ``None`` (``refs`` keeps their
    :class:`RefCell` records), the array a copy of its own when the read box was larger.

    ``data``: scalar ``()`` (or the subarray shape of an array-typed scalar); plain
    ``(rows, *sub)``; matrix ``(rows, cols, *sub)`` in grid orientation (transposed when the
    row dimension comes after the column dimension); record a structured ``(rows,)``.
    """

    key: TileKey
    kind: TileKind
    rows: tuple[int, int]  #: logical [r0, r1)
    cols: tuple[int, int]  #: logical [c0, c1)
    data: np.ndarray[Any, Any]
    #: record (and compound scalar): the member path of each column in [c0, c1)
    leaves: tuple[tuple[str, ...], ...] = ()
    #: local column -> full lengths of its cells (-1: not clipped), one per row
    lengths: Mapping[int, np.ndarray[Any, Any]] = field(default_factory=dict)
    #: local column -> the RefCell of each of its cells, in row order
    refs: Mapping[int, tuple[RefCell, ...]] = field(default_factory=dict)
    nbytes: int = 0  #: measured bytes of ``data`` (objects included)
    lease: BudgetLease | None = None  #: ``read_scratch``, resized to ``nbytes``
    cache_hits: int = 0
    fill_blocks: int = 0
    plan_blocks: int = 0
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", _ints(self.rows))
        object.__setattr__(self, "cols", _ints(self.cols))

    def column(self, i: int) -> np.ndarray[Any, Any]:
        """The values of local column ``i`` (``0 <= i < cols[1] - cols[0]``) as a view: 1-D,
        or ``(rows, *sub)`` for array-typed cells; a scalar's single value as one row."""
        i = operator.index(i)
        data = self.data[np.newaxis] if self.kind == "scalar" else self.data
        if self.leaves:
            if not 0 <= i < len(self.leaves):
                raise IndexError(f"column {i} outside the tile's {len(self.leaves)} columns")
            out = data
            for name in self.leaves[i]:
                out = out[name]
            return out
        if self.kind == "matrix":
            if not 0 <= i < data.shape[1]:
                raise IndexError(f"column {i} outside the tile's {data.shape[1]} columns")
            return data[:, i]
        if i != 0:
            raise IndexError(f"column {i}: a {self.kind} tile has one column")
        return data

    def release(self) -> None:
        """Return the tile's bytes to ``read_scratch``. Idempotent."""
        _release(self.lease)


@dataclass(frozen=True, slots=True)
class TileFailure:
    """A tile that could not be read (built inside the ``except`` block on the I/O thread, so
    no exception, frame or h5py id travels with it)."""

    key: TileKey
    error: ErrorInfo


@dataclass(frozen=True, slots=True, eq=False)
class GridTiles:
    """Tiles read for one :class:`TileRequest`: a partial delivery (``final`` False, after
    ``GRID_SLICE_MS`` of reading) or the last one."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    tiles: tuple[GridTile, ...]
    failed: tuple[TileFailure, ...]
    final: bool
    elapsed_ms: float

    def release(self) -> None:
        """Release every tile (a stale delivery is dropped this way). Idempotent."""
        for tile in self.tiles:
            tile.release()


# ================================================================================ worker
@dataclass(frozen=True, slots=True)
class Conventions:
    """The variable-length convention attributes ``WOp.CONVENTIONS`` read (3.5). A failed or
    cancelled request gives every value ``None`` with the error's text."""

    view: ViewKey
    gen: int
    file_id: int
    values: tuple[tuple[str, str, str | None, str | None], ...]  #: (path, name, text, error)


@dataclass(frozen=True, slots=True)
class LocatedAddrs:
    """Paths found for object addresses (``WOp.LOCATE_ADDRS``) and the addresses no link
    leads to."""

    file_id: int
    paths: tuple[tuple[int, str], ...]  #: (address, path)
    missing: tuple[int, ...]  #: addresses LOCATE found no link to

    def __post_init__(self) -> None:
        object.__setattr__(self, "paths", tuple((operator.index(a), str(p)) for a, p in self.paths))
        object.__setattr__(self, "missing", _ints(self.missing))


# ================================================================================ cells
@dataclass(frozen=True, slots=True)
class CellRequest:
    """The full value of one cell for its popover: on the I/O thread when its stored bytes are
    known and at most ``CELL_TEXT_IO_MAX``, else in the worker (``WOp.READ_CELL``)."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    index: tuple[int, ...]  #: one int per dimension of the dataset (``()`` for a scalar)
    member: str | None  #: the top-level compound member holding the cell, or None
    leaf: tuple[str, ...]  #: the cell's member path (``ColumnSpec.member_path``; ``()`` plain)
    title: str  #: the popover's title
    stored_bytes: int  #: full byte length when known, else -1
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", _ints(self.index))


@dataclass(frozen=True, slots=True, eq=False)
class CellValue:
    """A cell's full value as text; ``lease`` holds ``nbytes`` (``attr_text_nbytes``) in
    ``decoded_strings`` until the popover closes."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    title: str
    text: str
    clipped: bool  #: longer than ``ATTR_TEXT_MAX`` characters: cut, with "…"
    nbytes: int
    lease: BudgetLease | None

    def release(self) -> None:
        """Return the reserved bytes to the budget. Idempotent."""
        _release(self.lease)


# ================================================================================ copy
@dataclass(frozen=True, slots=True)
class CopyRequest:
    """Copy the selection as TSV (7 #4): the merged row spans × the merged visual column spans
    of ``ranges``; a copied cell that no range selects is an empty field."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    selection: GridSelection
    #: one spec per copied column, in visible order (the columns of the merged visual spans;
    #: hidden columns left out)
    columns: tuple[ColumnSpec, ...]
    column_index: tuple[int, ...]  #: logical column of each (matrix) or its leaf index
    ranges: tuple[CellRange, ...]  #: the selected ranges (rows, visual columns)
    headers: bool  #: Copy with Headers
    header_texts: tuple[str, ...]  #: first line when ``headers``
    row_label: str | None  #: "row" or the row scale's name, when ``headers``
    precisions: tuple[str | None, ...]  #: per column: the datetime precision shown
    #: address -> path snapshot of GridService's LRU for the file (<= ADDR_CACHE_ENTRIES)
    paths: tuple[tuple[int, str], ...] = ()
    #: an approved temporary raise (bytes) the copy's reads and text may use, as the view's
    #: other requests while it holds one (4.6: a copy refused by the budget offers the raise)
    allowance: int = 0


@dataclass(frozen=True, slots=True)
class CopyProgress:
    """How far a copy got (a ``Continue`` value every ``GRID_SLICE_MS``)."""

    view: ViewKey
    rows_done: int
    rows_total: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows_done", operator.index(self.rows_done))
        object.__setattr__(self, "rows_total", operator.index(self.rows_total))

    @property
    def fraction(self) -> float:
        """``rows_done / rows_total`` within 0..1 (1.0 when there is nothing to copy)."""
        if self.rows_total <= 0:
            return 1.0
        return min(1.0, max(0.0, self.rows_done / self.rows_total))


@dataclass(frozen=True, slots=True, eq=False)
class CopyText:
    """The finished TSV; ``lease`` holds its bytes in ``decoded_strings`` (borrowed) until it
    is on the clipboard."""

    view: ViewKey
    text: str
    rows: int
    cols: int
    nbytes: int
    lease: BudgetLease | None

    def release(self) -> None:
        """Return the reserved bytes to the budget. Idempotent."""
        _release(self.lease)


# ================================================================================ failures
@dataclass(frozen=True, slots=True)
class GridFailed:
    """A grid request that failed as a whole (a tile's own failure is a :class:`TileFailure`
    inside :class:`GridTiles`)."""

    view: ViewKey
    gen: int
    file_id: int
    path: str
    op: GridOp
    error: ErrorInfo

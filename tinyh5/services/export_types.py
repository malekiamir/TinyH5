"""Payloads and constants of the data export (Qt-free; Milestone 5a contract 4.2.5).

The records that cross from the UI thread to the worker (``WOp.EXPORT``'s spec, an
:class:`ExportSpec`) and back (:class:`DataExportProgress` as ``WProgress``,
:class:`DataExportDone` as the reply, :class:`DataExportFailed` built by the export service).
Every one is a frozen dataclass with slots that pickles and passes ``check_plain(value,
max_items=None)``: strings, Python ints and floats, the services' column specs, grid ranges and
slice specs, an :class:`~tinyh5.services.errorinfo.ErrorInfo`; never an h5py object, a lease, a
function or a QObject (rule 21).

An :class:`ExportSpec` is O(row spans + column runs + exported leaves): a matrix's exported
columns are runs of logical columns (``col_runs``) sharing one column spec, never one entry per
column (contract 3.6 #3, review M7), so a spec for 10^6 columns is a few tuples.

Positions are Python ints (rule 12): spans, runs, ids and counts given as NumPy integers are
converted where they are stored; a float raises ``TypeError``.

Thread: built on any thread, read on any thread; immutable.
"""

from __future__ import annotations

import operator
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final, Literal, get_args

from tinyh5.core.util import GiB, MiB
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.gridgeom import CellRange, SliceSpec

__all__ = [
    "EXPORT_BAND_BYTES",
    "EXPORT_FREE_MARGIN",
    "EXPORT_MAX_DECODE_FACTOR",
    "EXPORT_PART_SUFFIX",
    "EXPORT_PROGRESS_MS",
    "EXPORT_SPACE_CHECK_BYTES",
    "EXPORT_STEP_CELLS",
    "EXPORT_TEXT_CELL_BYTES",
    "EXPORT_VLEN_FIRST_ROWS",
    "DataExportDone",
    "DataExportFailed",
    "DataExportProgress",
    "ExportFormat",
    "ExportScope",
    "ExportSpec",
    "part_path",
]

type ExportFormat = Literal["csv", "npy"]
type ExportScope = Literal["selection", "rows", "dataset"]

#: A band's values and a read step's decode (or one chunk, when a chunk is larger) (3.6 #3).
EXPORT_BAND_BYTES: Final = 8 * MiB
#: Cells one format step emits at most: 34-36 ms median, at most 52 ms [EX3].
EXPORT_STEP_CELLS: Final = 1 << 16
#: First estimate of the memory one exported cell's text takes (measured 42-70 B per numeric
#: text [EX3]); after each format step the measured size per cell replaces it.
EXPORT_TEXT_CELL_BYTES: Final = 96
#: The first band of data holding variable-length (object) columns reads at most this many rows,
#: so the Slicer's size estimate exists before a full band is sized.
EXPORT_VLEN_FIRST_ROWS: Final = 256
#: The plan refuses an export whose decode estimate exceeds this many times the exported values'
#: bytes and 1 GiB (3.6 #3).
EXPORT_MAX_DECODE_FACTOR: Final = 16
#: At most one progress report per this many milliseconds.
EXPORT_PROGRESS_MS: Final = 250.0
#: Free disk an export leaves beyond its size (product decision, 7 #12).
EXPORT_FREE_MARGIN: Final = 1 * GiB
#: Free disk is checked again after every this many bytes written (rule 53).
EXPORT_SPACE_CHECK_BYTES: Final = 256 * MiB
#: Suffix of the part file an export writes before it is renamed to its target (rule 52).
EXPORT_PART_SUFFIX: Final = ".tinyh5-part"

_FORMATS: Final = frozenset(get_args(ExportFormat.__value__))
_SCOPES: Final = frozenset(get_args(ExportScope.__value__))


def part_path(out_path: str, export_id: int, pid: int) -> str:
    """The part file of export ``export_id`` of the UI process ``pid`` next to ``out_path``:
    ``f"{out_path}.{pid}-{export_id}{EXPORT_PART_SUFFIX}"``. Thread: any."""
    return f"{out_path}.{operator.index(pid)}-{operator.index(export_id)}{EXPORT_PART_SUFFIX}"


def _count(name: str, value: object) -> int:
    """``value`` as a non-negative Python int (``TypeError`` for a float or other type)."""
    try:
        out = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}") from None
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return int(out)


def _pairs(name: str, value: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """``(a, b)`` pairs of non-negative Python ints with ``a <= b``."""
    out: list[tuple[int, int]] = []
    for pair in value:
        a, b = pair
        a, b = _count(name, a), _count(name, b)
        if b < a:
            raise ValueError(f"{name} holds ({a}, {b}): the end comes before the start")
        out.append((a, b))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class ExportSpec:
    """One export (``WOp.EXPORT``'s spec): the dataset, the target and its part file, and what
    the grid shows, as spans and runs (never one entry per matrix column).

    * ``row_spans``: merged, half-open grid rows; ``rows_total`` is their sum.
    * ``col_spans``: merged, half-open visible column positions exported (hidden columns left
      out); ``col_runs`` the same columns as ``(logical start, length)`` runs in visible order
      (``ColumnLayout.logical_runs``): matrix columns along the grid's column dimension, or leaf
      indices of a compound. ``ncols`` is the sum of the run lengths.
    * ``ranges``: the selected ranges (visible positions) of a selection export: a cell no range
      selects is an empty CSV field (Copy's rule); ``()`` for row and dataset exports.
    * ``columns``: records one :class:`ColumnSpec` per exported leaf in visible order; vectors
      and matrices exactly one. ``header_texts``: records and vectors the names (Copy with
      Headers); matrices ``()`` (the worker reads the column scale).
    * ``row_label``: ``"row"`` or the row scale's name; ``None`` writes no row-number column.
    * ``precisions``: the datetime precision shown, one per entry of ``columns`` (Copy's).
    * ``all_dims``: NPY of every dimension of an N-D dataset (its shape and dtype).
    """

    export_id: int
    path: str
    out_path: str
    part_path: str
    open_paths: tuple[str, ...]
    fmt: ExportFormat
    scope: ExportScope
    slice_spec: SliceSpec
    row_spans: tuple[tuple[int, int], ...]
    col_spans: tuple[tuple[int, int], ...]
    col_runs: tuple[tuple[int, int], ...]
    ranges: tuple[CellRange, ...]
    columns: tuple[ColumnSpec, ...]
    header_texts: tuple[str, ...]
    row_label: str | None
    header: bool
    precisions: tuple[str | None, ...]
    all_dims: bool = False
    allow_temporary_budget: int = 0

    def __post_init__(self) -> None:
        if self.fmt not in _FORMATS:
            raise ValueError(f"fmt must be one of {sorted(_FORMATS)}, not {self.fmt!r}")
        if self.scope not in _SCOPES:
            raise ValueError(f"scope must be one of {sorted(_SCOPES)}, not {self.scope!r}")
        given: object = self.slice_spec
        if not isinstance(given, SliceSpec):
            raise TypeError(f"slice_spec must be a SliceSpec, not {type(given).__name__}")
        object.__setattr__(self, "export_id", _count("export_id", self.export_id))
        allowance = _count("allow_temporary_budget", self.allow_temporary_budget)
        object.__setattr__(self, "allow_temporary_budget", allowance)
        object.__setattr__(self, "open_paths", tuple(str(p) for p in self.open_paths))
        object.__setattr__(self, "row_spans", _pairs("row_spans", self.row_spans))
        object.__setattr__(self, "col_spans", _pairs("col_spans", self.col_spans))
        runs = tuple((_count("col_runs", a), _count("col_runs", n)) for a, n in self.col_runs)
        object.__setattr__(self, "col_runs", runs)
        object.__setattr__(self, "ranges", tuple(self.ranges))
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "header_texts", tuple(self.header_texts))
        object.__setattr__(self, "precisions", tuple(self.precisions))
        if sum(b - a for a, b in self.col_spans) != sum(n for _, n in runs):
            raise ValueError("col_spans and col_runs must name the same number of columns")

    @property
    def rows_total(self) -> int:
        """Exported grid rows: the sum of the row spans' lengths."""
        return sum(b - a for a, b in self.row_spans)

    @property
    def ncols(self) -> int:
        """Exported columns: the sum of the column runs' lengths."""
        return sum(n for _, n in self.col_runs)


@dataclass(frozen=True, slots=True)
class DataExportProgress:
    """How far an export got (``WProgress`` of ``WOp.EXPORT``, at most every
    :data:`EXPORT_PROGRESS_MS`): rows written of ``rows_total`` and the bytes in the part file."""

    export_id: int
    rows_done: int
    rows_total: int
    bytes_written: int

    def __post_init__(self) -> None:
        for name in ("export_id", "rows_done", "rows_total", "bytes_written"):
            object.__setattr__(self, name, _count(name, getattr(self, name)))

    @property
    def fraction(self) -> float:
        """``rows_done / rows_total`` within 0..1 (1.0 when there is nothing to export)."""
        if self.rows_total <= 0:
            return 1.0
        return min(1.0, max(0.0, self.rows_done / self.rows_total))


@dataclass(frozen=True, slots=True)
class DataExportDone:
    """A finished export (``WOp.EXPORT``'s reply): the target holds ``nbytes`` bytes of ``rows``
    rows. ``warnings`` carries the M3 text of a virtual dataset whose source files were missing
    (their fill values were exported)."""

    export_id: int
    out_path: str
    rows: int
    nbytes: int
    elapsed_ms: float
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("export_id", "rows", "nbytes"):
            object.__setattr__(self, name, _count(name, getattr(self, name)))
        object.__setattr__(self, "elapsed_ms", float(self.elapsed_ms))
        object.__setattr__(self, "warnings", tuple(self.warnings))


@dataclass(frozen=True, slots=True)
class DataExportFailed:
    """An export that ended without its target: the error (``cancelled`` after a Cancel whose
    final reply was ``Cancelled``)."""

    export_id: int
    out_path: str
    error: ErrorInfo
    cancelled: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "export_id", _count("export_id", self.export_id))
        object.__setattr__(self, "cancelled", bool(self.cancelled))

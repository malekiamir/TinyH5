"""Jobs of the data grid on the interactive I/O thread (Qt-free; M3 contract 4.2.7).

``GridService`` submits these to the ``IoService`` as ``functools.partial(job, **plain)``; each
runs on the I/O thread as ``job(ctx, token)`` and returns plain records of ``grid_types`` (the
payload rule: no h5py object, file handle or exception ever leaves this thread, rule 0.21).
Every value goes through the I/O context's one :class:`~tinyh5.core.slicer.Slicer`
(``IoContext.slicer``), whose ``BlockCache`` serves repeated reads.

* :func:`job_grid_open`: :func:`describe_columns` (shared with the plot's ``job_plot_open``),
  then the dataset's NodeInfo (the Slicer's snapshot, shared with the
  Inspector), its convention attributes of fixed size (variable-length ones are left to the
  worker's ``CONVENTIONS``, contract 3.5), the root's, one dimension scale per dimension, the
  column specs, and the tile geometry (contract 3.4) with the object-size estimate seeded by one
  read of :data:`~tinyh5.services.gridgeom.SEED_ROWS` rows (the only value read of the open).
* :func:`job_grid_tiles`: :func:`read_tile` for each key of a :class:`TileRequest`; after
  :data:`GRID_SLICE_MS` of wall time the tiles read so far are delivered and the rest continues
  as a new job (``Continue``), so a newer request with the same key stops it between tiles.
* :func:`job_grid_cell`: the full text of one cell for its popover (values up to
  :data:`CELL_TEXT_IO_MAX` stored bytes; larger ones are read by the worker's ``READ_CELL``).
* :func:`job_grid_copy`: the canonical TSV of a selection (contract 7 #4), built in row chunks
  with bounded formatting (rule 0.16) and delivered progress every :data:`GRID_SLICE_MS`. Its
  value reads and row labels are :func:`copy_column_values` and :func:`row_label_texts`, which
  the worker's data export calls too with its own Slicer (M5a contract 4.2.7), together with
  :func:`column_header_texts` (a matrix's header line from its column scale).
* :func:`job_grid_end_raise`, :func:`job_grid_clear_caches`: drop a raised one-chunk cache, or
  the file's cached blocks and chunk caches (tests and ``measure_m3`` only).

Tile post-processing (contract 3.4), on this thread before delivery: a tile read through a
larger read box is cut from it and copied (``np.array(view, order="C", copy=True)``: a view
would keep the whole box alive behind a tile-sized lease [critic-risk cr1]) under its own
``read_scratch`` lease, and the box's lease is released; a matrix whose row dimension comes
after its column dimension is transposed (a view); variable-length strings longer than
:data:`TILE_TEXT_BYTES` bytes and sequences longer than :data:`TILE_SEQ_ITEMS` elements are cut
and their full lengths recorded (a 64 MiB string then costs the UI process 4 KiB [L2]);
references are resolved into :class:`~tinyh5.core.refs.RefCell` records (``core.refs.
resolve_refs``, no name lookup, rule 0.17) and replaced by ``None``; references nested inside
arrays or sequences cannot be shown and are dropped (the tile carries a warning); then the
tile's bytes are measured and its lease resized to them (3.6).

Failures: a :class:`~tinyh5.core.errors.TinyH5Error` of one tile becomes a
:class:`TileFailure` built inside the ``except`` block (``error_info`` strips the exception, so
no frame holding an h5py id survives it [G3][G4]); :class:`FileChangedError` and
:class:`FileGoneError` fail the whole request. A request cancelled between tiles releases the
tiles of its current slice before :class:`~tinyh5.services.requests.Cancelled` propagates
(``IoService`` delivers nothing for a cancelled job, so only the garbage collector would free
them otherwise).

Milestone 5b (contract 4.2.7, 3.6.4-3.6.5): :func:`describe_columns` describes a pandas table
target (``"<group>\\x00table"``, resolved only by the Slicer, rule 64) from its plan: the
columns of ``colspec.table_column_specs`` (each with its source; categorical labels read here,
at most ``CATEGORY_LABELS_MAX``), the index as the row scale (with its source) and the plan
itself; tiles, cells and copies of a target go through ``Slicer.read`` like any dataset's. For a
dataset it adds the PyTables notes of a ``CLASS="TABLE"`` (``FIELD_n_NAME`` / ``FIELD_n_FILL``,
the indexes under ``_i_<name>``, at most :data:`PYTABLES_INDEX_MAX` listed) and a CF auxiliary
coordinate labelling the rows when no dimension scale does (a fixed-length ``coordinates``;
a variable-length one arrives later through :func:`job_grid_row_labels`).

Thread: I/O (every function), except :func:`copy_refusal` and :func:`merged_spans` (any), and
:func:`copy_column_values`, :func:`row_label_texts` and :func:`column_header_texts` (the I/O
thread or the worker, each with its own Slicer).
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import math
import operator
import posixpath
import re
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import numpy as np

from tinyh5.core.adapters import (
    CATEGORY_LABELS_MAX,
    TablePart,
    TablePlan,
    choose_row_coordinate,
    coordinate_names,
    split_target,
    table_target,
)
from tinyh5.core.budget import DECODED_STRINGS, READ_SCRATCH, BudgetLease
from tinyh5.core.dtypes import DtypeInfo, FieldInfo
from tinyh5.core.errors import (
    BudgetExceededError,
    FileChangedError,
    FileGoneError,
    ObjectNotFoundError,
    TinyH5Error,
)
from tinyh5.core.filehandle import FileHandle
from tinyh5.core.nodeinfo import (
    ENTRY_GROUP,
    Layout,
    NodeInfo,
    NodeKind,
    child_entries,
    inspect_node,
    normalize_path,
)
from tinyh5.core.refs import RefCell, resolve_refs
from tinyh5.core.slicer import ReadRequest, Slicer
from tinyh5.core.util import KiB, measure_graph_bytes, measure_object_bytes
from tinyh5.services import cells
from tinyh5.services.colspec import (
    CONVENTION_NAMES,
    CONVENTION_SUFFIXES,
    TIME_KINDS,
    ColumnSpec,
    Labels,
    column_specs,
    pytables_index_kind,
    pytables_notes,
    table_column_specs,
    table_index_spec,
    with_notes,
)
from tinyh5.services.describe import (
    PREVIEW_CHARS,
    AdapterFacts,
    display_path,
    display_text,
    format_value,
)
from tinyh5.services.errorinfo import ErrorInfo, error_info
from tinyh5.services.grid_types import (
    CellRequest,
    CellValue,
    CopyProgress,
    CopyRequest,
    CopyText,
    GridOpened,
    GridTile,
    GridTiles,
    RowLabels,
    ScaleSpec,
    TileFailure,
    TileRequest,
)
from tinyh5.services.gridgeom import (
    SEED_ROWS,
    TILE_ROWS_1D,
    CellRange,
    SliceSpec,
    TileGeometry,
    TileKey,
)
from tinyh5.services.io_context import (
    ATTR_TEXT_MAX,
    IoContext,
    attr_text_nbytes,
    listed_conventions,
)
from tinyh5.services.requests import Cancelled, CancelToken, Continue, ViewKey
from tinyh5.services.timefmt import PHANTOM_SCALE_PREFIX

__all__ = [
    "CELL_TEXT_IO_MAX",
    "CONVENTION_VALUE_LIMIT",
    "COPY_MAX_CELLS",
    "COPY_TEXT_MAX_CHARS",
    "FORMAT_PAUSE_S",
    "FORMAT_SLICE",
    "GRID_SLICE_MS",
    "PYTABLES_INDEX_MAX",
    "TILE_SEQ_ITEMS",
    "TILE_TEXT_BYTES",
    "TOO_MANY_CHARS",
    "CopyLike",
    "CopyState",
    "DatasetColumns",
    "cell_text",
    "column_header_texts",
    "convention_attrs",
    "copy_column_values",
    "copy_refusal",
    "describe_columns",
    "job_grid_cell",
    "job_grid_clear_caches",
    "job_grid_copy",
    "job_grid_end_raise",
    "job_grid_open",
    "job_grid_row_labels",
    "job_grid_tiles",
    "merged_spans",
    "read_tile",
    "row_label_texts",
]

log = logging.getLogger(__name__)

#: Wall time after which a tile request or a copy delivers what it has and continues as a new
#: job (``Continue``).
GRID_SLICE_MS: Final = 20.0
#: Popover texts of values up to this many stored bytes are read on the I/O thread (16 MB of
#: CJK text took 6.2 ms with the hybrid decode, 4 MB of escapes 131 ms [RN10]); larger values
#: go to the worker's ``READ_CELL``.
CELL_TEXT_IO_MAX: Final = 64 * KiB
#: Variable-length strings longer than this many bytes are cut in tiles (3.4).
TILE_TEXT_BYTES: Final = 4_096
#: Variable-length sequences longer than this many elements are cut in tiles (3.4).
TILE_SEQ_ITEMS: Final = 256
#: Fixed-size convention attributes are read up to this many bytes each.
CONVENTION_VALUE_LIMIT: Final = 4_096
#: Copy refuses more cells than this (the merged row spans × the merged column spans, 7 #4).
COPY_MAX_CELLS: Final = 100_000
#: Copy refuses more characters than this (a bound of the clipboard's copy, which the budget
#: cannot see).
COPY_TEXT_MAX_CHARS: Final = 16_000_000
#: Rule 0.16 on the copy path: elements one NumPy formatting call (and parts one ``str.join``)
#: covers at most, and the pause between consecutive such calls (the values of ``cells``).
FORMAT_SLICE: Final = cells.FORMAT_SLICE
FORMAT_PAUSE_S: Final = cells.FORMAT_PAUSE_S
#: The error of a copy holding more than :data:`COPY_TEXT_MAX_CHARS` characters.
TOO_MANY_CHARS: Final = (
    "The selected cells hold more than 16,000,000 characters of text. Copy fewer cells."
)
#: A tile warning: a type holding references inside arrays or sequences.
_NESTED_REFS_NOTE: Final = "References inside arrays or sequences are not shown."
#: Children of a PyTables ``_i_<table>`` index group listed for the "Indexed" notes (3.6.5).
PYTABLES_INDEX_MAX: Final = 256
#: Groups a CF auxiliary coordinate name is looked up in: the variable's group and its
#: ancestors, nearest first, at most this many (3.6.5; netCDF files are shallow).
_COORDINATE_LEVELS: Final = 64
#: Links a coordinate name (or an index path) may add below the group it is looked up from;
#: each is checked to be a hard link before anything is opened through it.
_NAME_COMPONENTS_MAX: Final = 64
#: Hard-link checks (one ``inspect_node`` each) one dataset's CF coordinate lookup makes at
#: most, shared by every name, every group it is looked up from and every link on the way
#: (3.6.5): names of many components through links back to their own group cost about 70 µs a
#: check, so without this bound a crafted file held the I/O thread for seconds per open (gate
#: 2, review finding 2: 2.2 s for 8 names, 8.4 s for 31). Names still unresolved when the
#: checks run out stay unresolved (no row labels from them). Shallow netCDF files need a few.
_COORDINATE_CHECKS_MAX: Final = 512
#: A coordinate lookup also ends after this long (ms): every check opens its path from the
#: root, so below a variable thousands of groups deep each one costs about a millisecond (gate
#: 2: 0.6-0.75 s for 512 checks 1,000 groups deep). Lookups in real files take about 1 ms.
_COORDINATE_LOOKUP_MS: Final = 50.0
#: The lookup checks its token after this many hard-link checks.
_COORDINATE_CHECKS_PER_TOKEN: Final = 16
#: The attributes of a candidate coordinate that tell whether it is time-like (3.6.5).
_TIME_LIKE_ATTRS: Final = frozenset({"axis", "standard_name", "units"})
_FIELD_ATTR_RE: Final = re.compile(r"FIELD_(\d{1,9})_(NAME|FILL)")
_INDEX_ATTRS: Final = frozenset({"CLASS", "optlevel", "kind"})
#: Header tooltip line of a row scale that is a CF auxiliary coordinate (5.4).
_AUXILIARY_LINE: Final = "Row labels from the auxiliary coordinate {name}"
#: Rows of one copy chunk: at most this many cells (and at most ``TILE_ROWS_1D`` rows).
_COPY_CHUNK_CELLS: Final = 65_536
#: :func:`column_header_texts` reads a sparse set of columns' scale values as their bounding
#: range when that range is at most this long (or twice the number of columns).
_HEADER_SPAN_MIN: Final = 4_096

type _Selection = tuple[int | slice, ...]


# ---------------------------------------------------------------------------------- helpers
def _is_record(dt: DtypeInfo | None) -> bool:
    """A compound shown as columns (complex numbers stored as compounds are one column)."""
    return dt is not None and dt.hdf5_class == "compound" and not dt.is_complex


def _holds_objects(dt: DtypeInfo | None) -> bool:
    """Values are Python objects (variable-length data, references) somewhere in the type."""
    if dt is None:
        return False
    if dt.is_object or dt.has_vlen or dt.has_refs:
        return True
    return dt.read_dtype is not None and bool(dt.read_dtype.hasobject)


def _leaves(
    fields: Iterable[FieldInfo], prefix: tuple[str, ...] = ()
) -> list[tuple[tuple[str, ...], DtypeInfo]]:
    """``(member path, type)`` of every leaf under ``fields``, in ``flat_fields`` order (nested
    compounds flattened, as ``colspec`` walks them)."""
    out: list[tuple[tuple[str, ...], DtypeInfo]] = []
    for member in fields:
        here = (*prefix, member.name)
        if _is_record(member.type):
            out.extend(_leaves(member.type.fields, here))
        else:
            out.append((here, member.type))
    return out


def _tile_leaves(
    dti: DtypeInfo, geometry: TileGeometry, key: TileKey, ncols: int
) -> list[tuple[tuple[str, ...], DtypeInfo]]:
    """The leaves of a record tile's columns: those of its field group (only that group's
    top-level members are walked), or of every member for a single group or a scalar."""
    groups = geometry.group_fields
    if geometry.kind == "record" and groups is not None and 0 <= key.tc < len(groups):
        start = sum(len(g) for g in groups[: key.tc])
        members = dti.fields[start : start + len(groups[key.tc])]
        out = _leaves(members)
        if len(out) == ncols:
            return out
    out = _leaves(dti.fields)
    if geometry.kind == "record" and groups is not None:
        r0, r1, c0, c1 = geometry.tile_rect(key)
        del r0, r1
        return out[c0:c1]
    return out


def _member_type(dti: DtypeInfo, names: Sequence[str]) -> DtypeInfo:
    """The type of the member reached by ``names`` (``dti`` itself for ``()``)."""
    out = dti
    for name in names:
        for member in out.fields:
            if member.name == name:
                out = member.type
                break
        else:
            raise ObjectNotFoundError(name, detail=f"no compound member {name!r}")
    return out


def _columns_of(
    data: np.ndarray[Any, Any], kind: str, leaves: Sequence[tuple[str, ...]]
) -> list[np.ndarray[Any, Any]]:
    """Views of a tile's local columns (writes go to ``data``)."""
    base = data[np.newaxis] if kind == "scalar" else data
    if leaves:
        out: list[np.ndarray[Any, Any]] = []
        for names in leaves:
            view = base
            for name in names:
                view = view[name]
            out.append(view)
        return out
    if kind == "matrix":
        return [base[:, i] for i in range(base.shape[1])]
    return [base]


def _cells(values: np.ndarray[Any, Any]) -> Iterable[Any]:
    """Indexes of every element of ``values`` (each cell of an object column)."""
    if values.ndim == 1:
        return range(values.shape[0])
    return np.ndindex(values.shape)


def _clip(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any] | None:
    """Cut long strings and sequences of an object column in place (3.4): strings to
    :data:`TILE_TEXT_BYTES` bytes, sequences to :data:`TILE_SEQ_ITEMS` elements. Returns the
    full length of every cell in C order (-1 where nothing was cut), or ``None`` when nothing
    was."""
    lengths: np.ndarray[Any, Any] | None = None
    for i, at in enumerate(_cells(values)):
        value = values[at]
        full = -1
        cut: object = None
        if isinstance(value, (bytes, str)) and len(value) > TILE_TEXT_BYTES:
            full = len(value)
            cut = value[:TILE_TEXT_BYTES]
        elif isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] > TILE_SEQ_ITEMS:
            full = int(value.shape[0])
            cut = value[:TILE_SEQ_ITEMS].copy()  # a copy: a view would keep the whole sequence
        if full < 0:
            continue
        values[at] = cut
        if lengths is None:
            lengths = np.full(int(values.size), -1, dtype=np.int64)
        lengths[i] = full
    return lengths


def _is_h5py(value: object) -> bool:
    module = type(value).__module__ or ""
    return module == "h5py" or module.startswith("h5py.")


def _holds_h5py(value: object) -> bool:
    if isinstance(value, np.ndarray):
        if not value.dtype.hasobject:
            return False
        if value.dtype.names is not None:
            return any(_holds_h5py(value[name]) for name in value.dtype.names)
        return any(_holds_h5py(x) for x in value.flat)
    if isinstance(value, np.void):
        return value.dtype.names is not None and any(
            _holds_h5py(value[name]) for name in value.dtype.names
        )
    return _is_h5py(value)


def _drop_nested_refs(values: np.ndarray[Any, Any]) -> bool:
    """Replace each cell of an object column that holds h5py objects (references inside arrays
    or sequences) with ``None``; whether any was."""
    dropped = False
    for at in _cells(values):
        if _holds_h5py(values[at]):
            values[at] = None
            dropped = True
    return dropped


def _selection(
    shape: tuple[int, ...],
    row_dim: int,
    col_dim: int | None,
    *,
    rows: tuple[int, int],
    cols: tuple[int, int] | None,
    index: Sequence[int],
) -> _Selection:
    """One item per dimension: the row range at ``row_dim``, the column range at ``col_dim``
    (when ``cols`` is given), the slider index elsewhere."""
    items: list[int | slice] = []
    for d in range(len(shape)):
        if d == row_dim:
            items.append(slice(rows[0], rows[1]))
        elif d == col_dim and cols is not None:
            items.append(slice(cols[0], cols[1]))
        else:
            items.append(int(index[d]) if d < len(index) else 0)
    return tuple(items)


def merged_spans(spans: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """``[start, stop)`` spans sorted and merged where they overlap or touch (empty ones
    dropped). Thread: any."""
    out: list[tuple[int, int]] = []
    for a, b in sorted(s for s in spans if s[1] > s[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return tuple(out)


def copy_refusal(cells_: int) -> ErrorInfo:
    """The refusal of a copy of ``cells_`` > :data:`COPY_MAX_CELLS` cells (contract 4.6: "This
    selection has {n:,} cells. Copy is limited to 100,000 cells."), a ``BudgetExceededError``
    record with ``needed`` and ``available``. Thread: any."""
    return ErrorInfo(
        kind="BudgetExceededError",
        user_message=(
            f"This selection has {cells_:,} cells. Copy is limited to {COPY_MAX_CELLS:,} cells."
        ),
        hint=None,
        detail="",
        technical="",
        internal=False,
        extra=(("needed", cells_), ("available", COPY_MAX_CELLS)),
    )


def _str_join(sep: str, parts: Sequence[str]) -> str:
    """The one ``str.join`` of the copy path (spied by the rule-0.16 test)."""
    return sep.join(parts)


def _join(sep: str, parts: Sequence[str]) -> str:
    """``sep.join(parts)`` in calls of at most :data:`FORMAT_SLICE` parts each (rule 0.16)."""
    if len(parts) <= FORMAT_SLICE:
        return _str_join(sep, parts)
    pieces = [
        _str_join(sep, parts[i : i + FORMAT_SLICE]) for i in range(0, len(parts), FORMAT_SLICE)
    ]
    return _join(sep, pieces)


# ---------------------------------------------------------------------------------- conventions
def _convention_filter(info: NodeInfo) -> Callable[[str], bool]:
    """Whether an attribute name is one ``colspec.column_specs`` may use for ``info``
    (``colspec.convention_names``' rule: :data:`CONVENTION_NAMES`, and ``<member><suffix>`` for
    each top-level compound member and each of :data:`CONVENTION_SUFFIXES`)."""
    dti = info.dtype_info
    members: frozenset[str] = frozenset()
    if dti is not None and _is_record(dti):
        members = frozenset(m.name for m in dti.fields)

    def wanted(name: str) -> bool:
        if name in CONVENTION_NAMES:
            return True
        return any(
            name.endswith(suffix) and name[: -len(suffix)] in members
            for suffix in CONVENTION_SUFFIXES
        )

    return wanted


def convention_attrs(
    handle: FileHandle, path: str, wanted: Callable[[str], bool]
) -> tuple[dict[str, object], frozenset[str]]:
    """``(fixed values, variable-length names)`` of the attributes of ``path`` that ``wanted``
    accepts (core ``list_attrs(read_vlen=False, value_limit=CONVENTION_VALUE_LIMIT)``): fixed-size
    values of at most :data:`CONVENTION_VALUE_LIMIT` bytes are returned, variable-length ones
    are named for the worker's ``CONVENTIONS`` (contract 3.5); unreadable, empty, larger and
    reference-holding attributes are left out. Thread: I/O."""
    return listed_conventions(handle, path, wanted, value_limit=CONVENTION_VALUE_LIMIT)


def _conventions_of(handle: FileHandle, info: NodeInfo) -> tuple[dict[str, object], frozenset[str]]:
    """:func:`convention_attrs` of a dataset; a listing that fails (other than the file
    changing or going) gives none, so the values stay viewable."""
    try:
        return convention_attrs(handle, info.path, _convention_filter(info))
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error:
        log.debug("the attributes of %s cannot be listed", info.path, exc_info=True)
        return {}, frozenset()


# ---------------------------------------------------------------------------------- open
@dataclass(frozen=True, slots=True, eq=False)
class DatasetColumns:
    """What :func:`describe_columns` finds for one dataset (plain values only): the Slicer's
    NodeInfo, the column specs (variable-length conventions still pending), one dimension scale
    per dimension, the fixed-size convention attributes of the dataset and its scales as
    ``(path, name, value)``, the root's as ``(name, value)``, and the variable-length ones left
    to the worker's ``CONVENTIONS`` as ``(path, names)``."""

    info: NodeInfo
    columns: tuple[ColumnSpec, ...]
    scales: tuple[ScaleSpec, ...]
    attrs: tuple[tuple[str, str, object], ...]
    root_attrs: tuple[tuple[str, object], ...]
    pending: tuple[tuple[str, tuple[str, ...]], ...]
    #: Milestone 5b: a table target's plan and its categorical labels (by categories path)
    table: TablePlan | None = None
    table_labels: Mapping[str, Mapping[int, str]] = field(default_factory=dict)
    #: Milestone 5b: a dataset's PyTables and CF coordinate facts (None: neither)
    adapter: AdapterFacts | None = None


def describe_columns(
    ctx: IoContext, handle: FileHandle, path: str, token: CancelToken
) -> DatasetColumns:
    """The first half of :func:`job_grid_open` (contract 4.2.7, M4 4.2.7): the dataset's
    NodeInfo (the Slicer's snapshot, shared with the Inspector), its fixed-size convention
    attributes (variable-length ones are left to the worker, contract 3.5), the root's, one
    dimension scale per dimension and the column specs. ``job_plot_open`` builds its column
    specs and scales with it, so the plot and the grid describe a column alike. A path that is
    not a dataset (or a link that reaches none) raises :class:`ObjectNotFoundError`; a
    ``handle`` the context does not hold raises :class:`TinyH5Error`. Thread: I/O.

    Milestone 5b: a table target is described from its plan (:func:`_describe_table`; a
    refused key raises ``TableRefusedError``, labels that do not fit
    :class:`BudgetExceededError`); a PyTables table's columns gain their PyTables tooltip lines
    and a variable with a fixed-length CF ``coordinates`` its auxiliary row coordinate when no
    dimension scale labels its rows (``adapter`` records both)."""
    target = split_target(path)
    if target is not None:
        return _describe_table(ctx, handle, path, target[0], target[1], token)
    slicer = ctx.slicer
    info = slicer.info(handle, path)
    dti = info.dtype_info
    if not info.is_dataset or dti is None:
        what = info.object_kind.value.replace("_", " ")
        raise ObjectNotFoundError(path, detail=f"'{info.path}' is a {what}, not a dataset")
    token.check()
    fixed, vlen = _conventions_of(handle, info)
    attrs: list[tuple[str, str, object]] = [(info.path, k, v) for k, v in fixed.items()]
    pending: list[tuple[str, tuple[str, ...]]] = []
    if vlen:
        pending.append((info.path, tuple(sorted(vlen))))
    root = ctx.root_attrs(_file_id_of(ctx, handle))
    token.check()
    scales = _scales(slicer, handle, info, attrs=attrs, pending=pending, token=token)
    columns = column_specs(info, fixed, root, pending=vlen)
    pytables = _pytables(slicer, handle, info, fixed, token)
    if pytables is not None:
        columns = with_notes(columns, pytables[2])
    names = coordinate_names(_attr_text(fixed.get("coordinates")))
    row_coordinate: str | None = None
    if names:
        aux = _auxiliary_scale(slicer, handle, info, scales, names, attrs, pending, token)
        if aux is not None:
            scales = [s for s in scales if s.dim != aux.dim]
            scales.append(aux)
            scales.sort(key=lambda s: s.dim)
            row_coordinate = aux.name
    adapter: AdapterFacts | None = None
    if pytables is not None or names:
        adapter = AdapterFacts(
            pytables_rows=None if pytables is None else pytables[0],
            indexed=() if pytables is None else pytables[1],
            coordinates=names,
            row_coordinate=row_coordinate,
            column_notes=() if pytables is None else tuple(sorted(pytables[2].items())),
        )
    return DatasetColumns(
        info=info,
        columns=columns,
        scales=tuple(scales),
        attrs=tuple(attrs),
        root_attrs=tuple(root.items()),
        pending=tuple(pending),
        adapter=adapter,
    )


def _attr_text(value: object) -> str | None:
    """A fixed-length string attribute value as text (``None`` for anything else)."""
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", "surrogateescape").rstrip("\x00")
    if isinstance(value, (str, np.str_)):
        return str(value).rstrip("\x00")
    return None


# ---------------------------------------------------------------------------------- tables
def _label_text(value: object) -> str:
    """A categorical label as display text (bytes decoded, numbers written as numbers)."""
    return display_text(format_value(value, None, max_chars=PREVIEW_CHARS))


def _category_labels(
    slicer: Slicer, handle: FileHandle, plan: TablePlan, token: CancelToken
) -> dict[str, Labels]:
    """Code -> label of every categorical column of ``plan`` whose labels the plan read (the
    ``values`` field of pandas' ``meta/<column>/meta/table``, at most
    ``CATEGORY_LABELS_MAX``), by categories path. A labels table that cannot be read (or does
    not fit now) leaves its column showing codes; a changed or gone file raises."""
    out: dict[str, Labels] = {}
    paths = [c.categories for c in plan.columns if c.categories is not None]
    for path in dict.fromkeys(paths):
        token.check()
        try:
            with slicer.read(handle, ReadRequest(path, fields=("values",))) as result:
                array = result.array
                values = array["values"] if array.dtype.names else array
                if values.ndim != 1 or values.shape[0] > CATEGORY_LABELS_MAX:
                    continue
                out[path] = Labels((i, _label_text(v)) for i, v in enumerate(values.tolist()))
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error:
            log.debug("the categories %s cannot be read", path, exc_info=True)
    return out


def _index_read_path(plan: TablePlan) -> str | None:
    """Where a table's row labels are read: a fixed frame's ``axis1`` (or a series'
    ``index``) dataset, or the table-format target ``"<group>\\x00index"``."""
    if plan.index is None:
        return None
    if plan.kind in ("pandas_frame_table", "pandas_series_table"):
        return table_target(plan.group, "index")
    return plan.index.source


def _table_index(
    slicer: Slicer, handle: FileHandle, plan: TablePlan
) -> tuple[NodeInfo, ColumnSpec] | None:
    """The NodeInfo and column spec of a table's row labels (``None``: row numbers)."""
    ipath = _index_read_path(plan)
    if ipath is None:
        return None
    try:
        iinfo = slicer.info(handle, ipath)
    except (FileChangedError, FileGoneError, BudgetExceededError):
        raise
    except TinyH5Error:
        log.debug("the index %s of %s cannot be described", ipath, plan.group, exc_info=True)
        return None
    if not iinfo.is_dataset or iinfo.shape != (plan.rows,):
        return None
    spec = table_index_spec(plan, iinfo)
    return None if spec is None else (iinfo, spec)


def _describe_table(  # noqa: PLR0917 (describe_columns' arguments and the split target)
    ctx: IoContext,
    handle: FileHandle,
    path: str,
    group: str,
    part: TablePart,
    token: CancelToken,
) -> DatasetColumns:
    """:func:`describe_columns` of a table target (3.6.4): the synthetic NodeInfo and the plan
    from the Slicer, the columns of ``colspec.table_column_specs`` with the categorical labels
    read here, and the index as the row scale (``source`` set, so a plot reads its source).
    The ``"index"`` part is one column, the index itself."""
    slicer = ctx.slicer
    info = slicer.info(handle, path)
    plan = slicer.table_plan(handle, group)
    root = ctx.root_attrs(_file_id_of(ctx, handle))
    token.check()
    if part == "index":
        spec = table_index_spec(plan, info)
        if spec is None:
            raise ObjectNotFoundError(path, detail=f"the table '{plan.group}' has no index part")
        return DatasetColumns(
            info=info,
            columns=(spec,),
            scales=(),
            attrs=(),
            root_attrs=tuple(root.items()),
            pending=(),
            table=plan,
        )
    labels = _category_labels(slicer, handle, plan, token)
    columns = table_column_specs(plan, info, labels)
    scales: list[ScaleSpec] = []
    found = _table_index(slicer, handle, plan)
    if found is not None:
        iinfo, spec = found
        scales.append(
            ScaleSpec(
                0,
                iinfo.path,
                plan.index_name,
                plan.rows,
                False,
                spec,
                source=info.index_source,
            )
        )
    return DatasetColumns(
        info=info,
        columns=columns,
        scales=tuple(scales),
        attrs=(),
        root_attrs=tuple(root.items()),
        pending=(),
        table=plan,
        table_labels=labels,
    )


# ---------------------------------------------------------------------------------- PyTables
def _int_attr(value: object) -> int | None:
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return None


class _Checks:
    """What is left of one coordinate lookup's hard-link checks: at most
    :data:`_COORDINATE_CHECKS_MAX`, none once :data:`_COORDINATE_LOOKUP_MS` have passed; and the
    lookup's token (checked every :data:`_COORDINATE_CHECKS_PER_TOKEN`)."""

    __slots__ = ("deadline", "left", "token")

    def __init__(self, token: CancelToken) -> None:
        self.left = _COORDINATE_CHECKS_MAX
        self.token = token
        self.deadline = time.perf_counter() + _COORDINATE_LOOKUP_MS / 1000.0

    def spend(self) -> bool:
        """Take one check: false when none is left (raises ``Cancelled`` when cancelled)."""
        if self.left <= 0:
            return False
        self.left -= 1
        if time.perf_counter() > self.deadline:
            self.left = 0  # this check still runs; the lookup ends after it
        if self.left % _COORDINATE_CHECKS_PER_TOKEN == 0:
            self.token.check()
        return True


def _local_node(
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    *,
    trusted: str | None = None,
    checks: _Checks | None = None,
) -> NodeInfo | None:
    """The Slicer's NodeInfo of ``path`` when every link from ``trusted`` (a group the caller
    already reached, default the parent of ``path``) down to it is a hard link: ``None`` when
    nothing is there, a link on the way is soft, external or user-defined (never followed
    here: another file may sit on a hung mount), or it cannot be read; a changed or gone file
    raises. Unresolved ``inspect_node`` calls first (no other file is opened), then the shared
    snapshot. With ``checks`` each ``inspect_node`` spends one of them, and a path needing more
    than are left is ``None`` without any (a cancelled token raises ``Cancelled``)."""
    norm = normalize_path(path)
    base = normalize_path(trusted) if trusted is not None else posixpath.dirname(norm) or "/"
    prefix = base.rstrip("/") + "/"
    if norm == "/" or not norm.startswith(prefix):
        return None
    parts = norm[len(prefix) :].split("/")
    if len(parts) > _NAME_COMPONENTS_MAX:
        return None
    if checks is not None and len(parts) > checks.left:
        return None
    try:
        here = base
        for i, part in enumerate(parts):
            if checks is not None and not checks.spend():
                return None
            here = f"{here.rstrip('/')}/{part}"
            kind = inspect_node(handle, here, resolve_links=False, storage_size_max_chunks=0).kind
            last = i == len(parts) - 1
            if kind is not NodeKind.GROUP and not (last and kind is NodeKind.DATASET):
                return None
        return slicer.info(handle, norm)
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error:
        return None


def _pytables_indexes(
    slicer: Slicer, handle: FileHandle, path: str, token: CancelToken
) -> dict[str, tuple[str, int]]:
    """The indexed columns of the PyTables table at ``path``: the children of its sibling
    group ``_i_<name>`` (at most :data:`PYTABLES_INDEX_MAX`) that are groups with
    ``CLASS="INDEX"``, each with its kind (its ``kind`` attribute, else the size of its
    ``indices`` elements) and its ``optlevel``. A missing or unreadable index group gives
    none; a changed or gone file raises."""
    parent, _, name = normalize_path(path).rpartition("/")
    ipath = f"{parent}/_i_{name}"
    out: dict[str, tuple[str, int]] = {}
    iinfo = _local_node(slicer, handle, ipath)
    if iinfo is None or not iinfo.is_group:
        return out
    try:
        entries = child_entries(handle, ipath, 0, PYTABLES_INDEX_MAX)
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error:
        return out
    for cname, code in zip(entries.names, entries.kinds, strict=True):
        if code != ENTRY_GROUP:
            continue
        token.check()
        cpath = f"{ipath}/{cname}"
        try:
            values, _ = convention_attrs(handle, cpath, _INDEX_ATTRS.__contains__)
            if _attr_text(values.get("CLASS")) != "INDEX":
                continue
            optlevel = _int_attr(values.get("optlevel"))
            itemsize: int | None = None
            if "kind" not in values:
                indices = _local_node(slicer, handle, f"{cpath}/indices")
                dti = indices.dtype_info if indices is not None else None
                itemsize = dti.size if dti is not None else None
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error:
            log.debug("the PyTables index %s cannot be read", cpath, exc_info=True)
            continue
        kind = pytables_index_kind(itemsize, values.get("kind"))
        out[cname] = (kind, optlevel if optlevel is not None else -1)
    return out


def _pytables(
    slicer: Slicer,
    handle: FileHandle,
    info: NodeInfo,
    fixed: Mapping[str, object],
    token: CancelToken,
) -> tuple[int, tuple[str, ...], dict[str, str]] | None:
    """``(rows, indexed columns, notes by member)`` of a PyTables table (fixed
    ``CLASS="TABLE"`` on a compound; 3.6.5): its ``FIELD_n_NAME`` / ``FIELD_n_FILL`` (fixed
    size, ``n`` below its number of members) and its indexes. ``None`` for anything else."""
    dti = info.dtype_info
    if _attr_text(fixed.get("CLASS")) != "TABLE" or not _is_record(dti) or dti is None:
        return None
    token.check()
    members = len(dti.fields)

    def wanted(name: str) -> bool:
        match = _FIELD_ATTR_RE.fullmatch(name)
        return match is not None and int(match.group(1)) < members

    try:
        values, _ = convention_attrs(handle, info.path, wanted)
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error:
        values = {}
    fields: dict[int, tuple[str, object]] = {}
    for n in range(members):
        name = _attr_text(values.get(f"FIELD_{n}_NAME"))
        if name is None:
            continue
        fields[n] = (name, values.get(f"FIELD_{n}_FILL"))
    indexed = _pytables_indexes(slicer, handle, info.path, token)
    rows = info.shape[0] if info.shape else 0
    return rows, tuple(sorted(indexed)), pytables_notes(fields, indexed)


# ---------------------------------------------------------------------------------- coordinates
def _time_like_filter(info: NodeInfo) -> Callable[[str], bool]:
    """The convention names of a coordinate's column spec and the attributes that tell
    whether it is time-like (``axis``, ``standard_name``, ``units``)."""
    conventions = _convention_filter(info)

    def wanted(name: str) -> bool:
        return name in _TIME_LIKE_ATTRS or conventions(name)

    return wanted


def _coordinate_paths(var_path: str, name: str) -> list[tuple[str, str]]:
    """Where the coordinate ``name`` of the variable at ``var_path`` may be, as ``(path, the
    group it is looked up from)``: an absolute name from ``/``, else in the variable's group
    and its ancestors up to ``/`` (CF and netCDF-4 scoping), nearest first, at most
    :data:`_COORDINATE_LEVELS` groups."""
    if not name or "\x00" in name:
        return []
    if name.startswith("/"):
        return [(normalize_path(name), "/")]
    group = posixpath.dirname(normalize_path(var_path)) or "/"
    out: list[tuple[str, str]] = []
    while len(out) < _COORDINATE_LEVELS:
        out.append((normalize_path(f"{group}/{name}"), group))
        if group == "/":
            break
        group = posixpath.dirname(group) or "/"
    return out


def _resolve_coordinate(
    slicer: Slicer, handle: FileHandle, var_path: str, name: str, checks: _Checks
) -> NodeInfo | None:
    """The first dataset ``name`` names from the variable's group upwards, reached through
    hard links only (the variable's own ancestors were reached when it was opened), within the
    lookup's ``checks`` (``None`` once they run out)."""
    for candidate, base in _coordinate_paths(var_path, name):
        checks.token.check()
        if checks.left <= 0:
            return None
        cinfo = _local_node(slicer, handle, candidate, trusted=base, checks=checks)
        if cinfo is not None and cinfo.is_dataset and cinfo.dtype_info is not None:
            return cinfo
    return None


def _auxiliary_scale(  # noqa: PLR0917 (the open's state)
    slicer: Slicer,
    handle: FileHandle,
    info: NodeInfo,
    scales: Sequence[ScaleSpec],
    names: Sequence[str],
    attrs: list[tuple[str, str, object]],
    pending: list[tuple[str, tuple[str, ...]]],
    token: CancelToken,
) -> ScaleSpec | None:
    """The CF auxiliary coordinate that labels the rows of a 1-D or 2-D variable (3.6.5):
    only when its row dimension (dim 0 of a 1-D one, the grid's default row dimension of a
    2-D one) has no non-phantom dimension scale; the first time-like 1-D coordinate of that
    length among ``names`` (``adapters.choose_row_coordinate`` on their fixed-length ``axis``,
    ``standard_name`` and ``units``), else the first such one. Its fixed conventions are
    appended to ``attrs``, its variable-length ones to ``pending``."""
    shape = info.shape
    if shape is None or len(shape) not in (1, 2):
        return None
    row_dim = SliceSpec.default(shape, compound=_is_record(info.dtype_info)).row_dim
    if row_dim < 0:
        return None
    if any(s.dim == row_dim and not s.phantom for s in scales):
        return None
    length = shape[row_dim]
    candidates: list[tuple[str, NodeInfo, dict[str, object], frozenset[str]]] = []
    checks = _Checks(token)  # one bound for every name (review finding 2)
    for name in names:
        cinfo = _resolve_coordinate(slicer, handle, info.path, name, checks)
        if cinfo is None or cinfo.shape != (length,) or cinfo.path == info.path:
            continue
        try:
            fixed, vlen = convention_attrs(handle, cinfo.path, _time_like_filter(cinfo))
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error:
            fixed, vlen = {}, frozenset()
        candidates.append((name, cinfo, fixed, vlen))
    chosen = choose_row_coordinate([(name, fixed) for name, _, fixed, _ in candidates])
    if chosen is None:
        return None
    name, cinfo, fixed, vlen = candidates[chosen]
    attrs.extend((cinfo.path, k, v) for k, v in fixed.items())
    if vlen:
        pending.append((cinfo.path, tuple(sorted(vlen))))
    column = column_specs(cinfo, fixed, {}, pending=vlen)[0]
    line = _AUXILIARY_LINE.format(name=display_text(name))
    column = dataclasses.replace(column, tooltip=f"{line}\n{column.tooltip}")
    return ScaleSpec(row_dim, cinfo.path, name, length, False, column, auxiliary=True)


def job_grid_row_labels(
    ctx: IoContext,
    token: CancelToken,
    *,
    view: ViewKey,
    gen: int,
    file_id: int,
    path: str,
    coordinates: str,
) -> RowLabels:
    """The row labels a variable-length CF ``coordinates`` gives the dataset at ``path`` once
    the worker read it (contract 4.2.7, 3.6.5): every listed name, and the auxiliary
    coordinate's row scale when no dimension scale labels the rows (``scale`` ``None``
    otherwise, or when none resolves). A table target has none."""
    names = coordinate_names(coordinates)
    if split_target(path) is not None or not names:
        return RowLabels(view, gen, path, None, names)
    handle = ctx.handle(file_id)
    slicer = ctx.slicer
    info = slicer.info(handle, path)
    if not info.is_dataset or info.dtype_info is None:
        return RowLabels(view, gen, path, None, names)
    token.check()
    attrs: list[tuple[str, str, object]] = []
    pending: list[tuple[str, tuple[str, ...]]] = []
    scales = _scales(slicer, handle, info, attrs=attrs, pending=pending, token=token)
    scale = _auxiliary_scale(slicer, handle, info, scales, names, attrs, pending, token)
    return RowLabels(view, gen, path, scale, names)


def _file_id_of(ctx: IoContext, handle: FileHandle) -> int:
    """The id under which ``ctx`` holds ``handle``."""
    for file_id in ctx.file_ids():
        if ctx.handle(file_id) is handle:
            return file_id
    raise TinyH5Error(
        "This file is no longer open.", detail="the handle is not held by the I/O thread"
    )


def job_grid_open(
    ctx: IoContext, token: CancelToken, *, view: ViewKey, gen: int, file_id: int, path: str
) -> GridOpened:
    """Everything the grid needs before its first tile (contract 4.2.7); see the module
    docstring. A path that is not a dataset (or a link that reaches none) raises
    :class:`ObjectNotFoundError`."""
    handle = ctx.handle(file_id)
    described = describe_columns(ctx, handle, path, token)
    info = described.info
    spec = SliceSpec.default(info.shape or (), compound=_is_record(info.dtype_info))
    geometry = _geometry(ctx, handle, info, spec, token)
    columns = described.columns
    scale_specs = described.scales
    nbytes = measure_graph_bytes((columns, scale_specs))
    extras = (described.table, described.table_labels, described.adapter)
    if any(extras):  # what a table target or an adapter adds (5b)
        nbytes += measure_graph_bytes(extras)
    return GridOpened(
        view=view,
        gen=gen,
        file_id=file_id,
        path=path,
        info=info,
        spec=spec,
        geometry=geometry,
        columns=columns,
        scales=scale_specs,
        attrs=described.attrs,
        root_attrs=described.root_attrs,
        pending=described.pending,
        nbytes=nbytes,
        table=described.table,
        table_labels=described.table_labels,
        adapter=described.adapter,
    )


def _scales(
    slicer: Slicer,
    handle: FileHandle,
    info: NodeInfo,
    *,
    attrs: list[tuple[str, str, object]],
    pending: list[tuple[str, tuple[str, ...]]],
    token: CancelToken,
) -> list[ScaleSpec]:
    """The single attached 1-D scale of each dimension whose path the bounded lookup of
    ``nodeinfo`` found and whose length is the dimension's [UX29]; their fixed conventions are
    appended to ``attrs`` and their variable-length ones to ``pending``."""
    out: list[ScaleSpec] = []
    shape = info.shape
    if shape is None:
        return out
    for d, refs in enumerate(info.dim_scales):
        if d >= len(shape) or len(refs) != 1:
            continue
        ref = refs[0]
        scale_path = ref.path
        if scale_path is None:  # the bounded lookup found no link: it labels nothing (4.1.4)
            continue
        token.check()
        try:
            sinfo = slicer.info(handle, scale_path)
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error:
            log.debug("the scale %s of %s cannot be described", scale_path, info.path)
            continue
        if not sinfo.is_dataset or sinfo.dtype_info is None or sinfo.shape != (shape[d],):
            continue
        phantom = ref.name.startswith(PHANTOM_SCALE_PREFIX)
        column: ColumnSpec | None = None
        if not phantom:
            fixed, vlen = _conventions_of(handle, sinfo)
            attrs.extend((sinfo.path, k, v) for k, v in fixed.items())
            if vlen:
                pending.append((sinfo.path, tuple(sorted(vlen))))
            column = column_specs(sinfo, fixed, {}, pending=vlen)[0]
        name = sinfo.name if phantom else ref.name
        out.append(ScaleSpec(d, sinfo.path, name, shape[d], phantom, column))
    return out


def _geometry(
    ctx: IoContext, handle: FileHandle, info: NodeInfo, spec: SliceSpec, token: CancelToken
) -> TileGeometry:
    """``TileGeometry.for_dataset`` with the two numbers only the file knows: whether the chunk
    cache bypasses the dataset's chunks, and the Slicer's object-size estimate (3.4)."""
    limit = ctx.budget.limit("block_cache")
    first = TileGeometry.for_dataset(
        info, spec, block_cache_limit=limit, elem_bytes=0, cache_bypass=False
    )
    bypass = False
    target = split_target(info.path) is not None  # a table's sources keep their own caches
    if not target and info.layout is Layout.CHUNKED and not info.is_empty and info.size > 0:
        try:
            rdcc = handle.rdcc_for(info.path)
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error:
            rdcc = None
        bypass = rdcc is not None and rdcc.bypass
    estimate = 0
    if _holds_objects(info.dtype_info) and info.size > 0:
        token.check()
        estimate = _estimate(ctx.slicer, handle, info, spec, first)
    if estimate == 0 and not bypass:
        return first
    return TileGeometry.for_dataset(
        info, spec, block_cache_limit=limit, elem_bytes=estimate, cache_bypass=bypass
    )


def _estimate(
    slicer: Slicer, handle: FileHandle, info: NodeInfo, spec: SliceSpec, geometry: TileGeometry
) -> int:
    """The Slicer's variable-length bytes per element of group 0, seeded by one read of
    :data:`SEED_ROWS` rows (sliders at 0, the first column tile) when there is none. The seed's
    values are released at once; a refused seed still leaves the estimate (the Slicer probes
    before it prices the read again)."""
    fields = geometry.group_fields[0] if geometry.group_fields else None
    estimate = slicer.vlen_estimate(handle, info.path, fields)
    if estimate is None:
        selection: _Selection | None = None
        if spec.row_dim >= 0:
            cols: tuple[int, int] | None = None
            if spec.col_dim is not None and geometry.kind == "matrix":
                cols = (0, min(geometry.tile_cols, spec.shape[spec.col_dim]))
            rows = (0, min(SEED_ROWS, spec.shape[spec.row_dim]))
            selection = _selection(
                spec.shape, spec.row_dim, spec.col_dim, rows=rows, cols=cols, index=spec.index
            )
        request = ReadRequest(
            info.path, selection=selection, fields=fields, block_axis=max(0, spec.row_dim)
        )
        try:
            slicer.read(handle, request).release()
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error:
            log.debug("the seed read of %s was refused", info.path, exc_info=True)
        estimate = slicer.vlen_estimate(handle, info.path, fields)
    return 0 if estimate is None else math.ceil(estimate)


# ---------------------------------------------------------------------------------- tiles
def job_grid_tiles(
    ctx: IoContext, token: CancelToken, *, request: TileRequest
) -> GridTiles | Continue:
    """Read ``request.keys`` in order (:func:`read_tile`); after :data:`GRID_SLICE_MS` the
    tiles read so far are delivered (``GridTiles.final`` False) and the rest continues. A
    tile's own failure is a :class:`TileFailure`; a changed or gone file fails the request."""
    handle = ctx.handle(request.file_id)
    slicer = ctx.slicer
    t0 = time.perf_counter()
    deadline = t0 + GRID_SLICE_MS / 1e3
    keys = request.keys
    tiles: list[GridTile] = []
    failed: list[TileFailure] = []
    done = 0
    try:
        for key in keys:
            token.check()
            try:
                tiles.append(read_tile(slicer, handle, request, key))
            except (FileChangedError, FileGoneError):
                raise
            except TinyH5Error as exc:
                # Built here, inside the except block: nothing of the exception survives it.
                failed.append(
                    TileFailure(
                        key,
                        error_info(
                            exc, file_path=handle.path, object_path=display_path(request.path)
                        ),
                    )
                )
            done += 1
            if done < len(keys) and time.perf_counter() >= deadline:
                break
    except BaseException:
        for tile in tiles:
            tile.release()
        raise
    rest = keys[done:]
    out = GridTiles(
        view=request.view,
        gen=request.gen,
        file_id=request.file_id,
        path=request.path,
        tiles=tuple(tiles),
        failed=tuple(failed),
        final=not rest,
        elapsed_ms=(time.perf_counter() - t0) * 1e3,
    )
    if rest:
        follow = dataclasses.replace(request, keys=rest)
        return Continue(out, functools.partial(job_grid_tiles, request=follow))
    return out


def _source(
    request: TileRequest, key: TileKey
) -> tuple[str, TileGeometry, int, int | None, tuple[int, ...]]:
    """``(path, geometry, row_dim, col_dim, index)`` of the source a key belongs to."""
    if key.source == 0:
        return request.path, request.geometry, key.dims[0], key.dims[1], key.index
    for source, path, geometry in request.sources:
        if source == key.source:
            return path, geometry, 0, None, ()
    raise ObjectNotFoundError(
        request.path, detail=f"the tile request has no scale source {key.source}"
    )


def read_tile(slicer: Slicer, handle: FileHandle, request: TileRequest, key: TileKey) -> GridTile:
    """One tile, read through its read box and post-processed (see the module docstring).
    Raises the read's :class:`TinyH5Error`; nothing stays reserved when it does."""
    path, geometry, row_dim, col_dim, index = _source(request, key)
    info = slicer.info(handle, path)
    dti = info.dtype_info
    kind = geometry.kind
    r0, r1, c0, c1 = geometry.tile_rect(key)
    br0, br1, bc0, bc1 = geometry.read_box(key)
    selection: _Selection | None = None
    if kind != "scalar":
        cols = (bc0, bc1) if kind == "matrix" else None
        selection = _selection(
            info.shape or (), row_dim, col_dim, rows=(br0, br1), cols=cols, index=index
        )
    fields = None
    if kind == "record" and geometry.group_fields is not None:
        fields = geometry.group_fields[key.tc]
    result = slicer.read(
        handle,
        ReadRequest(
            path,
            selection=selection,
            fields=fields,
            block_axis=max(0, row_dim),
            allow_temporary_budget=request.allow_temporary_budget,
        ),
    )
    data = result.array
    lease = result.lease
    try:
        if kind == "matrix" and col_dim is not None and row_dim > col_dim:
            data = data.swapaxes(0, 1)  # grid orientation (a view)
        if kind != "scalar" and (br0, br1, bc0, bc1) != (r0, r1, c0, c1):
            if kind == "matrix":
                view = data[r0 - br0 : r1 - br0, c0 - bc0 : c1 - bc0]
            else:
                view = data[r0 - br0 : r1 - br0]
            cut = np.array(view, order="C", copy=True)
            del view
            cut_lease = slicer.budget.reserve(READ_SCRATCH, measure_object_bytes(cut), force=True)
            lease.release()
            data, lease = cut, cut_lease
        leaf_types: list[DtypeInfo | None] = []
        leaves: tuple[tuple[str, ...], ...] = ()
        if dti is not None and _is_record(dti) and key.source == 0:
            found = _tile_leaves(dti, geometry, key, c1 - c0)
            leaves = tuple(names for names, _ in found)
            leaf_types = [t for _, t in found]
        lengths: dict[int, np.ndarray[Any, Any]] = {}
        refs: dict[int, tuple[RefCell, ...]] = {}
        warnings = list(result.warnings)
        if data.dtype.hasobject:
            for j, values in enumerate(_columns_of(data, kind, leaves)):
                if not values.dtype.hasobject:
                    continue
                ltype = leaf_types[j] if leaves else dti
                if ltype is not None and ltype.hdf5_class == "reference":
                    refs[j] = resolve_refs(handle, values)
                    values[...] = None
                    continue
                if (
                    ltype is not None
                    and ltype.has_refs
                    and _drop_nested_refs(values)
                    and _NESTED_REFS_NOTE not in warnings
                ):
                    warnings.append(_NESTED_REFS_NOTE)
                clipped = _clip(values)
                if clipped is not None:
                    lengths[j] = clipped
        nbytes = measure_object_bytes(data)
        nbytes += sum(int(a.nbytes) for a in lengths.values())
        if refs:
            nbytes += measure_graph_bytes(refs)
        lease.resize(nbytes)
    except BaseException:
        lease.release()
        raise
    return GridTile(
        key=key,
        kind=kind,
        rows=(r0, r1),
        cols=(c0, c1),
        data=data,
        leaves=leaves,
        lengths=lengths,
        refs=refs,
        nbytes=nbytes,
        lease=lease,
        cache_hits=result.cache_hits,
        fill_blocks=result.fill_blocks,
        plan_blocks=result.plan_blocks,
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------------- cells
def cell_text(
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    index: tuple[int, ...],
    *,
    member: str | None,
    leaf: tuple[str, ...],
    use_cache: bool,
    allow_temporary_budget: int = 0,
) -> str:
    """The text of one cell's full value: the element at ``index`` (one int per dimension,
    ``()`` for a scalar) read by ``slicer`` (only ``member`` of a compound), its leaf ``leaf``
    (the member path from the top level, ``ColumnSpec.member_path``), written by
    ``describe.format_value`` with the leaf's type and ``max_chars=ATTR_TEXT_MAX``. Thread: I/O
    (or the worker with its own Slicer)."""
    info = slicer.info(handle, path)
    dti = info.dtype_info
    if dti is None or not info.is_dataset:
        raise ObjectNotFoundError(path, detail="not a dataset")
    names = tuple(leaf)
    if member and (not names or names[0] != member):
        names = (member, *names)
    leaf_type = _member_type(dti, names)
    request = ReadRequest(
        path,
        selection=tuple(index) if index else None,
        fields=(member,) if member else None,
        use_cache=use_cache,
        allow_temporary_budget=allow_temporary_budget,
    )
    with slicer.read(handle, request) as result:
        value: Any = result.array
        for name in names:
            value = value[name]
        if isinstance(value, np.ndarray) and value.ndim == 0:
            value = value[()]
        return format_value(value, leaf_type, max_chars=ATTR_TEXT_MAX)


def job_grid_cell(ctx: IoContext, token: CancelToken, *, request: CellRequest) -> CellValue:
    """The popover text of one cell (values of at most :data:`CELL_TEXT_IO_MAX` stored bytes;
    ``GridService`` routes larger ones to the worker). The text's ``attr_text_nbytes`` stay
    reserved in ``decoded_strings`` (without borrowing; ``force`` with an approved raise) until
    ``CellValue.release``; raises :class:`BudgetExceededError` when they do not fit."""
    handle = ctx.handle(request.file_id)
    token.check()
    text = cell_text(
        ctx.slicer,
        handle,
        request.path,
        request.index,
        member=request.member,
        leaf=request.leaf,
        use_cache=True,
        allow_temporary_budget=request.allow_temporary_budget,
    )
    token.check()
    nbytes = attr_text_nbytes(text)
    lease = ctx.budget.reserve(DECODED_STRINGS, nbytes, force=request.allow_temporary_budget > 0)
    return CellValue(
        view=request.view,
        gen=request.gen,
        file_id=request.file_id,
        path=request.path,
        title=request.title,
        text=text,
        clipped=len(text) > ATTR_TEXT_MAX,
        nbytes=nbytes,
        lease=lease,
    )


# ---------------------------------------------------------------------------------- copy
@dataclass(slots=True)
class CopyState:
    """Where a copy got to (the continuation's state; plain values only). ``row`` counts the
    copied rows done (over the merged row spans), ``parts`` the text built so far (the header
    line, then one block of lines per row chunk), ``chars`` its characters (newlines between
    lines included), ``lease`` the ``decoded_strings`` reservation of ``parts`` (borrowed).
    ``GridService`` creates it, so it can release the lease when it cancels the copy."""

    row: int
    parts: list[str]
    chars: int
    lease: BudgetLease | None


@dataclass(frozen=True, slots=True)
class _CopyPlan:
    spans: tuple[tuple[int, int], ...]  #: merged row spans
    visual: tuple[int, ...]  #: visual column of each copied column
    rows_total: int
    chunk_rows: int


def _copy_plan(request: CopyRequest) -> _CopyPlan:
    spans = merged_spans((r.r0, r.r1) for r in request.ranges)
    col_spans = merged_spans((r.c0, r.c1) for r in request.ranges)
    visual = tuple(v for c0, c1 in col_spans for v in range(c0, c1))
    ncols = len(request.columns)
    rows_total = sum(b - a for a, b in spans)
    cells_ = rows_total * ncols
    if cells_ > COPY_MAX_CELLS:
        exc = BudgetExceededError(cells_, COPY_MAX_CELLS, account=DECODED_STRINGS)
        exc.user_message = copy_refusal(cells_).user_message
        exc.hint = None
        raise exc
    if len(visual) != ncols:
        raise ValueError(
            f"the copy request's ranges span {len(visual):,} visual columns but it carries "
            f"{ncols:,} column specs"
        )
    chunk_rows = max(1, min(TILE_ROWS_1D, _COPY_CHUNK_CELLS // max(1, ncols)))
    return _CopyPlan(spans, visual, rows_total, chunk_rows)


def _rows_at(plan: _CopyPlan, done: int) -> tuple[int, int]:
    """The rows ``[start, stop)`` of the next chunk after ``done`` copied rows (within one
    span)."""
    offset = done
    for a, b in plan.spans:
        n = b - a
        if offset < n:
            start = a + offset
            return start, min(b, start + plan.chunk_rows)
        offset -= n
    raise ValueError(f"row {done:,} is past the {plan.rows_total:,} copied rows")


def job_grid_copy(
    ctx: IoContext, token: CancelToken, *, request: CopyRequest, state: CopyState | None = None
) -> CopyText | Continue:
    """The TSV of ``request`` (contract 7 #4): the merged row spans × the merged visual column
    spans of its ranges, a cell no range selects an empty field, canonical full-precision texts
    (``cells.copy_texts``), fields joined with TAB and rows with LF; with headers a first line
    of names and a first column of row numbers (or row-scale values). Values are read in row
    chunks of at most :data:`~tinyh5.services.gridgeom.TILE_ROWS_1D` rows and 65,536 cells
    (BlockCache hits for what the grid showed); every :data:`GRID_SLICE_MS` a
    :class:`CopyProgress` is delivered and the copy continues with ``state``. The text grows
    ``state.lease`` (``decoded_strings``, borrowed) by ``sys.getsizeof`` of each part; the final
    :class:`CopyText` holds it.

    Refused at once (``BudgetExceededError``, "This selection has … cells") above
    :data:`COPY_MAX_CELLS` copied cells; a :class:`TinyH5Error` above
    :data:`COPY_TEXT_MAX_CHARS` characters; ``BudgetExceededError`` when the text does not fit.
    On any failure or cancellation the lease is released and the parts dropped."""
    if state is None:
        state = CopyState(0, [], 0, None)
    if state.lease is None:
        state.lease = ctx.budget.reserve(DECODED_STRINGS, 0)
    lease = state.lease
    try:
        plan = _copy_plan(request)
        handle = ctx.handle(request.file_id)
        fresh = state.row == 0 and not state.parts
        if fresh and request.headers:
            head = [cells.tsv_field(request.row_label or "row")]
            head += [cells.tsv_field(t) for t in request.header_texts]
            _add_part(ctx, state, lease, [_join("\t", head)], force=request.allowance > 0)
        deadline = time.perf_counter() + GRID_SLICE_MS / 1e3
        paths = dict(request.paths)
        while state.row < plan.rows_total:
            token.check()
            start, stop = _rows_at(plan, state.row)
            lines = _copy_chunk(
                ctx, handle, request, plan=plan, paths=paths, start=start, stop=stop
            )
            _add_part(ctx, state, lease, lines, force=request.allowance > 0)
            state.row += stop - start
            if state.row < plan.rows_total and time.perf_counter() >= deadline:
                progress = CopyProgress(request.view, state.row, plan.rows_total)
                follow = functools.partial(job_grid_copy, request=request, state=state)
                return Continue(progress, follow)
        token.check()
        text = _join("\n", state.parts)
        state.parts.clear()
    except BaseException:
        state.parts.clear()
        lease.release()
        raise
    return CopyText(
        view=request.view,
        text=text,
        rows=plan.rows_total,
        cols=len(request.columns),
        nbytes=lease.nbytes,
        lease=lease,
    )


def _add_part(
    ctx: IoContext, state: CopyState, lease: BudgetLease, lines: list[str], *, force: bool = False
) -> None:
    """Append ``lines`` as one part: the character count (newlines between lines included)
    checked against :data:`COPY_TEXT_MAX_CHARS`, the lease grown (borrowed; ``force`` past the
    total when the copy carries an approved raise, as ``job_grid_cell`` with an allowance) by
    the part's ``sys.getsizeof``. A lease its owner released (``GridService.cancel_copy``
    releases it at once, on the UI thread) ends the copy as cancelled."""
    if not lines:
        return
    if lease.released:
        raise Cancelled
    chars = state.chars + sum(len(line) for line in lines) + len(lines) - 1
    if state.parts:
        chars += 1
    if chars > COPY_TEXT_MAX_CHARS:
        raise TinyH5Error(TOO_MANY_CHARS)
    part = _join("\n", lines)
    size = sys.getsizeof(part)
    try:
        grown = lease.grow(size, borrow=True, force=force)
    except ValueError:  # released meanwhile by its owner
        raise Cancelled from None
    if not grown:
        raise BudgetExceededError(
            size, ctx.budget.available(DECODED_STRINGS, borrow=True), account=DECODED_STRINGS
        )
    state.parts.append(part)
    state.chars = chars


def _copy_chunk(
    ctx: IoContext,
    handle: FileHandle,
    request: CopyRequest,
    *,
    plan: _CopyPlan,
    paths: dict[int, str],
    start: int,
    stop: int,
) -> list[str]:
    """The TSV lines of rows ``[start, stop)``."""
    texts = _copy_columns(ctx, handle, request, paths=paths, start=start, stop=stop)
    labels = None
    if request.headers:
        labels = row_label_texts(
            ctx.slicer,
            handle,
            request.path,
            request.selection.spec,
            request.row_label,
            start,
            stop,
        )
    ranges = request.ranges
    visual = plan.visual
    single = len(ranges) == 1
    lines: list[str] = []
    for i, r in enumerate(range(start, stop)):
        fields: list[str] = [] if labels is None else [cells.tsv_field(labels[i])]
        if single:
            fields.extend(cells.tsv_field(column[i]) for column in texts)
        else:
            active = [rng for rng in ranges if rng.r0 <= r < rng.r1]
            fields.extend(
                cells.tsv_field(column[i]) if _selected(active, visual[k]) else ""
                for k, column in enumerate(texts)
            )
        lines.append(_join("\t", fields))
    return lines


def _selected(active: Sequence[CellRange], v: int) -> bool:
    return any(rng.c0 <= v < rng.c1 for rng in active)


def _copy_columns(
    ctx: IoContext,
    handle: FileHandle,
    request: CopyRequest,
    *,
    paths: dict[int, str],
    start: int,
    stop: int,
) -> list[list[str]]:
    """Canonical texts of every copied column for rows ``[start, stop)``; the values are held
    (``read_scratch``) until they are formatted. Every ``copy_texts`` call is preceded by
    ``time.sleep(FORMAT_PAUSE_S)`` (rule 0.16): each call paces its own slices from zero, so the
    pause keeps the last slice of one call (of this chunk or the previous one) apart from the
    first of the next.

    Consecutive columns of a matrix that share one ``ColumnSpec`` and precision are formatted
    by one ``copy_texts`` call over their values (column by column), then split per column: one
    call (and one pause) per column made a copy of 1 row × 100,000 columns ("Copy First
    100,000 Columns") a single 32 s I/O task (0.32 ms per column, W3-B)."""
    leases: list[BudgetLease] = []
    try:
        groups = copy_column_values(
            ctx.slicer,
            handle,
            request,
            request.selection.spec,
            start=start,
            stop=stop,
            allowance=request.allowance,
            leases=leases,
        )
        out: list[list[str]] = []
        columns = request.columns
        k = 0  # copied column of the group's first
        for count, data, block in groups:
            j = 0
            while j < count:
                column = columns[k + j]
                precision = _copy_precision(request, k + j)
                end = j + 1
                if block:
                    while (
                        end < count
                        and columns[k + end] is column
                        and _copy_precision(request, k + end) == precision
                    ):
                        end += 1
                    part = data[:, j:end]
                    # column by column: (columns × rows, *sub) in one contiguous array
                    values = np.ascontiguousarray(part.swapaxes(0, 1)).reshape(
                        (-1, *part.shape[2:])
                    )
                else:
                    values = data
                time.sleep(FORMAT_PAUSE_S)
                refs: tuple[RefCell, ...] | None = None
                if column.kind in ("object_ref", "region_ref"):
                    refs = resolve_refs(handle, values)
                texts = cells.copy_texts(
                    values, column, refs=refs, paths=paths, precision=precision
                )
                if end - j == 1:
                    out.append(texts)
                else:
                    rows = data.shape[0]
                    out.extend(texts[i * rows : (i + 1) * rows] for i in range(end - j))
                j = end
            k += count
        return out
    finally:
        for lease in leases:
            lease.release()


def _copy_precision(request: CopyRequest, k: int) -> str | None:
    return request.precisions[k] if k < len(request.precisions) else None


def _leaf(data: np.ndarray[Any, Any], names: Sequence[str]) -> np.ndarray[Any, Any]:
    out = data
    for name in names:
        out = out[name]
    return out


class CopyLike(Protocol):
    """What :func:`copy_column_values` reads (M5a contract 4.2.7): the dataset's path, one
    :class:`~tinyh5.services.colspec.ColumnSpec` per copied column in copy order, and each
    column's logical index (matrices: the column along the grid's column dimension; records:
    its leaf). :class:`~tinyh5.services.grid_types.CopyRequest` has these; the worker's export
    builds one per column group, so at most one group's columns are materialised there."""

    @property
    def path(self) -> str: ...

    @property
    def columns(self) -> tuple[ColumnSpec, ...]: ...

    @property
    def column_index(self) -> tuple[int, ...]: ...


def copy_column_values(
    slicer: Slicer,
    handle: FileHandle,
    request: CopyLike,
    spec: SliceSpec,
    *,
    start: int,
    stop: int,
    allowance: int,
    leases: list[BudgetLease],
    use_cache: bool = True,
) -> list[tuple[int, np.ndarray[Any, Any], bool]]:
    """The values of ``request``'s columns for grid rows ``[start, stop)`` of the slice
    ``spec``, in copy order, as groups ``(columns, values, block)``: one column's values
    (``block`` False), or a matrix's run of consecutive logical columns as one
    ``(rows, columns, *sub)`` array (``block`` True; one read per run). Records read only the
    top-level members holding the requested leaves, in one read; a scalar reads its one value.
    The leases of the reads (``read_scratch``) are appended to ``leases``; the caller releases
    them once the values are formatted. ``allowance`` is an approved temporary raise for the
    reads; ``use_cache`` False reads around the BlockCache (the worker's export: nothing it
    reads is kept, M5a 3.6 #3). Raises the reads' :class:`TinyH5Error`. Thread: I/O or worker
    (``slicer`` is that thread's own)."""
    info = slicer.info(handle, request.path)
    record = _is_record(info.dtype_info)
    columns = request.columns

    def read(cols: tuple[int, int] | None, fields: tuple[str, ...] | None) -> Any:
        selection: _Selection | None = None
        if spec.row_dim >= 0:
            selection = _selection(
                spec.shape,
                spec.row_dim,
                spec.col_dim,
                rows=(start, stop),
                cols=cols,
                index=spec.index,
            )
        result = slicer.read(
            handle,
            ReadRequest(
                request.path,
                selection=selection,
                fields=fields,
                block_axis=max(0, spec.row_dim),
                allow_temporary_budget=allowance,
                use_cache=use_cache,
            ),
        )
        leases.append(result.lease)
        return result.array

    if spec.row_dim < 0:  # a scalar
        data = read(None, None)[np.newaxis]
        if record:
            return [(1, _leaf(data, c.member_path), False) for c in columns]
        return [(1, data, False) for _ in columns]
    if record:
        members = tuple(dict.fromkeys(c.member for c in columns if c.member))
        block = read(None, members or None)
        return [(1, _leaf(block, c.member_path), False) for c in columns]
    if spec.col_dim is None:
        block = read(None, None)
        return [(1, block, False) for _ in columns]
    out: list[tuple[int, np.ndarray[Any, Any], bool]] = []
    logical = request.column_index
    k = 0
    while k < len(logical):  # one read per run of consecutive logical columns
        end = k + 1
        while end < len(logical) and logical[end] == logical[end - 1] + 1:
            end += 1
        block = read((logical[k], logical[end - 1] + 1), None)
        if spec.transposed:
            block = block.swapaxes(0, 1)
        out.append((end - k, block, True))
        k = end
    return out


def _scale_of(
    slicer: Slicer, handle: FileHandle, info: NodeInfo, dim: int, length: int
) -> tuple[NodeInfo, str] | None:
    """``(snapshot, attached name)`` of the one 1-D scale of dimension ``dim`` whose path the
    bounded lookup found and whose length is ``length`` (the rule of :func:`_scales`), or
    ``None``; a scale that cannot be described is ``None`` too (the file changing or going
    raises)."""
    scales = info.dim_scales[dim] if 0 <= dim < len(info.dim_scales) else ()
    if len(scales) != 1 or scales[0].path is None:
        return None
    try:
        sinfo = slicer.info(handle, scales[0].path)
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error:
        return None
    if not sinfo.is_dataset or sinfo.dtype_info is None or sinfo.shape != (length,):
        return None
    return sinfo, scales[0].name


def _scale_texts(
    slicer: Slicer,
    handle: FileHandle,
    sinfo: NodeInfo,
    column: ColumnSpec,
    selection: slice,
    *,
    pace: bool,
    one_by_one: bool = False,
) -> list[str] | None:
    """Canonical texts of the scale values ``selection`` selects (``None`` when the read is
    refused or fails; the file changing or going raises). ``one_by_one`` formats each value
    alone, as the grid's Copy with Headers formats a header cell (time texts take their
    precision from the values formatted together)."""
    try:
        result = slicer.read(handle, ReadRequest(sinfo.path, selection=(selection,)))
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error:
        return None
    with result:
        values = result.array
        refs = None
        if column.kind in ("object_ref", "region_ref"):
            refs = resolve_refs(handle, values)
        if pace:
            time.sleep(FORMAT_PAUSE_S)  # rule 0.16, as before every copy_texts call
        if not one_by_one:
            return cells.copy_texts(values, column, refs=refs, pace=pace)
        out: list[str] = []
        for i in range(int(values.shape[0])):
            if pace and i and i % FORMAT_SLICE == 0:
                time.sleep(FORMAT_PAUSE_S)
            one = None if refs is None else refs[i : i + 1]
            out.extend(cells.copy_texts(values[i : i + 1], column, refs=one, pace=False))
        return out


def row_label_texts(  # noqa: PLR0917  (contract 4.2.7's signature)
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    spec: SliceSpec,
    row_label: str | None,
    start: int,
    stop: int,
    *,
    pace: bool = True,
) -> list[str]:
    """The first column of Copy with Headers for grid rows ``[start, stop)``: the canonical
    values of the row dimension's scale when it has one (``row_label`` names it), else the row
    numbers (``row_label`` ``None`` or ``"row"``, a scalar, or a scale that cannot be read).
    ``pace`` False skips the rule-0.16 pauses (the worker's export). Thread: I/O or worker."""
    numbers = list(map(str, range(start, stop)))
    if row_label in (None, "row") or spec.row_dim < 0:
        return numbers
    target = split_target(path)
    if target is not None:  # a table's index, rendered as its plan types it (3.6.4)
        if target[1] != "table":
            return numbers
        indexed = _table_index(slicer, handle, slicer.table_plan(handle, target[0]))
        if indexed is None:
            return numbers
        iinfo, ispec = indexed
        texts = _scale_texts(slicer, handle, iinfo, ispec, slice(start, stop), pace=pace)
        return numbers if texts is None else texts
    info = slicer.info(handle, path)
    found = _scale_of(slicer, handle, info, spec.row_dim, spec.shape[spec.row_dim])
    if found is None:
        return numbers
    sinfo, _ = found
    column = column_specs(sinfo, {}, {})[0]
    texts = _scale_texts(slicer, handle, sinfo, column, slice(start, stop), pace=pace)
    return numbers if texts is None else texts


def column_header_texts(
    slicer: Slicer,
    handle: FileHandle,
    path: str,
    spec: SliceSpec,
    logicals: Sequence[int],
    *,
    pace: bool = True,
) -> list[str]:
    """A matrix's header texts for the logical columns ``logicals`` (in that order): the
    canonical texts of the column dimension's scale, rendered with the scale's own column spec
    and fixed-size conventions exactly as the grid's Copy with Headers renders a header cell of
    a loaded column-scale tile (one value at a time for time scales, whose texts take their
    precision from the values formatted together: about 26 µs per CF time, so callers keep
    their batches small), else ``str(logical)`` for every column (no column dimension, no
    single attached scale of the right length, a phantom scale, or a scale read that is
    refused). Consecutive logical columns are read as one range; a sparse set as runs, or as
    their bounding range when that is at most twice as long. ``pace`` False skips the
    rule-0.16 pauses (the worker's export). Thread: I/O or worker."""
    wanted = [operator.index(i) for i in logicals]
    numbers = [str(i) for i in wanted]
    if not wanted or spec.col_dim is None:
        return numbers
    info = slicer.info(handle, path)
    found = _scale_of(slicer, handle, info, spec.col_dim, spec.shape[spec.col_dim])
    if found is None:
        return numbers
    sinfo, name = found
    if name.startswith(PHANTOM_SCALE_PREFIX):
        return numbers
    fixed, vlen = _conventions_of(handle, sinfo)
    column = column_specs(sinfo, fixed, {}, pending=vlen)[0]
    alone = column.kind in TIME_KINDS
    lo, hi = min(wanted), max(wanted) + 1
    # one read of the bounding range when it is short (time scales format each value read)
    span = 2 * len(wanted) if alone else max(2 * len(wanted), _HEADER_SPAN_MIN)
    if hi - lo <= span:
        texts = _scale_texts(
            slicer, handle, sinfo, column, slice(lo, hi), pace=pace, one_by_one=alone
        )
        if texts is None:
            return numbers
        return [texts[i - lo] for i in wanted]
    out: list[str] = []
    k = 0
    while k < len(wanted):  # one read per run of consecutive logical columns
        end = k + 1
        while end < len(wanted) and wanted[end] == wanted[end - 1] + 1:
            end += 1
        texts = _scale_texts(
            slicer,
            handle,
            sinfo,
            column,
            slice(wanted[k], wanted[end - 1] + 1),
            pace=pace,
            one_by_one=alone,
        )
        if texts is None:
            return numbers
        out.extend(texts)
        k = end
    return out


# ---------------------------------------------------------------------------------- caches
def job_grid_end_raise(ctx: IoContext, token: CancelToken, *, file_id: int, path: str) -> None:
    """Drop the raised one-chunk chunk cache held for the dataset at ``path`` (Stop Raise, a
    new selection, slice or dimensions, the view closing; contract 4.1.3 #7). Nothing for a
    file that is no longer open."""
    del token
    if file_id in ctx.file_ids():
        ctx.handle(file_id).release_raised_cache(path)


def job_grid_clear_caches(ctx: IoContext, token: CancelToken, *, file_id: int) -> None:
    """Forget the file's cached blocks and metadata (``Slicer.invalidate``) and close its pooled
    datasets with their chunk caches, so the next read is uncached (tests and ``measure_m3``
    only, never the UI)."""
    del token
    handle = ctx.handle(file_id)
    ctx.slicer.invalidate(handle)
    handle.pool.close_all()

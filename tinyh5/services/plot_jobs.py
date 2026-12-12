"""Jobs of the plot on the interactive I/O thread (Qt-free; Milestone 4 contract 4.2.4).

``PlotService`` submits these to the ``IoService`` as ``functools.partial(job, **plain)``; each
runs on the I/O thread as ``job(ctx, token)`` and returns plain records of ``plot_types`` (rule
21: no h5py object, file handle or exception leaves this thread). Every value is read through
the I/O context's one :class:`~tinyh5.core.slicer.Slicer` (``IoContext.slicer``, shared with the
grid); cache files through ``IoContext.pyramid_reader`` with positioned reads.

* :func:`job_plot_open`: per distinct dataset (one ``Continue`` each) the column specs and scales
  of ``grid_jobs.describe_columns``, the fill runs, the reason a column cannot be plotted (the
  texts of 4.6), the decode estimate, a time axis's origin (its first finite value, from at most
  :data:`ORIGIN_ROWS` rows) and, with a disk cache, the cache lookup; then the flow of 3.3 for
  the whole request, the cache decisions of 3.9 for a worker scan, and the UI levels of flows A
  (read from the cache files, one ``Continue`` per column) and B (arithmetic). One
  :class:`~tinyh5.services.plot_types.PlotOpened`.
* :func:`job_plot_coarse` (flow D's preview, 3.4): ``plot_scan.plan_coarse`` /
  ``coarse_step``; one ``CoarsePart`` per span and read group (the constant spans of fill runs
  batched within one slice), a ``CoarseDone`` at the box (``request.box_ms`` of wall time) or
  at the end.
* :func:`job_plot_scan` (flow C): ``plot_scan.plan_scan`` / ``scan_step``; ``Continue`` with a
  ``ScanPartial`` after :data:`PLOT_SLICE_MS`, only between segments; the ``ScanResult``.
* :func:`job_plot_view` (3.6 #6): raw M4 on the view's ``PixelGrid`` when the range decodes at
  most :data:`RAW_VIEW_IO_MAX_BYTES` over every ref and spans at most ``RAW_M4_MAX_POINTS``
  rows; else the cache files' levels finer than the UI's, a level per bucket, with the rows of
  buckets narrower than the finest level (``Served.unresolved``, Log X) read raw; else
  ``served=False``. A missing or invalid cache file gives ``served=False`` with its path in
  ``dropped_paths`` (its entry is deleted).
* :func:`job_plot_points` (scatter), :func:`job_plot_value` (one row's stored values),
  :func:`job_plot_csv` (5.4, rule 16), :func:`job_plot_siblings` [UX4], :func:`job_plot_cache`,
  :func:`job_plot_close`.
* Milestone 5b (contract 4.2.5, 3.5.3): :func:`job_plot_cache` gains ``"evict"``,
  ``"clear_root"`` and ``"drop"``; :func:`job_plot_set_root` moves the cache to another folder;
  :func:`job_cache_dir_check` checks a folder the user chose. A ``ColumnRef`` with an
  ``element`` (an element of a 1-D array member, 4.1.5) is described by
  ``colspec.element_spec`` of its member's spec with the dataset's convention attributes, and
  read as ``[..., element]`` (``plot_scan.ref_values``) by every job here.
* :func:`scan_specs` (Milestone 5a contract 4.2.7, extracted from ``PlotService``): the
  ``ScanSpec`` of each source dataset of a ``PlotOpened``, for the plot's scans and the column
  statistics' (``StatsService``).
* Additions to 4.2.4: :func:`job_plot_specs` rebuilds the column specs once the worker read
  the variable-length conventions (``PlotUpdate.conventions``) and makes the later views use
  them; :func:`job_plot_csv_discard` removes the part file of a cancelled export;
  :func:`job_plot_set_cap` applies ``PlotPort.set_cache_cap``.

**Column descriptions** are kept per I/O context, keyed by the file's identity (``FileKey``:
path, size, mtime, inode, device) and the dataset: what ``describe_columns`` found, the
convention values the worker read, and each time series' origin. A view, points or value
request (no column specs cross with them) uses the same specs and axes as the open that
preceded it; a refreshed or changed file has another key, so nothing stale is reused, and the
descriptions of files the context no longer holds are dropped. At most :data:`_DESCRIBED_MAX`
datasets are kept per context.

**Units.** Line points (``LinePoints``) and scatter points are in linear plot coordinates:
``plot_axes.to_coords`` of each series' own ``AxisSpec`` (rows as float64 for the row index);
the controller applies log axes. Levels, statistics and fill values are aggregation values
(``plot_axes.numeric_block``).

Continuations hold no generator, no h5py object and no reference cycle (rule 42): a scan, view
or preview continuation holds its ``plot_scan`` state (accumulators, offsets and a lease); a
dropped one is freed by reference counting and its lease returned by its finalizer. A failing
or cancelled slice closes its state before the error propagates.

Thread: I/O (every job).
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import functools
import logging
import math
import os
import posixpath
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from tinyh5.core import decimate as dm
from tinyh5.core import stats as st
from tinyh5.core.budget import READ_SCRATCH, BudgetLease
from tinyh5.core.errors import (
    BudgetExceededError,
    FileChangedError,
    FileGoneError,
    ObjectNotFoundError,
    SelectionError,
    TinyH5Error,
)
from tinyh5.core.filehandle import FileHandle, FileKey
from tinyh5.core.nodeinfo import ENTRY_DATASET, NodeInfo, child_entries, normalize_path
from tinyh5.core.pyramidfile import CacheFileError, PyramidReader, layout
from tinyh5.core.slicer import FillRuns, ReadRequest, Slicer
from tinyh5.core.util import MiB, measure_graph_bytes
from tinyh5.services import cells
from tinyh5.services import plot_scan as ps
from tinyh5.services.colspec import ColumnSpec, column_specs, element_spec
from tinyh5.services.grid_jobs import DatasetColumns, describe_columns
from tinyh5.services.grid_types import ScaleSpec
from tinyh5.services.io_context import IoContext
from tinyh5.services.plot_axes import (
    AxisSpec,
    agg_dtype_for,
    axis_for,
    numeric_block,
    plottable,
    time_texts,
    to_coords,
)
from tinyh5.services.plot_cache import (
    CacheDirCheck,
    CacheKey,
    PlotCache,
    check_cache_dir,
    same_folder,
)
from tinyh5.services.plot_types import (
    DENSITY_SNAPSHOT_MS,
    HIST_SNAPSHOT_MS,
    CacheInfo,
    CoarseDone,
    CoarsePart,
    CoarseRequest,
    CoarseSpan,
    ColumnRef,
    CsvRequest,
    ExportDone,
    ExportProgress,
    Flow,
    PlotOpened,
    PlotRequest,
    PointsRequest,
    PointsResult,
    ScanSpec,
    SeriesInfo,
    Siblings,
    SiblingsRequest,
    Sortedness,
    ValueRequest,
    ValueResult,
    ViewRequest,
    ViewResult,
)
from tinyh5.services.requests import CancelToken, Continue, ViewKey

__all__ = [
    "COARSE_BOX_MS",
    "CSV_PART_SUFFIX",
    "IO_SCAN_MAX_BYTES",
    "NULL_TEXT",
    "ONE_VALUE_TEXT",
    "ORIGIN_ROWS",
    "PLOT_SLICE_MS",
    "POINTS_MAX_ROWS",
    "RAW_VIEW_IO_MAX_BYTES",
    "SCALAR_TEXT",
    "SIBLING_LINKS_MAX",
    "WORKER_RAW_MAX_BYTES",
    "folder_key",
    "job_cache_dir_check",
    "job_plot_cache",
    "job_plot_close",
    "job_plot_coarse",
    "job_plot_csv",
    "job_plot_csv_discard",
    "job_plot_open",
    "job_plot_points",
    "job_plot_scan",
    "job_plot_set_cap",
    "job_plot_set_root",
    "job_plot_siblings",
    "job_plot_specs",
    "job_plot_value",
    "job_plot_view",
    "kind_text",
    "length_text",
    "no_fields_text",
    "retarget_spec",
    "scan_specs",
    "vds_missing_text",
    "zero_size_text",
]

log = logging.getLogger(__name__)

PLOT_SLICE_MS: Final = 20.0
COARSE_BOX_MS: Final = 400.0  # [SC5]
IO_SCAN_MAX_BYTES: Final = 48 * MiB  # [SC rec]
RAW_VIEW_IO_MAX_BYTES: Final = 24 * MiB  # all refs of a view together: <= ~60 ms of gzip [SC2]
WORKER_RAW_MAX_BYTES: Final = 256 * MiB  # all refs together: <= ~0.3 s zstd, 0.9 s gzip
SIBLING_LINKS_MAX: Final = 1_000  # [UX4]
#: Rows read to find a time series' origin (its first finite value) before the fill is used.
ORIGIN_ROWS: Final = 1 << 16
#: Rows of one scatter request at most: the largest density threshold the settings allow
#: (``plot/density_threshold`` 10,000,000); the controller asks only below its threshold.
POINTS_MAX_ROWS: Final = 10_000_000
#: The name an export is written under before it is renamed (5.4, 1.1 "Export").
CSV_PART_SUFFIX: Final = ".tinyh5-part"

#: Datasets whose descriptions one I/O context keeps (LRU).
_DESCRIBED_MAX: Final = 64
#: Serving temporaries per byte of cache records read (3.10, [DC12]: 0.8x).
_SERVE_TEMP_FACTOR: Final = 1.8

# The texts of 4.6 a SeriesInfo.reason carries.
NULL_TEXT: Final = "This dataset has a null dataspace: a type and attributes, no values."
SCALAR_TEXT: Final = "This dataset holds a single value. Plots need at least two values."
ONE_VALUE_TEXT: Final = "The plotted series has one value. Plots need at least two values."


def zero_size_text(shape: Sequence[int]) -> str:
    """4.6 "Zero-size": the shape written ``0 × 5``."""
    dims = " × ".join(f"{int(s):,}" for s in shape)
    return f"This dataset has no values (shape {dims})."


def kind_text(kind: str) -> str:
    """4.6 "No numeric values" (``kind``: the word of ``plot_axes.plottable``)."""
    return f"Its values are {kind}. Plots need numbers, booleans, enums or times."


def no_fields_text(n: int) -> str:
    """4.6 "Compound without numeric fields"."""
    return f"None of its {n} fields holds numbers, booleans, enums or times."


def length_text(path: str, m: int, n: int) -> str:
    """4.2.4's message for a series whose length differs from the plot's."""
    return (
        f"'{path}' has {m:,} values; this plot has {n:,} rows. Only datasets of the same "
        "length can be plotted together."
    )


def vds_missing_text(count: int) -> str:
    """The M3 banner text of a virtual dataset with missing sources (``ui.grid.panel``'s,
    which services may not import)."""
    one = count == 1
    return (
        f"{count:,} source file{'' if one else 's'} of this virtual dataset "
        f"{'is' if one else 'are'} missing or cannot be read; "
        f"{'its' if one else 'their'} part shows the fill value."
    )


# ---------------------------------------------------------------------------------- describe
@dataclass(eq=False)
class _Described:
    """One dataset as the plot jobs know it (see the module docstring)."""

    columns: DatasetColumns
    specs: tuple[ColumnSpec, ...]
    values: dict[str, object] = field(default_factory=dict)  # worker conventions (None: failed)
    origins: dict[ColumnRef, int | float | None] = field(default_factory=dict)


type _MemoKey = tuple[FileKey, str]
_MEMOS: weakref.WeakKeyDictionary[IoContext, OrderedDict[_MemoKey, _Described]] = (
    weakref.WeakKeyDictionary()
)


def _memo(ctx: IoContext) -> OrderedDict[_MemoKey, _Described]:
    memo = _MEMOS.get(ctx)
    if memo is None:
        memo = _MEMOS[ctx] = OrderedDict()
    return memo


def _described(
    ctx: IoContext, handle: FileHandle, path: str, token: CancelToken, *, fresh: bool = False
) -> _Described:
    """The description of the dataset ``path`` (memoised per file version; ``fresh`` reads it
    again and forgets the worker's convention values, as an open does)."""
    key = (handle.key, normalize_path(path))
    memo = _memo(ctx)
    live = {ctx.handle(file_id).key for file_id in ctx.file_ids()}
    for stale in [k for k in memo if k[0] not in live]:  # closed or refreshed files
        del memo[stale]
    entry = memo.get(key)
    if entry is not None and not fresh:
        memo.move_to_end(key)
        return entry
    cols = describe_columns(ctx, handle, path, token)
    entry = _Described(cols, cols.columns)
    memo[key] = entry
    memo.move_to_end(key)
    while len(memo) > _DESCRIBED_MAX:
        memo.popitem(last=False)
    return entry


def _attrs_of(entry: _Described) -> dict[str, object]:
    """The dataset's convention attributes as its specs were built: the fixed-size ones the
    I/O thread read and the values the worker read (``None``: it could not)."""
    cols = entry.columns
    path = cols.info.path
    attrs: dict[str, object] = {name: value for p, name, value in cols.attrs if p == path}
    attrs.update(entry.values)
    return attrs


def _rebuild(entry: _Described, values: dict[str, object]) -> None:
    """Merge convention values the worker read (``None``: it could not) and rebuild the
    specs: a column depending on one that failed stays numeric with colspec's tooltip."""
    entry.values.update(values)
    cols = entry.columns
    path = cols.info.path
    attrs = _attrs_of(entry)
    pending = frozenset(
        name for p, names in cols.pending if p == path for name in names
    ) - frozenset(entry.values)
    entry.specs = column_specs(cols.info, attrs, dict(cols.root_attrs), pending=pending)
    entry.origins.clear()


def _spec_of(
    specs: Sequence[ColumnSpec], ref: ColumnRef, attrs: Mapping[str, object] | None = None
) -> tuple[ColumnSpec, str | None]:
    """The spec of ``ref``'s member, with a 4.6 reason for a compound without numeric fields;
    an unknown member raises :class:`ObjectNotFoundError`. An element ref (5b) gets
    ``colspec.element_spec`` of its array member's spec with the dataset's ``attrs`` (so 4.6's
    reasons apply to the element's kind: a bytes element is "text"); an element of an array of
    a non-scalar type keeps the array's spec (its reason: fixed-size arrays), an element
    outside the array or of a member that is not an array raises :class:`SelectionError`."""
    for spec in specs:
        if spec.member_path == ref.member:
            if ref.element is None:
                return spec, None
            return _element_of(spec, ref, attrs if attrs is not None else {}), None
    compound = bool(specs) and bool(specs[0].member_path)
    if compound and not ref.member:
        if all(plottable(s) is not None for s in specs):
            return specs[0], no_fields_text(len(specs))
        raise ObjectNotFoundError(ref.path, detail="a compound dataset: name the member to plot")
    wanted = ".".join(ref.member)
    raise ObjectNotFoundError(ref.path, detail=f"no compound member {wanted!r}")


def _element_of(spec: ColumnSpec, ref: ColumnRef, attrs: Mapping[str, object]) -> ColumnSpec:
    """``ref``'s element of the array member ``spec`` describes (see :func:`_spec_of`)."""
    element = ref.element
    if element is None:
        return spec
    where = ".".join(ref.member) or ref.path
    if spec.dtype.hdf5_class != "array":
        raise SelectionError(
            f"'{where}' of '{ref.path}' is not an array: it has no element {element:,}"
        )
    try:
        found = element_spec(spec, element, attrs)
    except ValueError as exc:
        raise SelectionError(f"{exc} ('{ref.path}')") from None
    return spec if found is None else found


def _reason(info: NodeInfo, ref: ColumnRef, spec: ColumnSpec) -> str | None:
    """Why ``ref`` cannot be plotted (4.6), else ``None``; an index outside the dataset raises
    :class:`SelectionError`."""
    shape = info.shape
    if info.is_empty or shape is None:
        return NULL_TEXT
    if shape == ():
        return SCALAR_TEXT
    if len(ref.index) != len(shape):
        raise SelectionError(
            f"'{ref.path}' has {len(shape)} dimensions; the plot gives {len(ref.index)}"
        )
    if math.prod(shape) == 0:
        return zero_size_text(shape)
    for d, (i, extent) in enumerate(zip(ref.index, shape, strict=True)):
        if d != ref.axis and i >= extent:
            raise SelectionError(f"index {i:,} is beyond dimension {d} of '{ref.path}'")
    if shape[ref.axis] == 1:
        return ONE_VALUE_TEXT
    kind = plottable(spec)
    return None if kind is None else kind_text(kind)


@dataclass(eq=False)
class _Col:
    """One plotted column, resolved on this thread (plain values only)."""

    ref: ColumnRef
    info: NodeInfo
    spec: ColumnSpec
    specs: tuple[ColumnSpec, ...]
    reason: str | None
    label: str
    n: int = 0
    dtype: np.dtype[Any] | None = None
    fill: FillRuns | None = None
    fill_value: np.generic | None = None
    axis: AxisSpec | None = None
    decode: int = 0

    @property
    def ok(self) -> bool:
        return self.reason is None and self.dtype is not None and self.axis is not None


def _fill_value(fill: FillRuns | None, ref: ColumnRef, spec: ColumnSpec) -> np.generic | None:
    """What unwritten rows of ``ref`` read as, as an aggregation value (the member's field of
    a compound's record fill through ``numeric_block``); ``None`` when undefined."""
    if fill is None or fill.fill is None:
        return None
    try:
        leaf = ps.ref_values(fill.fill, ref)
        value: np.generic = numeric_block(leaf.reshape(1), spec, ref.part)[0]
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None
    return value


def _finite(a: NDArray[Any]) -> NDArray[np.bool_]:
    """Finite aggregation values (int64 ``NAT`` is not finite)."""
    if a.dtype.kind == "f":
        return np.isfinite(a)
    if a.dtype == np.int64:
        return np.asarray(a != dm.NAT)
    return np.ones(a.shape, dtype=np.bool_)


def _selection(ref: ColumnRef, r0: int, r1: int) -> tuple[int | slice, ...]:
    return tuple(slice(r0, r1) if d == ref.axis else int(i) for d, i in enumerate(ref.index))


def _read_rows(
    slicer: Slicer,
    handle: FileHandle,
    ref: ColumnRef,
    r0: int,
    r1: int,
    *,
    path: str,
    allowance: int = 0,
) -> NDArray[Any]:
    """The stored values of rows ``[r0, r1)`` of ``ref`` (the member's leaf, its element for
    an element ref), in a fresh 1-D array; the read itself is reserved and released by the
    Slicer."""
    request = ReadRequest(
        path,
        selection=_selection(ref, r0, r1),
        fields=(ref.member[0],) if ref.member else None,
        block_axis=ref.axis,
        allow_temporary_budget=allowance,
    )
    with slicer.read(handle, request) as result:
        out: NDArray[Any] = np.array(ps.ref_values(result.array, ref)).reshape(-1)
    return out


def _data_runs(col: _Col, r0: int, r1: int) -> list[tuple[int, int]]:
    """The rows of ``[r0, r1)`` that may hold data (all of them without fill runs)."""
    fill = col.fill
    if fill is None or col.fill_value is None:
        return [(r0, r1)] if r1 > r0 else []
    out: list[tuple[int, int]] = []
    for a, b in fill.written.tolist():
        lo, hi = max(int(a), r0), min(int(b), r1)
        if hi > lo:
            out.append((lo, hi))
    return out


def _origin(ctx: IoContext, handle: FileHandle, col: _Col) -> int | float | None:
    """A time or duration series' first finite aggregation value, from at most
    :data:`ORIGIN_ROWS` rows that hold data, else its fill value; ``None`` when neither is
    finite (or the rows cannot be read: the origin only shifts the coordinates)."""
    left = ORIGIN_ROWS
    try:
        for a, b in _data_runs(col, 0, col.n):
            stop = min(b, a + left)
            raw = _read_rows(ctx.slicer, handle, col.ref, a, stop, path=col.info.path)
            agg = numeric_block(raw, col.spec, col.ref.part)
            good = np.flatnonzero(_finite(agg))
            if good.shape[0]:
                value: int | float = agg[int(good[0])].item()
                return value
            left -= stop - a
            if left <= 0:
                break
    except (FileChangedError, FileGoneError):
        raise
    except TinyH5Error:
        log.debug("the origin of %s could not be read", col.info.path, exc_info=True)
    fill = col.fill_value
    if fill is not None and bool(_finite(np.asarray([fill]))[0]):
        item: int | float = np.asarray(fill).item()
        return item
    return None


def _column(
    ctx: IoContext,
    handle: FileHandle,
    entry: _Described,
    ref: ColumnRef,
    *,
    origin: bool = True,
) -> _Col:
    """``ref`` resolved against its dataset's description: its spec, reason, length, fill
    runs, aggregation dtype, axis (a time axis's origin read when ``origin``) and decode
    estimate."""
    info = entry.columns.info
    specs = entry.specs
    if specs and (info.is_empty or info.shape is None or info.shape == ()):
        # A null or scalar dataspace has its 4.6 reason whatever the member: the default
        # series of a scalar compound names none (it is not a member to look up).
        spec = next((s for s in specs if s.member_path == ref.member), specs[0])
        reason = _reason(info, ref, spec)
    else:
        spec, reason = _spec_of(specs, ref, _attrs_of(entry))
        if reason is None:
            reason = _reason(info, ref, spec)
    col = _Col(ref, info, spec, specs, reason, ref.label(specs))
    shape = info.shape
    if reason is not None:
        if shape:
            col.n = int(shape[min(ref.axis, len(shape) - 1)])
        return col
    if shape is None:  # _reason refuses a null dataspace; for the type checker
        return col
    col.n = int(shape[ref.axis])
    col.dtype = agg_dtype_for(spec, ref.part)
    fill = ctx.slicer.fill_runs(handle, info.path, axis=ref.axis, index=ref.index)
    if fill is not None and fill.n != col.n:
        fill = None
    col.fill = fill
    col.fill_value = _fill_value(fill, ref, spec)
    col.decode = ps.decode_estimate(info, fill, 0, col.n)
    axis = axis_for(spec, ref.part, name=col.label)
    if axis.kind in ("time", "duration"):
        if ref in entry.origins:
            first = entry.origins[ref]
        elif origin:
            first = entry.origins[ref] = _origin(ctx, handle, col)
        else:
            first = None
        if first is not None:
            axis = axis_for(spec, ref.part, origin=first, name=col.label)
    col.axis = axis
    return col


def _columns(
    ctx: IoContext, handle: FileHandle, refs: Sequence[ColumnRef], token: CancelToken
) -> list[_Col]:
    """Every ref resolved (memoised descriptions); a column that cannot be plotted raises
    :class:`SelectionError` with its 4.6 reason."""
    out: list[_Col] = []
    for ref in refs:
        col = _column(ctx, handle, _described(ctx, handle, ref.path, token), ref)
        if not col.ok:
            raise SelectionError(col.reason or "the column cannot be plotted")
        out.append(col)
    return out


def _equal_lengths(cols: Sequence[_Col]) -> int:
    n = cols[0].n if cols else 0
    for col in cols:
        if col.n != n:
            raise TinyH5Error(length_text(col.ref.path, col.n, n))
    return n


# ---------------------------------------------------------------------------------- open
@dataclass(eq=False)
class _OpenState:
    """``job_plot_open`` between its slices: the datasets described so far and their
    columns (plain values only, rule 42)."""

    paths: list[str]
    cols: dict[int, _Col] = field(default_factory=dict)  # column index (ys, then x) -> column
    datasets: list[DatasetColumns] = field(default_factory=list)
    next_path: int = 0
    infos: list[SeriesInfo] = field(default_factory=list)
    levels: list[tuple[dm.PyramidLevel, ...]] = field(default_factory=list)
    stats: list[st.ColumnStats | None] = field(default_factory=list)
    flow: Flow | None = None
    next_level: int = 0
    monotonic: Sortedness | None = None
    first_break_row: int | None = None


def _all_refs(request: PlotRequest) -> list[ColumnRef]:
    return [*request.ys, *([request.x] if request.x is not None else [])]


def _cache_key(handle: FileHandle, col: _Col) -> CacheKey:
    fk = handle.key
    if col.dtype is None:
        raise ValueError(f"'{col.ref.path}' cannot be plotted: it has no cache key")
    return CacheKey(
        os.path.abspath(fk.path),
        fk.size,
        fk.mtime_ns,
        col.info.path,
        col.ref.cache_column(),
        str(col.dtype),
        tuple(col.info.shape or ()),
    )


def _drop_entry(ctx: IoContext, path: str) -> None:
    """Forget a cache file that vanished or cannot be used: its reader is closed and the
    file deleted if it is still there (3.9: a miss, never a failure)."""
    ctx.close_readers([path])
    with contextlib.suppress(OSError):
        os.remove(path)


def _hit(ctx: IoContext, cache: PlotCache, key: CacheKey, n: int) -> PyramidReader | None:
    """The reader of ``key``'s committed file when it is complete and describes this column
    (the header's key, length and dtype); a bad or vanished file is deleted: a miss."""
    path = cache.lookup(key)
    if path is None:
        return None
    try:
        reader = ctx.pyramid_reader(str(path))
        header = reader.header
        if (
            CacheKey.from_json(header.key) != key
            or header.n != n
            or np.dtype(header.dtype) != np.dtype(key.dtype)
            or not header.levels
        ):
            raise CacheFileError(str(path), "it was written for another column")
    except (FileNotFoundError, CacheFileError, ValueError, TypeError, OSError):
        log.info("plot cache file %s is not usable", path, exc_info=True)
        _drop_entry(ctx, str(path))
        return None
    return reader


def _file_levels(cache: PlotCache, n: int, dtype: np.dtype[Any]) -> tuple[int, ...]:
    """The levels a scan's cache file holds (3.5, 3.9): from the finest level whose file
    (that level up to the top) fits ``per_file_max``, when the volume can take it; ``()``
    when none fits."""
    top = dm.top_level(n)
    limit = cache.per_file_max()
    for level in range(1, top + 1):
        levels = tuple(range(level, top + 1))
        size = layout(n, dtype, levels)[1]
        if size <= limit:
            return levels if cache.can_store(size) else ()
    return ()


def job_plot_open(
    ctx: IoContext,
    token: CancelToken,
    *,
    request: PlotRequest,
    state: object = None,
    io_scan_max_bytes: int = IO_SCAN_MAX_BYTES,
    fresh: bool = True,
) -> object:
    """Everything a plot needs before its first draw (4.2.4, 3.3): ``Continue(None, next)``
    once per distinct dataset (and once per column for flow A's levels), then the
    :class:`PlotOpened`. ``io_scan_max_bytes`` is flow C's limit (``PlotService``'s test
    keyword). The flow is ``"worker_scan"`` whenever a worker scan is needed: whether the
    worker can take it (flow E) is ``PlotService``'s to decide. A path that is not a dataset
    raises :class:`ObjectNotFoundError`, an unknown member or index too, and unequal lengths
    :class:`TinyH5Error` with 4.2.4's message.

    ``fresh`` (an addition of Milestone 5a, default the plot's behaviour) describes each
    dataset again and forgets the worker's convention values, as a plot's open does;
    ``False`` reuses the description this context holds for the file's current version, so
    the column statistics' lookups neither re-read the attributes and a time series' origin
    nor undo the convention values a plot's view still uses (``StatsService``)."""
    handle = ctx.handle(request.file_id)
    refs = _all_refs(request)
    if not isinstance(state, _OpenState):
        state = _OpenState(list(dict.fromkeys(normalize_path(r.path) for r in refs)))
    follow = functools.partial(
        job_plot_open,
        request=request,
        state=state,
        io_scan_max_bytes=io_scan_max_bytes,
        fresh=fresh,
    )
    if state.next_path < len(state.paths):
        path = state.paths[state.next_path]
        state.next_path += 1
        token.check()
        entry = _described(ctx, handle, path, token, fresh=fresh)
        state.datasets.append(entry.columns)
        for i, ref in enumerate(refs):
            if normalize_path(ref.path) == path:
                token.check()
                state.cols[i] = _column(ctx, handle, entry, ref)
        return Continue(None, follow)
    if state.flow is None:
        _decide(ctx, handle, request, state, io_scan_max_bytes)
    if state.flow == "cached" and state.next_level < len(refs):
        k = state.next_level
        state.next_level += 1
        token.check()
        _load_cached(ctx, request, state, k, io_scan_max_bytes)
        return Continue(None, follow)
    return _opened(ctx, request, state)


def _decide(
    ctx: IoContext,
    handle: FileHandle,
    request: PlotRequest,
    state: _OpenState,
    io_scan_max_bytes: int,
) -> None:
    """The flow of 3.3 and every column's ``SeriesInfo`` (cache lookups and decisions)."""
    refs = _all_refs(request)
    cols = [state.cols[i] for i in range(len(refs))]
    live = [c for c in cols if c.ok]
    _equal_lengths(live)
    cache = ctx.plot_cache
    hits: dict[int, PyramidReader] = {}
    if cache is not None:
        for i, col in enumerate(cols):
            if col.ok:
                reader = _hit(ctx, cache, _cache_key(handle, col), col.n)
                if reader is not None:
                    hits[i] = reader
    ny = len(request.ys)
    flow: Flow
    if not any(c.ok for c in cols[:ny]):
        flow = "constant"
    elif all(i in hits for i, c in enumerate(cols) if c.ok):
        flow = "cached"
    elif all(c.fill is not None and c.fill.constant and c.fill_value is not None for c in live):
        flow = "constant"
    elif sum(c.decode for c in live) <= io_scan_max_bytes:
        flow = "io_scan"
    else:
        flow = "worker_scan"
    state.flow = flow
    writers: set[str] = set()  # datasets whose scan already writes a cache file (one sink each)
    for i, col in enumerate(cols):
        state.levels.append(())
        state.stats.append(None)
        if not col.ok or col.dtype is None:
            state.infos.append(_series_info(col, ui_from=1))
            continue
        ui_from = dm.ui_from_level(col.n, col.dtype, request.ui_level_cap)
        reader = hits.get(i)
        cache_path = reader.path if reader is not None else None
        cache_key: dict[str, object] | None = None
        cache_final: str | None = None
        file_levels: tuple[int, ...] = ()
        if flow == "cached" and reader is not None:
            ui_from = max(ui_from, reader.header.finest)
        elif flow == "constant":
            state.levels[i], state.stats[i] = _constant_levels(col, ui_from)
            if i == ny:
                check = st.MonotonicCheck()
                check.update_constant(col.n, col.fill_value, 0)
                state.monotonic, state.first_break_row = check.sorted, check.first_break_row
        elif (
            flow == "worker_scan"
            and cache is not None
            and reader is None
            and col.info.path not in writers
        ):
            file_levels = _file_levels(cache, col.n, col.dtype)
            if file_levels:
                key = _cache_key(handle, col)
                cache_key = key.as_json()
                cache_final = str(cache.root / key.name())
                writers.add(col.info.path)
        state.infos.append(
            _series_info(
                col,
                ui_from=ui_from,
                cache_path=cache_path,
                cache_key=cache_key,
                cache_final=cache_final,
                file_levels=file_levels,
            )
        )


def _series_info(
    col: _Col,
    *,
    ui_from: int,
    cache_path: str | None = None,
    cache_key: dict[str, object] | None = None,
    cache_final: str | None = None,
    file_levels: tuple[int, ...] = (),
) -> SeriesInfo:
    axis = col.axis if col.axis is not None else AxisSpec("number", col.label)
    return SeriesInfo(
        col.ref,
        col.spec,
        axis,
        col.n,
        str(col.dtype) if col.dtype is not None else "",
        col.fill,
        col.decode,
        ui_from,
        cache_path,
        cache_key,
        cache_final,
        file_levels,
        col.reason,
    )


def _constant_levels(col: _Col, ui_from: int) -> tuple[tuple[dm.PyramidLevel, ...], st.ColumnStats]:
    """Flow B: every UI level and the exact statistics of a column whose every row holds its
    fill value, by arithmetic (``const_records``; no read)."""
    if col.dtype is None:
        raise ValueError(f"'{col.ref.path}' cannot be plotted")
    n = col.n
    levels: list[dm.PyramidLevel] = []
    for level in range(max(1, ui_from), dm.top_level(n) + 1):
        b = dm.level_bucket(level)
        count = dm.level_count(n, level)
        edges = np.minimum(np.arange(count + 1, dtype=np.int64) * np.int64(b), np.int64(n))
        rec = dm.const_records(edges, col.fill_value, col.dtype)
        levels.append(dm.PyramidLevel.from_records(level, n, 0, rec))
    moments = st.Moments()
    moments.update_constant(n, col.fill_value)
    return tuple(levels), moments.result(rows=n, exact=True)


def _load_cached(
    ctx: IoContext, request: PlotRequest, state: _OpenState, k: int, io_scan_max_bytes: int
) -> None:
    """Flow A: column ``k``'s UI levels, statistics and (X) sortedness from its cache file. A
    file that cannot be read now is deleted and the open takes the scan's flow (C or D by the
    decode estimate; no cache file is decided for it: the next open decides)."""
    info = state.infos[k]
    if info.reason is not None or info.cache_path is None:
        return
    try:
        reader = ctx.pyramid_reader(info.cache_path)
        header = reader.header
        levels = tuple(
            reader.read_level(e.level, 0, e.count) for e in header.levels if e.level >= info.ui_from
        )
        stats = st.ColumnStats.from_json(header.stats) if header.stats is not None else None
        mono = dict(header.monotonic) if header.monotonic is not None else {}
    except (FileNotFoundError, CacheFileError, ValueError, TypeError, KeyError, OSError):
        log.info("plot cache file %s could not be read", info.cache_path, exc_info=True)
        _drop_entry(ctx, info.cache_path)
        _fall_back_to_scan(state, io_scan_max_bytes)
        return
    state.levels[k] = levels
    state.stats[k] = stats
    if k == len(request.ys):
        sorted_ = mono.get("sorted")
        if sorted_ in ("increasing", "decreasing", "constant", "no"):
            state.monotonic = sorted_
        brk = mono.get("first_break_row")
        state.first_break_row = int(brk) if isinstance(brk, int) else None


def _fall_back_to_scan(state: _OpenState, io_scan_max_bytes: int) -> None:
    decode = sum(info.decode_bytes for info in state.infos if info.reason is None)
    state.flow = "io_scan" if decode <= io_scan_max_bytes else "worker_scan"
    state.monotonic = state.first_break_row = None
    state.levels = [() for _ in state.levels]
    state.stats = [None for _ in state.stats]
    state.infos = [
        _replace_info(info, ui_from=info.ui_from, cache_path=None) for info in state.infos
    ]


def _replace_info(info: SeriesInfo, *, ui_from: int, cache_path: str | None) -> SeriesInfo:
    return SeriesInfo(
        info.ref,
        info.column,
        info.axis,
        info.n,
        info.dtype,
        info.fill,
        info.decode_bytes,
        ui_from,
        cache_path,
        info.cache_key,
        info.cache_final,
        info.file_levels,
        info.reason,
    )


def _opened(ctx: IoContext, request: PlotRequest, state: _OpenState) -> PlotOpened:
    ny = len(request.ys)
    infos = tuple(state.infos)
    live = [i for i in infos if i.reason is None]
    n = live[0].n if live else 0
    scales: list[ScaleSpec] = []
    seen_scales: set[tuple[int, str]] = set()
    pending: dict[str, set[str]] = {}
    warnings: list[str] = []
    for ds in state.datasets:
        for path, names in ds.pending:
            pending.setdefault(path, set()).update(names)
        if ds.info.missing_source_count > 0:
            text = vds_missing_text(ds.info.missing_source_count)
            if text not in warnings:
                warnings.append(text)
        for scale in ds.scales:
            if (scale.dim, scale.path) not in seen_scales:
                seen_scales.add((scale.dim, scale.path))
                scales.append(scale)
    pending_t = tuple((p, tuple(sorted(names))) for p, names in pending.items())
    ys = infos[:ny]
    x = infos[ny] if request.x is not None else None
    cache = ctx.plot_cache
    flow: Flow = state.flow if state.flow is not None else "constant"
    nbytes = measure_graph_bytes((ys, x, tuple(scales), pending_t, tuple(warnings)))
    return PlotOpened(
        request.view,
        request.gen,
        request.file_id,
        ys,
        x,
        n,
        flow,
        tuple(state.levels),
        tuple(state.stats),
        state.monotonic,
        state.first_break_row,
        tuple(scales),
        pending_t,
        tuple(warnings),
        str(cache.root) if cache is not None else None,
        cache.cap if cache is not None else 0,
        cache.min_free if cache is not None else 0,
        nbytes,
    )


# ---------------------------------------------------------------------------------- scans
def scan_specs(
    opened: PlotOpened,
    *,
    view: ViewKey,
    gen: int,
    next_id: Callable[[], int],
    route: Literal["io", "worker"],
    min_cache_s: float,
    partial_ms: float,
    allowance: int,
) -> list[ScanSpec]:
    """One ``ScanSpec`` per source dataset of ``opened`` (Milestone 5a contract 4.2.7,
    extracted from ``PlotService`` without a change of behaviour): its plottable columns in
    the open's order (ys, then x; consumers map the deltas and statistics by it), each with a
    fresh ``scan_id`` from ``next_id``, and on the worker route the cache fields of the one
    column a cache file is written for (``plot_scan`` finds it by ``cache_key``). The I/O
    route writes no cache file and gives a partial per slice (``partial_ms`` 0); the worker
    route gives one every ``partial_ms``. ``allowance`` is the temporary memory raise.
    Thread: any (pure)."""
    infos = [*opened.ys, *([opened.x] if opened.x is not None else [])]
    ny = len(opened.ys)
    by_path: dict[str, list[int]] = {}
    for i, info in enumerate(infos):
        if info.reason is None:
            by_path.setdefault(normalize_path(info.ref.path), []).append(i)
    specs: list[ScanSpec] = []
    for path, idx in by_path.items():
        first = next((infos[i] for i in idx if infos[i].file_levels), infos[idx[0]])
        ui_from = min(infos[i].ui_from for i in idx)
        file_levels = first.file_levels if route == "worker" else ()
        emit_from = min(ui_from, file_levels[0]) if file_levels else ui_from
        specs.append(
            ScanSpec(
                view=view,
                gen=gen,
                scan_id=next_id(),
                path=path,
                refs=tuple(infos[i].ref for i in idx),
                roles=tuple("x" if i == ny else "y" for i in idx),
                n=opened.n,
                pyramid=True,
                emit_from=emit_from,
                ui_from=ui_from,
                file_levels=file_levels,
                cache_dir=opened.cache_dir if file_levels else None,
                cache_cap=opened.cache_cap if file_levels else 0,
                cache_min_free=opened.cache_min_free if file_levels else 0,
                cache_final=first.cache_final if file_levels else None,
                cache_key=first.cache_key if file_levels else None,
                min_cache_s=min_cache_s,
                hist=None,
                density=None,
                known_stats=(),
                partial_ms=0.0 if route == "io" else partial_ms,
                hist_ms=HIST_SNAPSHOT_MS,
                density_ms=DENSITY_SNAPSHOT_MS,
                allow_temporary_budget=allowance,
            )
        )
    return specs


def folder_key(path: str | os.PathLike[str]) -> str:
    """A folder path as text compared on the UI thread (``normpath`` + ``normcase``; no
    file-system call: the I/O thread compares real paths). Thread: any (pure)."""
    return os.path.normcase(os.path.normpath(os.fspath(path)))


def retarget_spec(spec: ScanSpec, root: Path | None) -> ScanSpec:
    """``spec`` writing its cache file into ``root`` instead (Milestone 5b, 3.5.3: an open
    answered before the cache folder moved named the former folder): the same key and levels
    in ``root``'s folder, or no cache file at all when ``root`` is ``None`` (no disk cache).
    A spec that writes no cache file is returned as it is. Thread: any (pure)."""
    if not spec.file_levels or spec.cache_dir is None:
        return spec
    if root is None:
        return dataclasses.replace(
            spec,
            file_levels=(),
            emit_from=spec.ui_from,
            cache_dir=None,
            cache_cap=0,
            cache_min_free=0,
            cache_final=None,
            cache_key=None,
        )
    final = None if spec.cache_final is None else str(root / Path(spec.cache_final).name)
    return dataclasses.replace(spec, cache_dir=str(root), cache_final=final)


# ---------------------------------------------------------------------------------- specs
def job_plot_specs(
    ctx: IoContext,
    token: CancelToken,
    *,
    file_id: int,
    refs: tuple[ColumnRef, ...],
    values: tuple[tuple[str, str, str | None], ...],
) -> tuple[ColumnSpec, ...]:
    """The column specs of ``refs`` rebuilt with the variable-length convention attributes
    the worker read (``values``: ``(path, name, text)``, ``None`` where it could not: that
    column stays numeric with colspec's tooltip), one per ref. Later views, points and values
    of these datasets use the rebuilt specs. (An addition to 4.2.4: ``PlotOpened`` carries no
    attributes, so the specs are rebuilt where the descriptions are kept.)"""
    handle = ctx.handle(file_id)
    by_path: dict[str, dict[str, object]] = {}
    for path, name, text in values:
        by_path.setdefault(normalize_path(path), {})[name] = text
    done: set[str] = set()
    out: list[ColumnSpec] = []
    for ref in refs:
        token.check()
        path = normalize_path(ref.path)
        entry = _described(ctx, handle, path, token)
        if path not in done:
            done.add(path)
            _rebuild(entry, by_path.get(path, {}))
        out.append(_spec_of_or_first(entry, ref))
    return tuple(out)


def _spec_of_or_first(entry: _Described, ref: ColumnRef) -> ColumnSpec:
    """The spec of ``ref`` (an element ref's element spec, 5b), else the dataset's first."""
    specs = entry.specs
    for spec in specs:
        if spec.member_path == ref.member:
            if ref.element is None:
                return spec
            try:
                return _element_of(spec, ref, _attrs_of(entry))
            except SelectionError:
                return spec
    return specs[0]


# ---------------------------------------------------------------------------------- coarse
@dataclass(eq=False)
class _CoarseRun:
    """``job_plot_coarse`` between slices: the preview's state and the column index (in
    ``CoarseRequest.refs``) of each column it reads."""

    state: ps.CoarseState
    index: tuple[int, ...]


def job_plot_coarse(
    ctx: IoContext,
    token: CancelToken,
    *,
    request: CoarseRequest,
    state: object = None,
    started: float | None = None,
) -> object:
    """Flow D's preview (3.4): ``Continue(CoarsePart, next)`` per span and read group (the
    constant spans of fill runs first, batched within a slice), then ``CoarseDone`` when every
    span was returned or ``request.box_ms`` of wall time passed since the first slice.
    Columns that cannot be plotted are left out; ``CoarseSpan.refs`` index
    ``request.refs``. Chunks above ``COARSE_CHUNK_MAX_BYTES`` are skipped (no raise
    applies)."""
    if started is None:
        started = time.monotonic()
    handle = ctx.handle(request.file_id)
    slicer = ctx.slicer
    if not isinstance(state, _CoarseRun):
        token.check()
        cols: list[_Col] = []
        index: list[int] = []
        for i, ref in enumerate(request.refs):
            col = _column(ctx, handle, _described(ctx, handle, ref.path, token), ref, origin=False)
            if col.ok:
                cols.append(col)
                index.append(i)
        sub = CoarseRequest(
            request.view,
            request.gen,
            request.file_id,
            tuple(c.ref for c in cols),
            request.n,
            request.box_ms,
        )
        plan = ps.plan_coarse(
            slicer,
            handle,
            sub,
            columns=[(c.spec,) for c in cols],  # the ref's own spec (an element's, 5b)
            fills=[c.fill for c in cols],
        )
        state = _CoarseRun(plan, tuple(index))
    run = state
    plan = run.state
    try:
        spans: list[CoarseSpan] = []
        rows = 0
        deadline = time.monotonic() + PLOT_SLICE_MS / 1e3
        boxed = False
        while True:
            token.check()
            if (time.monotonic() - started) * 1e3 >= request.box_ms:
                boxed = True
                break
            span = ps.coarse_step(plan, slicer, handle)
            if span is None:
                break
            spans.append(_remapped(span, run.index))
            if not span.constant:
                rows += span.r1 - span.r0
                break  # one read per slice (3.4)
            if time.monotonic() >= deadline:
                break
        if spans:
            part = CoarsePart(request.view, request.gen, tuple(spans), rows)
            follow = functools.partial(job_plot_coarse, request=request, state=run, started=started)
            return Continue(part, follow)
        done = CoarseDone(
            request.view,
            request.gen,
            plan.done and not boxed and plan.spans_read + plan.skipped >= plan.spans_total,
            plan.spans_read,
            plan.spans_total,
            plan.rows_read,
            plan.skipped,
        )
        ps.close_coarse(plan)
        return done
    except BaseException:
        ps.close_coarse(plan)
        raise


def _remapped(span: CoarseSpan, index: tuple[int, ...]) -> CoarseSpan:
    if all(index[k] == k for k in span.refs):
        return span
    refs = tuple(index[k] for k in span.refs)
    return CoarseSpan(span.path, refs, span.r0, span.r1, span.records, span.constant)


# ---------------------------------------------------------------------------------- scan
def job_plot_scan(
    ctx: IoContext,
    token: CancelToken,
    *,
    spec: ScanSpec,
    file_id: int,
    state: ps.ScanState | None = None,
) -> object:
    """Flow C (3.3): one dataset's scan on this thread, ``Continue`` with a ``ScanPartial``
    (when ``spec.partial_ms`` is due) every :data:`PLOT_SLICE_MS`, only between segments; the
    ``ScanResult`` at the end (no cache file). ``file_id`` names the file (``ScanSpec``
    carries the dataset only: an addition to 4.2.4's signature)."""
    handle = ctx.handle(file_id)
    slicer = ctx.slicer
    if state is None:
        token.check()
        cols = [
            _spec_of_or_first(_described(ctx, handle, ref.path, token), ref) for ref in spec.refs
        ]
        state = ps.plan_scan(slicer, handle, spec, columns=cols, sink=None)
    try:
        deadline = time.monotonic() + PLOT_SLICE_MS / 1e3
        while True:
            token.check()
            more = ps.scan_step(state, slicer, handle, check=token.check)
            if not more:
                result = ps.scan_result(state)
                ps.close_scan(state)
                return result
            if time.monotonic() >= deadline:
                partial = ps.scan_partial(state, now=time.monotonic())
                follow = functools.partial(job_plot_scan, spec=spec, file_id=file_id, state=state)
                return Continue(partial, follow)
    except BaseException:
        ps.close_scan(state)
        raise


# ---------------------------------------------------------------------------------- view
@dataclass(eq=False)
class _ViewState:
    """``job_plot_view`` between slices: the raw M4 in progress (all rows, or the unresolved
    rows of a file-level answer) and what the file levels gave (rule 42: arrays and a lease
    only)."""

    decode: int
    range_state: ps.RangeState
    served: tuple[dm.LinePoints, ...] | None = None  # file-level points (rows to replace raw)
    rows: tuple[int, int] | None = None
    level: int = 0
    dropped: tuple[str, ...] = ()


def job_plot_view(
    ctx: IoContext, token: CancelToken, *, request: ViewRequest, state: object = None
) -> object:
    """The visible range at screen resolution (3.6 #6): ``Continue(None, next)`` while raw
    rows are read (one segment per step, :data:`PLOT_SLICE_MS` per slice), then a
    :class:`ViewResult` (see the module docstring)."""
    handle = ctx.handle(request.file_id)
    slicer = ctx.slicer
    if not isinstance(state, _ViewState):
        token.check()
        result_or_state = _plan_view(ctx, handle, request, token)
        if isinstance(result_or_state, ViewResult):
            return result_or_state
        state = result_or_state
    vs = state
    try:
        deadline = time.monotonic() + PLOT_SLICE_MS / 1e3
        while ps.range_step(vs.range_state, slicer, handle, check=token.check):
            if time.monotonic() >= deadline:
                follow = functools.partial(job_plot_view, request=request, state=vs)
                return Continue(None, follow)
            token.check()
        raw = ps.range_points(vs.range_state)
    except BaseException:
        ps.close_range(vs.range_state)
        raise
    ps.close_range(vs.range_state)
    base = (
        request.view,
        request.gen,
        request.seq,
        request.x0,
        request.x1,
        request.i0,
        request.i1,
        request.grid,
    )
    if vs.served is None:
        return ViewResult(*base, True, True, 0, raw, vs.decode, vs.dropped)
    rows = vs.rows if vs.rows is not None else (request.i0, request.i1)
    points = tuple(_merge_points(s, r, rows) for s, r in zip(vs.served, raw, strict=True))
    return ViewResult(*base, True, False, vs.level, points, vs.decode, vs.dropped)


def _plan_view(
    ctx: IoContext, handle: FileHandle, request: ViewRequest, token: CancelToken
) -> ViewResult | _ViewState:
    slicer = ctx.slicer
    if not request.refs:
        raise ValueError("a view needs at least one series")
    ys = _columns(ctx, handle, request.refs, token)
    xs = _columns(ctx, handle, (request.x,), token)[0] if request.x is not None else None
    every = [*ys, *([xs] if xs is not None else [])]
    n = _equal_lengths(every)
    i0, i1 = max(0, request.i0), max(0, min(n, request.i1))
    decode = sum(ps.decode_estimate(c.info, c.fill, i0, i1) for c in every)
    columns = [c.spec for c in every]
    axes = [c.axis for c in every if c.axis is not None]
    base = (
        request.view,
        request.gen,
        request.seq,
        request.x0,
        request.x1,
        request.i0,
        request.i1,
        request.grid,
    )
    if decode <= RAW_VIEW_IO_MAX_BYTES and i1 - i0 <= dm.RAW_M4_MAX_POINTS:
        rs = ps.plan_range(slicer, handle, request, columns=columns, axes=axes)
        return _ViewState(decode, rs)
    if request.x is not None:
        return ViewResult(*base, False, False, -1, (), decode)
    served, dropped = _file_view(ctx, request, ys, n)
    if served is None:
        return ViewResult(*base, False, False, -1, (), decode, dropped)
    points, level, unresolved = served
    if unresolved is not None:
        u0, u1 = unresolved
        raw_bytes = sum(ps.decode_estimate(c.info, c.fill, u0, u1) for c in ys)
        if raw_bytes <= RAW_VIEW_IO_MAX_BYTES and u1 - u0 <= dm.RAW_M4_MAX_POINTS:
            rs = ps.plan_range(slicer, handle, request, columns=columns, axes=axes, rows=unresolved)
            return _ViewState(decode, rs, points, unresolved, level, dropped)
    return ViewResult(*base, True, False, level, points, decode, dropped)


def _file_view(
    ctx: IoContext, request: ViewRequest, ys: Sequence[_Col], n: int
) -> tuple[tuple[tuple[dm.LinePoints, ...], int, tuple[int, int] | None] | None, tuple[str, ...]]:
    """The view served from the cache files' levels finer than the UI's (row-index X only):
    every Y needs a file that holds such a level. ``(points, finest level, unresolved rows)``
    or ``None``, and the files that vanished or are invalid."""
    edges = dm.pixel_edges(request.x0, request.x1, request.grid, n)
    dropped: list[str] = []
    readers: list[tuple[PyramidReader, int]] = []
    for k in range(len(ys)):
        path = request.cache_paths[k] if k < len(request.cache_paths) else None
        held = request.ui_levels[k] if k < len(request.ui_levels) else dm.top_level(n) + 1
        if path is None:
            continue
        try:
            reader = ctx.pyramid_reader(path)
            if reader.header.n != n:
                raise CacheFileError(path, "it holds another length")
        except (FileNotFoundError, CacheFileError, OSError):
            log.info("plot cache file %s is gone or not usable", path, exc_info=True)
            _drop_entry(ctx, path)
            dropped.append(path)
            continue
        readers.append((reader, held))
    if len(readers) != len(ys) or edges.shape[0] < 2:
        return None, tuple(dropped)
    if any(r.header.finest >= held for r, held in readers):
        return None, tuple(dropped)
    budget = ctx.budget
    points: list[dm.LinePoints] = []
    finest: int | None = None
    unresolved: tuple[int, int] | None = None
    for (reader, held), col in zip(readers, ys, strict=True):
        plan, nbytes = _levels_plan(reader, edges, held)
        try:
            lease: BudgetLease = budget.reserve(
                READ_SCRATCH, int(nbytes * _SERVE_TEMP_FACTOR), borrow=True
            )
        except BudgetExceededError:
            return None, tuple(dropped)  # the controller's settled serve draws the view
        try:
            try:
                levels = [reader.read_level(level, j0, j1) for level, j0, j1 in plan]
            except (FileNotFoundError, CacheFileError, OSError, ValueError):
                log.info("plot cache file %s could not be read", reader.path, exc_info=True)
                _drop_entry(ctx, reader.path)
                dropped.append(reader.path)
                return None, tuple(dropped)
            served = dm.serve(levels, edges, max_records=dm.SERVE_MAX_RECORDS)
            axis = _axis_of(col)

            def y_of(values: NDArray[Any], a: AxisSpec = axis) -> NDArray[np.float64]:
                return to_coords(values, a)

            points.append(dm.line_points(served.records, y_of_values=y_of))
            del levels
        finally:
            lease.release()
        if served.levels:
            low = min(served.levels)
            finest = low if finest is None else min(finest, low)
        if served.unresolved is not None:
            a, b = served.unresolved
            if unresolved is not None:
                a, b = min(a, unresolved[0]), max(b, unresolved[1])
            unresolved = (a, b)
    return (tuple(points), finest if finest is not None else -1, unresolved), tuple(dropped)


def _levels_plan(
    reader: PyramidReader, edges: NDArray[np.int64], held: int
) -> tuple[list[tuple[int, int, int]], int]:
    """The records of the file's levels a serve of ``edges`` may use, as ``(level, j0, j1)``,
    and their bytes: the UI's level ``held`` (or the file's coarsest level below it) over the
    whole range, so every bucket is covered (its whole array fits the UI's cap, 3.5); each
    finer level only over the buckets narrow enough to be served from it (3.6 #5: at most
    ``max(1, SERVE_MAX_RECORDS // buckets)`` records per bucket), at most
    ``SERVE_MAX_RECORDS`` records."""
    header = reader.header
    held_levels = {e.level: e.count for e in header.levels if e.level <= held}
    if not held_levels:
        return [], 0
    cover = max(held_levels)
    e0, e1 = int(edges[0]), int(edges[-1])
    buckets = max(1, edges.shape[0] - 1)
    per = max(1, dm.SERVE_MAX_RECORDS // buckets)
    widths = np.diff(edges)
    dtype = np.dtype(header.dtype)
    plan: list[tuple[int, int, int]] = []
    nbytes = 0
    for level in sorted(held_levels):
        count = held_levels[level]
        b = dm.level_bucket(level)
        if level == cover:
            lo, hi = e0, e1
        else:
            ok = np.flatnonzero(-(-widths // b) + 1 <= per)
            if ok.shape[0] == 0:
                continue
            lo, hi = int(edges[int(ok[0])]), int(edges[int(ok[-1]) + 1])
        j0 = max(0, lo // b)
        j1 = min(count, -(-hi // b))
        if j1 <= j0 or (level != cover and j1 - j0 > dm.SERVE_MAX_RECORDS):
            continue
        plan.append((level, j0, j1))
        nbytes += (j1 - j0) * dm.record_nbytes(dtype, level)
    return plan, nbytes


def _merge_points(
    served: dm.LinePoints, raw: dm.LinePoints, rows: tuple[int, int]
) -> dm.LinePoints:
    """File-level points with the buckets inside ``rows`` replaced by the raw M4 of those
    rows, ordered by row (row-index X: x follows the rows)."""
    u0, u1 = rows
    keep = (served.rows < u0) | (served.rows >= u1)
    x = np.concatenate([served.x[keep], raw.x])
    y = np.concatenate([served.y[keep], raw.y])
    r = np.concatenate([served.rows[keep], raw.rows])
    values = np.concatenate([served.values[keep], raw.values.astype(served.values.dtype)])
    exact = np.concatenate([served.x_exact[keep], raw.x_exact])
    order = np.argsort(r, kind="stable")
    return dm.LinePoints(
        np.ascontiguousarray(x[order]),
        np.ascontiguousarray(y[order]),
        np.ascontiguousarray(r[order]),
        np.ascontiguousarray(values[order]),
        np.ascontiguousarray(exact[order]),
    )


# ---------------------------------------------------------------------------------- points
@dataclass(eq=False)
class _PointsState:
    """``job_plot_points`` between slices: the kept points so far and their lease."""

    n: int
    window: int
    lease: BudgetLease
    row: int = 0
    xs: list[NDArray[np.float64]] = field(default_factory=list)
    ys: list[NDArray[np.float64]] = field(default_factory=list)
    rows: list[NDArray[np.int64]] = field(default_factory=list)
    xv: list[NDArray[Any]] = field(default_factory=list)
    yv: list[NDArray[Any]] = field(default_factory=list)
    n_dropped: int = 0
    n_nonpositive: int = 0


def _window_rows(cols: Sequence[_Col]) -> int:
    """Rows of one read of a scatter: the scan's segment unit of the narrowest column."""
    out = ps.SCAN_STEP_BYTES
    for col in cols:
        row_bytes = col.fill.row_bytes if col.fill is not None else max(1, col.info.itemsize)
        out = min(out, ps.segment_rows(col.fill, row_bytes))
    return max(1, out)


def job_plot_points(
    ctx: IoContext, token: CancelToken, *, request: PointsRequest, state: object = None
) -> object:
    """The raw points of one scatter series (4.2.4): X and Y read in blocks (``Continue(None,
    next)`` every :data:`PLOT_SLICE_MS`), coordinates by ``plot_axes.to_coords`` (rows as
    float64 for the row index), pairs with a non-finite coordinate dropped and counted, pairs
    with a coordinate <= 0 on a log axis dropped and counted separately; the stored values kept
    for the readout. At most :data:`POINTS_MAX_ROWS` rows. The points kept are reserved in
    ``read_scratch`` (borrowed; beyond it only within the request's approved raise) until the
    result is built."""
    handle = ctx.handle(request.file_id)
    y = _columns(ctx, handle, (request.y,), token)[0]
    x = _columns(ctx, handle, (request.x,), token)[0] if request.x is not None else None
    n = _equal_lengths([y, *([x] if x is not None else [])])
    if not isinstance(state, _PointsState):
        if n > POINTS_MAX_ROWS:
            raise TinyH5Error(
                f"'{y.label}' has {n:,} values, more than a scatter plot can draw "
                f"({POINTS_MAX_ROWS:,}).",
                hint="Plot it as a line or a density plot.",
            )
        window = _window_rows([y, *([x] if x is not None else [])])
        state = _PointsState(n, window, ctx.budget.reserve(READ_SCRATCH, 0, borrow=True))
    pst = state
    try:
        deadline = time.monotonic() + PLOT_SLICE_MS / 1e3
        while pst.row < pst.n:
            token.check()
            _points_block(ctx, handle, request, pst, y=y, x=x)
            if pst.row < pst.n and time.monotonic() >= deadline:
                follow = functools.partial(job_plot_points, request=request, state=pst)
                return Continue(None, follow)
        result = PointsResult(
            request.view,
            request.gen,
            request.y,
            _concat(pst.xs, np.float64),
            _concat(pst.ys, np.float64),
            _concat(pst.rows, np.int64),
            _concat(pst.xv, None),
            _concat(pst.yv, None),
            pst.n_dropped,
            pst.n_nonpositive,
        )
    except BaseException:
        pst.lease.release()
        raise
    pst.lease.release()
    return result


def _points_block(
    ctx: IoContext,
    handle: FileHandle,
    request: PointsRequest,
    pst: _PointsState,
    *,
    y: _Col,
    x: _Col | None,
) -> None:
    """Read, map and filter the next block of a scatter."""
    slicer = ctx.slicer
    allowance = request.allow_temporary_budget
    r0 = pst.row
    r1 = min(pst.n, r0 + pst.window)
    yv = _read_rows(slicer, handle, y.ref, r0, r1, path=y.info.path, allowance=allowance)
    yc = to_coords(numeric_block(yv, y.spec, y.ref.part), _axis_of(y))
    rows = np.arange(r0, r1, dtype=np.int64)
    xv: NDArray[Any]
    if x is None:
        xv = rows
        xc = rows.astype(np.float64)
    else:
        xv = _read_rows(slicer, handle, x.ref, r0, r1, path=x.info.path, allowance=allowance)
        xc = to_coords(numeric_block(xv, x.spec, x.ref.part), _axis_of(x))
    finite = np.isfinite(xc) & np.isfinite(yc)
    nonpos = np.zeros(r1 - r0, dtype=np.bool_)
    if request.log_x:
        nonpos |= finite & (xc <= 0)
    if request.log_y:
        nonpos |= finite & (yc <= 0)
    keep = finite & ~nonpos
    kx, ky, krows = xc[keep], yc[keep], rows[keep]
    kxv, kyv = xv[keep], yv[keep]
    nbytes = sum(int(a.nbytes) for a in (kx, ky, krows, kxv, kyv))
    if not pst.lease.grow(nbytes, borrow=True) and not (
        allowance > 0 and pst.lease.grow(nbytes, force=True)
    ):
        raise BudgetExceededError(
            nbytes, ctx.budget.available(READ_SCRATCH, borrow=True), account=READ_SCRATCH
        )
    pst.n_dropped += (r1 - r0) - int(finite.sum())
    pst.n_nonpositive += int(nonpos.sum())
    pst.xs.append(kx)
    pst.ys.append(ky)
    pst.rows.append(krows)
    pst.xv.append(kxv)
    pst.yv.append(kyv)
    pst.row = r1


def _axis_of(col: _Col) -> AxisSpec:
    return col.axis if col.axis is not None else AxisSpec("number", col.label)


def _concat(parts: list[NDArray[Any]], dtype: type[Any] | None) -> NDArray[Any]:
    if not parts:
        return np.empty(0, dtype=dtype if dtype is not None else np.float64)
    out: NDArray[Any] = np.ascontiguousarray(np.concatenate(parts))
    return out


# ---------------------------------------------------------------------------------- value
def _row_value(ctx: IoContext, handle: FileHandle, col: _Col, row: int) -> object:
    if not 0 <= row < col.n:
        raise SelectionError(f"row {row:,} is beyond the {col.n:,} rows of '{col.ref.path}'")
    value: object = _read_rows(ctx.slicer, handle, col.ref, row, row + 1, path=col.info.path)[0]
    return value


def job_plot_value(ctx: IoContext, token: CancelToken, *, request: ValueRequest) -> ValueResult:
    """The stored values of row ``request.row`` of Y and of an X column (NumPy scalars; one
    chunk decode each at most), for the selected point's readout and Copy (3.6 #9)."""
    handle = ctx.handle(request.file_id)
    y = _columns(ctx, handle, (request.y,), token)[0]
    y_value = _row_value(ctx, handle, y, request.row)
    x_value: object | None = None
    if request.x is not None:
        token.check()
        x = _columns(ctx, handle, (request.x,), token)[0]
        x_value = _row_value(ctx, handle, x, request.row)
    return ValueResult(request.view, request.gen, request.row, request.y, y_value, x_value)


# ---------------------------------------------------------------------------------- CSV
@dataclass(eq=False)
class _CsvState:
    rows_done: int = 0
    started: bool = False


def _csv_texts(values: NDArray[Any], axis: AxisSpec | None) -> list[str]:
    """CSV fields of one column slice (5.4): times through ``plot_axes.time_texts`` in the
    column's own unit, floats ``%.17g``, integers exact, bools ``true``/``false``; one NumPy
    text conversion per slice (at most ``cells.FORMAT_SLICE`` values, rule 16)."""
    if axis is not None and axis.kind in ("time", "duration"):
        return time_texts(values, axis)
    a = np.asarray(values)
    kind = a.dtype.kind
    if a.size == 0:
        return []
    if kind == "b":
        out: list[str] = np.where(a, "true", "false").tolist()
        return out
    if kind in "iu":
        ints: list[str] = a.astype(str).tolist()
        return ints
    if kind == "f":
        floats: list[str] = np.char.mod("%.17g", a.astype(np.float64)).tolist()
        return floats
    return [str(v) for v in a.tolist()]


def job_plot_csv(
    ctx: IoContext, token: CancelToken, *, request: CsvRequest, state: object = None
) -> object:
    """The plotted data of ``request`` as CSV (5.4): written to ``path + ".tinyh5-part"`` in
    slices of ``max(1, FORMAT_SLICE // columns)`` rows (``cells.FORMAT_PAUSE_S`` between
    slices, rule 16), ``Continue(ExportProgress, next)`` every :data:`PLOT_SLICE_MS`, then
    renamed over ``path`` (``os.replace``): :class:`ExportDone`. A ``"points"`` file starts
    each line with its series name (a header one shorter than the line gets ``series``
    first). Fields are quoted where needed (duration texts hold commas). Any failure or a
    cancel during a slice deletes the part file; the file is opened for each slice only."""
    del ctx
    if not isinstance(state, _CsvState):
        state = _CsvState()
    cs = state
    part = request.path + CSV_PART_SUFFIX
    columns = request.columns
    total = int(columns[0].shape[0]) if columns else 0
    step = max(1, cells.FORMAT_SLICE // max(1, len(columns)))
    try:
        token.check()
        mode = "a" if cs.started else "w"
        with open(part, mode, encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if not cs.started:
                header = list(request.header)
                if request.kind == "points" and len(header) == len(columns):
                    header = ["series", *header]
                writer.writerow(header)
                cs.started = True
            deadline = time.monotonic() + PLOT_SLICE_MS / 1e3
            while cs.rows_done < total:
                token.check()
                r0 = cs.rows_done
                r1 = min(total, r0 + step)
                texts = [
                    _csv_texts(c[r0:r1], axis)
                    for c, axis in zip(columns, request.axes, strict=True)
                ]
                names: list[str] | None = None
                if request.kind == "points":
                    names = [request.names[int(k)] for k in request.series[r0:r1].tolist()]
                for k in range(r1 - r0):
                    row = [t[k] for t in texts]
                    writer.writerow(row if names is None else [names[k], *row])
                cs.rows_done = r1
                if cs.rows_done < total:
                    time.sleep(cells.FORMAT_PAUSE_S)
                    if time.monotonic() >= deadline:
                        break
        if cs.rows_done < total:
            follow = functools.partial(job_plot_csv, request=request, state=cs)
            return Continue(ExportProgress(request.view, cs.rows_done, total), follow)
        token.check()
        os.replace(part, request.path)
        nbytes = os.path.getsize(request.path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(part)
        raise
    return ExportDone(request.view, request.path, int(nbytes))


def job_plot_csv_discard(ctx: IoContext, token: CancelToken, *, path: str) -> None:
    """Remove the part file of the export to ``path`` (a cancelled export; missing files are
    fine). An addition to 4.2.4: rule 40 keeps the file system off the UI thread."""
    del ctx, token
    with contextlib.suppress(OSError):
        os.remove(path + CSV_PART_SUFFIX)


# ---------------------------------------------------------------------------------- siblings
@dataclass(eq=False)
class _SiblingsState:
    names: list[str]
    kinds: list[int]
    scanned: int
    truncated: bool
    index: int = 0
    found: list[str] = field(default_factory=list)


def job_plot_siblings(
    ctx: IoContext, token: CancelToken, *, request: SiblingsRequest, state: object = None
) -> object:
    """Equal-length 1-D datasets among the first :data:`SIBLING_LINKS_MAX` links of
    ``request.group`` [UX4]: the links are listed once (``child_entries``), the datasets among
    them described through the Slicer (``Continue(None, next)`` every :data:`PLOT_SLICE_MS`);
    kept are 1-D datasets of ``request.length`` values with one plottable column, other than
    ``request.exclude``."""
    handle = ctx.handle(request.file_id)
    group = normalize_path(request.group)
    if not isinstance(state, _SiblingsState):
        entries = child_entries(
            handle, group, 0, SIBLING_LINKS_MAX, cancelled=lambda: token.cancelled
        )
        token.check()
        state = _SiblingsState(
            list(entries.names),
            [int(k) for k in entries.kinds],
            len(entries.names),
            not entries.exhausted,
        )
    sst = state
    exclude = normalize_path(request.exclude) if request.exclude else ""
    deadline = time.monotonic() + PLOT_SLICE_MS / 1e3
    while sst.index < len(sst.names):
        token.check()
        name = sst.names[sst.index]
        kind = sst.kinds[sst.index]
        sst.index += 1
        if kind != ENTRY_DATASET:
            continue
        path = posixpath.join(group, name)
        if path == exclude:
            continue
        try:
            info = ctx.slicer.info(handle, path)
        except (FileChangedError, FileGoneError):
            raise
        except TinyH5Error:
            continue
        if _sibling_ok(info, request.length):
            sst.found.append(path)
        if sst.index < len(sst.names) and time.monotonic() >= deadline:
            follow = functools.partial(job_plot_siblings, request=request, state=sst)
            return Continue(None, follow)
    return Siblings(request.view, request.gen, tuple(sst.found), sst.scanned, sst.truncated)


def _sibling_ok(info: NodeInfo, length: int) -> bool:
    if not info.is_dataset or info.dtype_info is None or info.shape != (length,):
        return False
    try:
        specs = column_specs(info, {}, {})
    except ValueError:
        return False
    return len(specs) == 1 and not specs[0].member_path and plottable(specs[0]) is None


# ---------------------------------------------------------------------------------- cache
def job_plot_cache(
    ctx: IoContext,
    token: CancelToken,
    *,
    op: Literal["size", "clear", "cleanup", "evict", "clear_root", "drop"],
    pid: int | None = None,
    root: str | None = None,
    path: str | None = None,
) -> CacheInfo:
    """The disk cache: ``"size"`` its bytes and files; ``"clear"`` deletes every file
    (temporaries of live writers kept) and reports the bytes freed; ``"cleanup"`` removes the
    temporaries of the worker ``pid`` (or, without one, those older than ``TEMP_MAX_AGE_S``).
    Milestone 5b (contract 4.2.5, 3.5.3): ``"evict"`` deletes the least recently used files
    beyond the cap (a lower cap frees disk at once); ``"clear_root"`` empties ``root``, a
    former cache folder (``PlotCache.clear_root``: temporaries of live writers kept, the
    folder removed when empty); ``"drop"`` deletes the one cache file ``path`` (a scan's
    commit into a former folder, rule 72; that folder is removed when it is then empty). A
    ``root`` or ``path`` in the current cache folder
    is never cleared or dropped (a former folder chosen again; WARNING). Readers of deleted
    files are closed first. The answer's ``nbytes`` and ``files`` are the current folder's
    (0 without a cache root), ``freed`` what this call deleted, ``op`` the operation."""
    del token
    cache = ctx.plot_cache
    freed = 0
    if op == "clear":
        if cache is not None:
            ctx.close_readers(ctx.reader_paths())
            freed = cache.clear()
    elif op == "cleanup":
        if cache is not None:
            freed = cache.cleanup_temps(pid=pid)
    elif op == "evict":
        if cache is not None:
            freed = cache.evict()
            ctx.close_readers([p for p in ctx.reader_paths() if not os.path.exists(p)])
    elif op == "clear_root":
        freed = _clear_root(ctx, cache, root)
    elif op == "drop":
        freed = _drop(ctx, cache, path)
    elif op != "size":
        raise ValueError(f"unknown plot cache operation {op!r}")
    if cache is None:
        return CacheInfo(0, 0, freed, op)
    nbytes, files = cache.size()
    return CacheInfo(nbytes, files, freed, op)


def _former_folder(value: str | None, what: str) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value or not os.path.isabs(value):
        raise ValueError(f"{what} needs an absolute path, not {value!r}")
    return Path(value)


def _clear_root(ctx: IoContext, cache: PlotCache | None, root: str | None) -> int:
    folder = _former_folder(root, "clearing a former cache folder")
    current = ctx.cache_root
    if current is not None and same_folder(folder, current):
        log.warning("plot cache: %s is the current cache folder; it is not cleared", folder)
        return 0
    ctx.close_readers([p for p in ctx.reader_paths() if same_folder(os.path.dirname(p), folder)])
    helper = cache if cache is not None else PlotCache(folder)
    return helper.clear_root(folder)


def _drop(ctx: IoContext, cache: PlotCache | None, path: str | None) -> int:
    target = _former_folder(path, "dropping a cache file")
    current = ctx.cache_root
    if current is not None and same_folder(target.parent, current):
        log.warning("plot cache: %s is in the current cache folder; it is kept", target)
        return 0
    ctx.close_readers([str(target)])
    try:
        size = int(os.lstat(target).st_size)
    except OSError:
        return 0
    helper = cache if cache is not None else PlotCache(target.parent)
    if not helper.drop(target):
        return 0
    with contextlib.suppress(OSError):  # the former folder goes once nothing is left in it
        os.rmdir(target.parent)
    return size


def job_plot_set_root(ctx: IoContext, token: CancelToken, *, root: str | None) -> CacheInfo:
    """Use the folder ``root`` (absolute; ``None``: no disk cache) as the plot cache from now
    on (``IoContext.set_plot_cache_root``: the old root's readers closed; Milestone 5b contract
    4.2.5, 3.5.3); the new folder's size (``op="set_root"``). The old folder is emptied by
    ``job_plot_cache(op="clear_root")``."""
    del token
    folder = None if root is None else _former_folder(root, "a plot cache root")
    ctx.set_plot_cache_root(folder)
    cache = ctx.plot_cache
    if cache is None:
        return CacheInfo(0, 0, 0, "set_root")
    nbytes, files = cache.size()
    return CacheInfo(nbytes, files, 0, "set_root")


def job_cache_dir_check(
    ctx: IoContext, token: CancelToken, *, path: str, create_parents: bool = True
) -> CacheDirCheck:
    """``plot_cache.check_cache_dir(path, current root)`` on this thread (rule 71; Milestone 5b
    contract 4.2.5): the folder normalised, created, probed for writing and its free space
    measured. ``create_parents`` (an addition) is false for the start-time check of a stored
    folder (3.5.3: an unmounted volume is not recreated)."""
    del token
    current = ctx.cache_root
    return check_cache_dir(
        path, None if current is None else str(current), create_parents=create_parents
    )


def job_plot_set_cap(ctx: IoContext, token: CancelToken, *, cap: int) -> None:
    """The disk cache's cap for later lookups and decisions (``PlotPort.set_cache_cap``; an
    addition to 4.2.4: ``IoContext`` lives on this thread)."""
    del token
    ctx.set_plot_cache_cap(cap)


def job_plot_close(ctx: IoContext, token: CancelToken, *, paths: tuple[str, ...]) -> None:
    """Close the readers of the cache files ``paths`` (leaving a dataset, 3.11)."""
    del token
    ctx.close_readers(paths)

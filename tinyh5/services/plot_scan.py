"""The column scanner shared by the I/O thread and the worker (Milestone 4 contract 4.2.3).

Qt-free (rule R6) and strictly typed. Three kinds of resumable work, each a plain state object
advanced one bounded step at a time by its caller, so the I/O thread can return ``Continue``
between steps and the worker can interleave other jobs (3.5, 3.7, rule 32):

* **Scans** (:func:`plan_scan`, :func:`scan_step`, :func:`scan_partial`, :func:`scan_result`,
  :func:`close_scan`): one pass (two for a histogram or density whose range is unknown) over
  every requested column of one dataset, feeding ``PyramidBuilder`` (line charts),
  ``Moments``, ``MonotonicCheck`` (X-capable columns), the histograms and ``Density2D``.
* **Range M4** (:func:`plan_range`, :func:`range_step`, :func:`range_points`,
  :func:`close_range`): the exact M4 of a view on its ``PixelGrid``, by row index or by a
  monotonic X column.
* **The coarse preview** (:func:`plan_coarse`, :func:`coarse_step`): spans of every dataset in
  spread order, one span of one read group per step (3.4).

**Read groups** [SC9][SC10]. The columns of one dataset that live in the same chunks are read
together: the fields of a compound (only the top-level members holding plotted leaves are named,
so text, variable-length and reference members are never read), and the columns of a 2-D or N-D
dataset that share a chunk column, read as one bounding box. Columns of contiguous or compact
data group within 64 elements on every other dimension; virtual and SWMR data are never grouped
across columns (a virtual read may cut blocks across the bounding box).

**Segments** (3.5). A group's rows are cut, in row order, into *fill segments* (rows outside
``FillRuns.written``: every row holds the fill value, fed by arithmetic and never read) and *read
windows* (written rows): whole chunks of about :data:`SCAN_STEP_BYTES` decoded (one chunk when a
chunk is larger) for chunked data, windows of ``SCAN_STEP_BYTES // row bytes`` rows for
contiguous, compact, virtual and unlisted data [CR4]. A read window is streamed through
``Slicer.iter_blocks`` with ``use_cache=False`` (range M4 on the I/O thread uses the block cache)
and ``target_block_bytes`` of one chunk, and fed to the accumulators in compute slices of
:data:`SCAN_COMPUTE_SLICE` elements (:data:`DENSITY_SLICE` pairs for a density), so temporaries
stay below :data:`SCAN_TEMP_FACTOR` times a slice [DC21]. A fill segment of a pyramid scan emits
at most :data:`SCAN_FILL_STEP_RECORDS` records per step; their bytes are reserved for the step
(fewer rows when memory is short). Columns that must be read together (a density's X and Y,
or a view's X and Y) in different read groups are read in lockstep, one window of each per
step; that step decodes one chunk of each group, and a chunk of a group whose chunk grid does
not divide the window is decoded again by the next window. A step calls ``check()`` before it
plans its reads and before every block it takes from the Slicer; it closes the generators it
opened before it returns, and no state object holds a generator, an h5py object or a reference
cycle (rule 42): a dropped state is freed by reference counting, and its leases are released.

**Units of the values.** Pyramids, statistics, histograms and density bins are computed on the
aggregation values ``plot_axes.numeric_block`` gives (``plot_axes.agg_dtype_for``): numbers as
stored (exact integers), bool as 0/1, enums as their base integers, times and durations as int64
counts of the column's unit. A histogram's ``lo``/``hi`` and a density's ranges are therefore in
aggregation units (log10 of them on a log axis); for every kind but times and durations these
are the plot coordinates. Range M4 points (``LinePoints``) carry linear plot coordinates:
``to_coords`` of the series' own ``AxisSpec`` (rows as float64 for the row index), never log10;
the controller maps log axes as it does for levels.

**Array elements** (Milestone 5b contract 4.1.5). A ``ColumnRef`` with an ``element`` names one
element of a 1-D array member (pandas' ``values_block_K``): the read names only the top-level
member, and the ref's values are ``[..., element]`` of the member's (:func:`ref_values`); its
column spec is ``colspec.element_spec`` of the member's (:func:`column_of_ref`, which also
accepts the element's spec itself).

Threads: everything here may run on the I/O thread or in the worker, one thread per state
object. Histograms and the density call ``np.bincount`` and run in the worker only (rule 29);
the rest makes no GIL-holding call on more than ``decimate.GIL_CALL_MAX`` elements.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from tinyh5.core import decimate as dm
from tinyh5.core import stats as st
from tinyh5.core.budget import READ_SCRATCH, BudgetLease, MemoryBudget
from tinyh5.core.errors import BudgetExceededError, ChunkTooLargeError, SelectionError, TinyH5Error
from tinyh5.core.filehandle import FileHandle
from tinyh5.core.nodeinfo import Layout, NodeInfo
from tinyh5.core.slicer import FillRuns, ReadRequest, Slicer
from tinyh5.core.util import MiB, fmt_bytes
from tinyh5.services.colspec import ColumnSpec, element_spec
from tinyh5.services.plot_axes import AxisSpec, agg_dtype_for, numeric_block, plottable, x_capable
from tinyh5.services.plot_axes import to_coords as _to_coords
from tinyh5.services.plot_types import (
    CoarseRequest,
    CoarseSpan,
    ColumnRef,
    DensitySnapshot,
    DensitySpec,
    HistSnapshot,
    RangeSpec,
    ScanPartial,
    ScanResult,
    ScanSpec,
    Sortedness,
    ViewRequest,
)

__all__ = [
    "COARSE_BATCH_BYTES",
    "COARSE_CHUNK_MAX_BYTES",
    "COARSE_CONTIG_SPAN_BYTES",
    "COARSE_SPAN_BUCKETS",
    "DENSITY_SLICE",
    "SCAN_COMPUTE_SLICE",
    "SCAN_FILL_STEP_RECORDS",
    "SCAN_STEP_BYTES",
    "SCAN_TEMP_FACTOR",
    "CoarseState",
    "LevelSink",
    "RangeState",
    "ScanState",
    "close_coarse",
    "close_range",
    "close_scan",
    "coarse_step",
    "column_of_ref",
    "decode_estimate",
    "detach_sink",
    "plan_coarse",
    "plan_range",
    "plan_scan",
    "range_points",
    "range_step",
    "ref_values",
    "scan_partial",
    "scan_result",
    "scan_step",
    "segment_rows",
    "sink_header",
    "spread_order",
]

#: Decoded bytes of one read step [SC7].
SCAN_STEP_BYTES: Final = 8 * MiB
#: Records a fill step may emit, summed over the pyramids it feeds (3.5).
SCAN_FILL_STEP_RECORDS: Final = 1 << 17
#: Elements per accumulator call [DC21].
SCAN_COMPUTE_SLICE: Final = 1 << 17
#: Pairs per density call: ``np.bincount`` needs calls of at least this many pairs [DC18].
DENSITY_SLICE: Final = 1 << 18
#: Temporaries reserved per byte of a compute slice (float64 slices: 8 MiB) [DC21].
SCAN_TEMP_FACTOR: Final = 8
#: Buckets of one coarse span (3.4).
COARSE_SPAN_BUCKETS: Final = 1_024
#: Chunks under :data:`_COARSE_SMALL_CHUNK` decoded are batched into spans of up to this.
COARSE_BATCH_BYTES: Final = 8 * MiB
#: Preview windows of unchunked data [CR4].
COARSE_CONTIG_SPAN_BYTES: Final = 1 * MiB
#: Spans whose chunk decodes more than this are left to the worker (3.4).
COARSE_CHUNK_MAX_BYTES: Final = 32 * MiB

#: Chunks below this decoded size are batched (3.4).
_COARSE_SMALL_CHUNK: Final = 1 * MiB
#: Contiguous and compact columns group within this many elements on every other dimension.
_UNCHUNKED_GROUP_SPAN: Final = 64
#: Bytes per value of a compute slice's float64 temporaries (Moments and the histograms widen).
_SLICE_ITEM_BYTES: Final = 8
#: Bytes of one in-memory record (``BucketRecords``: start, stop, imin, imax, nbad as int64).
_RECORD_INT_BYTES: Final = 5 * 8

type IntArray = NDArray[np.int64]
type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type _SelItem = int | tuple[int, int] | None
type _Mode = Literal["scan", "range", "coarse"]

_REC_FIELDS: Final = ("start", "stop", "vmin", "vmax", "first", "last", "imin", "imax", "nbad")
_LENGTH_MESSAGE: Final = (
    "'{path}' has {m:,} values; this plot has {n:,} rows. Only datasets of the same length can "
    "be plotted together."
)


class LevelSink(Protocol):
    """Where a scan writes the deltas of its file levels: the worker's ``PyramidWriter`` (no
    import of ``core.pyramidfile`` here). Any ``OSError`` propagates to the caller."""

    def write(self, delta: dm.PyramidLevel) -> None: ...
    def touch(self) -> None: ...


# ------------------------------------------------------------------------------ spread order
def _bit_reverse(value: int, bits: int) -> int:
    out = 0
    for _ in range(bits):
        out = (out << 1) | (value & 1)
        value >>= 1
    return out


class _SpreadOrder:
    """The indices of :func:`spread_order`, one at a time, in O(indices produced) memory (no
    generator, so a coarse state holds none, rule 42)."""

    __slots__ = ("_count", "_j", "_m", "_n", "_seen", "_stage")

    def __init__(self, n: int) -> None:
        self._n = max(0, n)
        self._count = 0
        self._stage = 0
        self._m = 1
        self._j = 0
        self._seen: set[int] = set()

    @property
    def produced(self) -> int:
        return self._count

    def next(self) -> int | None:
        n = self._n
        while self._count < n:
            if self._stage == 0:
                self._stage = 1
                index = 0
            elif self._stage == 1:
                self._stage = 2
                index = n - 1
            else:
                m = self._m
                rev = _bit_reverse(self._j, m - 1)
                index = ((2 * rev + 1) * n) >> m  # floor of the fraction (2 rev + 1) / 2**m of n
                self._j += 1
                if self._j >= 1 << (m - 1):
                    self._j = 0
                    self._m = m + 1
            if index in self._seen:
                continue
            self._seen.add(index)
            self._count += 1
            return index
        return None


def spread_order(n: int) -> list[int]:
    """The order coarse spans are read in [SC5]: span 0, span ``n - 1``, then the spans at the
    bit-reversed fractions 1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8, … of ``n`` (the van der Corput
    sequence, ``floor(f * n)``), each span once."""
    order = _SpreadOrder(n)
    out: list[int] = []
    while (index := order.next()) is not None:
        out.append(index)
    return out


# ------------------------------------------------------------------------------ estimates
def segment_rows(fill: FillRuns | None, row_bytes: int) -> int:
    """The unit a scan's read segments are cut in (3.5): the chunk extent along the axis for
    chunked data, else ``max(1, SCAN_STEP_BYTES // row_bytes)`` rows (contiguous, compact,
    and data without fill runs)."""
    if fill is not None and fill.layout == "chunked":
        return fill.chunk_rows
    return max(1, SCAN_STEP_BYTES // max(1, row_bytes))


def decode_estimate(info: NodeInfo, fill: FillRuns | None, r0: int, r1: int) -> int:
    """Decoded bytes a read of rows ``[r0, r1)`` of a series costs: the chunks in range (only
    the written ones when they are listed) times the chunk's decoded bytes for chunked data;
    the written rows times the row bytes for contiguous and compact data; the rows times the
    element size without fill runs (virtual, external, SWMR)."""
    if fill is not None:
        if fill.layout == "chunked":
            return fill.written_chunks(r0, r1) * fill.chunk_bytes
        return fill.written_rows(r0, r1) * fill.row_bytes
    return max(0, r1 - max(0, r0)) * max(1, info.itemsize)


# ------------------------------------------------------------------------------ helpers
def _int_cumsum(a: IntArray) -> IntArray:
    """Running sum in calls of at most ``GIL_CALL_MAX`` elements (rule 29)."""
    out = np.empty(a.shape[0], dtype=np.int64)
    carry = 0
    for s in range(0, a.shape[0], dm.GIL_CALL_MAX):
        part = out[s : s + dm.GIL_CALL_MAX]
        np.cumsum(a[s : s + dm.GIL_CALL_MAX], out=part)
        part += np.int64(carry)
        carry = int(part[-1])
    return out


def _take(rec: dm.BucketRecords, keep: NDArray[Any]) -> dm.BucketRecords:
    """The records ``keep`` selects (a mask or indices), in fresh arrays."""
    return dm.BucketRecords(*(getattr(rec, name)[keep] for name in _REC_FIELDS))


def _with_nbad(rec: dm.BucketRecords, nbad: IntArray) -> dm.BucketRecords:
    return dm.BucketRecords(
        rec.start, rec.stop, rec.vmin, rec.vmax, rec.first, rec.last, rec.imin, rec.imax, nbad
    )


def _reserve(budget: MemoryBudget, nbytes: int, allowance: int, what: str) -> BudgetLease:
    """``nbytes`` in ``read_scratch``, borrowing (3.10); beyond the free budget only within an
    approved temporary raise. A refusal is a :class:`BudgetExceededError` whose
    ``required_raise`` (``core.cost.required_raise``) is the raise that lets it through."""
    nbytes = max(0, int(nbytes))
    try:
        return budget.reserve(READ_SCRATCH, nbytes, borrow=True)
    except BudgetExceededError as exc:
        available = budget.available(READ_SCRATCH, borrow=True)
        if allowance > 0 and nbytes <= available + allowance:
            return budget.reserve(READ_SCRATCH, nbytes, borrow=True, force=True)
        exc.required_raise = max(1, nbytes - available)
        exc.detail = f"{what}: {fmt_bytes(nbytes)}"
        raise


def _grow(lease: BudgetLease, budget: MemoryBudget, nbytes: int, allowance: int) -> bool:
    """Add ``nbytes`` to ``lease`` for one step, as :func:`_reserve` would reserve them;
    ``False`` (nothing changed) when they do not fit."""
    if nbytes <= 0 or lease.grow(nbytes, borrow=True):
        return True
    available = budget.available(READ_SCRATCH, borrow=True)
    return allowance > 0 and nbytes <= available + allowance and lease.grow(nbytes, force=True)


def _spec_for(ref: ColumnRef, columns: Sequence[ColumnSpec], position: int | None) -> ColumnSpec:
    """The column spec of ``ref``: ``columns[position]`` when it describes ``ref``'s member,
    else the first spec of ``columns`` with that member path; an element ref's spec through
    :func:`column_of_ref` (no attributes: the element's own spec is passed by the callers
    that know them)."""
    if position is not None and position < len(columns):
        candidate = columns[position]
        if candidate.member_path == ref.member:
            return column_of_ref(ref, (candidate,))
    return column_of_ref(ref, columns)


def column_of_ref(
    ref: ColumnRef,
    columns: Sequence[ColumnSpec],
    attrs: Mapping[str, object] | None = None,
) -> ColumnSpec:
    """The column spec of ``ref`` among ``columns`` (one dataset's specs, or the ref's own):
    the first whose member path is ``ref.member``. For an element ref (5b) an array member's
    spec becomes ``colspec.element_spec(spec, ref.element, attrs)`` (``attrs``: the dataset's
    convention attributes, which give a time element its unit; without them it is a number),
    and an element's own spec is returned as it is. ``ValueError`` when no spec describes the
    ref, or its element cannot be described. Thread: any."""
    for spec in columns:
        if spec.member_path != ref.member:
            continue
        if ref.element is None or spec.dtype.hdf5_class != "array":
            return spec
        element = element_spec(spec, ref.element, attrs if attrs is not None else {})
        if element is None:
            name = ".".join(ref.member) or ref.path
            raise ValueError(f"element {ref.element:,} of '{name}' of '{ref.path}' is not a value")
        return element
    name = ".".join(ref.member) or ref.path
    raise ValueError(f"no column spec describes '{name}' of '{ref.path}'")


def ref_values(values: Any, ref: ColumnRef) -> NDArray[Any]:
    """``ref``'s values within ``values`` (a read of its dataset's top-level member, or of the
    plain dataset): its member path looked up, then ``[..., element]`` for an element ref.
    Thread: any."""
    data: Any = values
    for name in ref.member:
        data = data[name]
    out: NDArray[Any] = np.asarray(data)
    if ref.element is not None:
        out = out[..., ref.element]
    return out


def _check_series(info: NodeInfo, ref: ColumnRef) -> int:
    """The series length of ``ref`` in ``info``'s dataset, after checking that ``ref`` fits it."""
    shape = info.shape
    if not info.is_dataset or info.dtype_info is None:
        raise SelectionError(f"'{info.path}' is not a dataset")
    if shape is None:
        raise SelectionError(f"'{info.path}' has an empty (null) dataspace: there are no values")
    if not shape:
        raise SelectionError(f"'{info.path}' holds a single value: it has no axis")
    if len(ref.index) != len(shape):
        raise SelectionError(
            f"'{info.path}' has {len(shape)} dimension(s); the series names {len(ref.index)}"
        )
    for dim, (i, size) in enumerate(zip(ref.index, shape, strict=True)):
        if dim != ref.axis and not 0 <= i < size:
            raise SelectionError(f"index {i} is outside dimension {dim} of '{info.path}' ({size})")
    return shape[ref.axis]


def _fill_value(fill: FillRuns | None, ref: ColumnRef, spec: ColumnSpec) -> np.generic | None:
    """What unwritten rows of ``ref`` read as, as an aggregation value (the member's field of a
    compound's record fill, through ``numeric_block``); ``None`` when undefined."""
    if fill is None or fill.fill is None:
        return None
    try:
        leaf = ref_values(fill.fill, ref)
        agg = numeric_block(leaf.reshape(1), spec, ref.part)
        value: np.generic = agg[0]
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None
    return value


def _finite_item(item: object) -> bool:
    """Whether a Python scalar of aggregation values is finite (int64 ``NAT`` is not)."""
    if isinstance(item, float):
        return math.isfinite(item)
    if isinstance(item, int):
        return item != dm.NAT
    return True


# ------------------------------------------------------------------------------ refs and groups
@dataclass(slots=True, eq=False)
class _Ref:
    """One plotted column, resolved: its spec, aggregation dtype, length and fill value."""

    ref: ColumnRef
    spec: ColumnSpec
    agg: np.dtype[Any]
    n: int
    fill_value: np.generic | None


@dataclass(slots=True, eq=False)
class _Group:
    """Columns of one dataset read in one request: one chunk column (or element) of it."""

    path: str
    axis: int
    refs: tuple[int, ...]  # indices into the state's refs
    fields: tuple[str, ...] | None
    sel: tuple[_SelItem, ...]  # per dimension: None (the axis), an int, or a bounding box
    out_dims: tuple[int, ...]  # dataset dimensions of the read's output, in order
    axis_pos: int
    offsets: tuple[tuple[int, ...], ...]  # per ref: offset in each output dimension (axis: 0)
    members: tuple[tuple[str, ...], ...]  # per ref: its member path
    elements: tuple[int | None, ...]  # per ref: its element of an array member (5b), or None
    runs: IntArray  # rows that are read; the others are fill
    chunk_rows: int  # 0 when not chunked
    chunk_bytes: int
    row_bytes: int  # decoded bytes per row of the read when not chunked
    target: int  # target_block_bytes of the read

    def selection(self, r0: int, r1: int) -> tuple[int | slice, ...]:
        out: list[int | slice] = []
        for item in self.sel:
            if item is None:
                out.append(slice(r0, r1))
            elif isinstance(item, tuple):
                out.append(slice(item[0], item[1]))
            else:
                out.append(item)
        return tuple(out)

    def decode_per_row(self) -> float:
        if self.chunk_rows:
            return self.chunk_bytes / self.chunk_rows
        return float(self.row_bytes)

    def view(self, k: int, dest: tuple[Any, ...], values: NDArray[Any]) -> NDArray[Any] | None:
        """The 1-D values of the group's ``k``-th column in a block (``None`` when the block
        does not hold that column)."""
        idx: list[int | slice] = []
        for o, dim in enumerate(self.out_dims):
            if dim == self.axis:
                idx.append(slice(None))
                continue
            d = dest[o]
            local = self.offsets[k][o] - int(d.start)
            if local < 0 or local >= int(d.stop) - int(d.start):
                return None
            idx.append(local)
        v: NDArray[Any] = values[tuple(idx)]
        for name in self.members[k]:
            v = v[name]
        element = self.elements[k]
        if element is not None:
            v = v[..., element]
        return v


def _resolve(
    slicer: Slicer,
    handle: FileHandle,
    refs: Sequence[ColumnRef],
    specs: Sequence[ColumnSpec],
    fills: Sequence[FillRuns | None] | None,
) -> tuple[list[_Ref], list[NodeInfo], list[FillRuns | None]]:
    """Each ref with its dataset's NodeInfo and fill runs (``fills`` given, or from
    ``Slicer.fill_runs``)."""
    out: list[_Ref] = []
    infos: list[NodeInfo] = []
    runs: list[FillRuns | None] = []
    for i, (ref, spec) in enumerate(zip(refs, specs, strict=True)):
        reason = plottable(spec)
        if reason is not None:
            raise ValueError(f"'{spec.name or ref.path}' holds {reason}, which cannot be plotted")
        info = slicer.info(handle, ref.path)
        n = _check_series(info, ref)
        fill = (
            fills[i]
            if fills is not None
            else slicer.fill_runs(handle, ref.path, axis=ref.axis, index=ref.index)
        )
        if fill is not None and fill.n != n:
            fill = None  # a record of another file generation: read everything
        out.append(_Ref(ref, spec, agg_dtype_for(spec, ref.part), n, _fill_value(fill, ref, spec)))
        infos.append(info)
        runs.append(fill)
    return out, infos, runs


def _all_rows(n: int) -> IntArray:
    return np.array([[0, n]], dtype=np.int64) if n else np.empty((0, 2), dtype=np.int64)


def _build_groups(
    refs: Sequence[_Ref],
    infos: Sequence[NodeInfo],
    fills: Sequence[FillRuns | None],
    *,
    unchunked_target: int,
) -> list[_Group]:
    """The read groups of ``refs`` [SC9][SC10] (module docstring)."""
    keyed: dict[tuple[object, ...], list[int]] = {}
    runs_of: dict[tuple[object, ...], IntArray] = {}
    for i, (r, info, fill) in enumerate(zip(refs, infos, fills, strict=True)):
        ref = r.ref
        everything = _all_rows(r.n)
        fillable = fill is not None and (
            r.fill_value is not None or bool(np.array_equal(fill.written, everything))
        )
        runs = fill.written if fill is not None and fillable else everything
        chunked = info.layout is Layout.CHUNKED and info.chunks is not None and not info.is_virtual
        others = tuple(d for d in range(len(ref.index)) if d != ref.axis)
        if chunked and info.chunks is not None:
            place: tuple[int, ...] = tuple(ref.index[d] // info.chunks[d] for d in others)
        elif info.is_virtual or fill is None:
            place = tuple(ref.index[d] for d in others)
        else:
            place = tuple(ref.index[d] // _UNCHUNKED_GROUP_SPAN for d in others)
        key: tuple[object, ...] = (ref.path, ref.axis, chunked, place, runs.tobytes())
        keyed.setdefault(key, []).append(i)
        runs_of[key] = runs
    groups: list[_Group] = []
    for key, members in keyed.items():
        first = refs[members[0]]
        info = infos[members[0]]
        axis = first.ref.axis
        ndim = len(first.ref.index)
        sel: list[_SelItem] = []
        for dim in range(ndim):
            if dim == axis:
                sel.append(None)
                continue
            values = {refs[i].ref.index[dim] for i in members}
            sel.append(next(iter(values)) if len(values) == 1 else (min(values), max(values) + 1))
        out_dims = tuple(d for d in range(ndim) if d == axis or isinstance(sel[d], tuple))
        offsets = tuple(
            tuple(
                0 if dim == axis else refs[i].ref.index[dim] - _box(sel[dim])[0] for dim in out_dims
            )
            for i in members
        )
        fields: tuple[str, ...] | None = None
        if any(refs[i].ref.member for i in members):
            names: list[str] = []
            for i in members:
                top = refs[i].ref.member[0]
                if top not in names:
                    names.append(top)
            fields = tuple(names)
        chunked = bool(key[2])
        chunk_rows = info.chunks[axis] if chunked and info.chunks is not None else 0
        chunk_bytes = (info.chunk_bytes or 0) if chunked else 0
        width = 1
        for item in sel:
            if isinstance(item, tuple):
                width *= item[1] - item[0]
        row_bytes = max(1, info.itemsize) * width
        groups.append(
            _Group(
                path=first.ref.path,
                axis=axis,
                refs=tuple(members),
                fields=fields,
                sel=tuple(sel),
                out_dims=out_dims,
                axis_pos=out_dims.index(axis),
                offsets=offsets,
                members=tuple(refs[i].ref.member for i in members),
                elements=tuple(refs[i].ref.element for i in members),
                runs=runs_of[key],
                chunk_rows=chunk_rows,
                chunk_bytes=chunk_bytes,
                row_bytes=row_bytes,
                target=max(1, chunk_bytes) if chunked else unchunked_target,
            )
        )
    return groups


def _box(item: _SelItem) -> tuple[int, int]:
    if isinstance(item, tuple):
        return item
    if isinstance(item, int):
        return item, item + 1
    return 0, 0


# ------------------------------------------------------------------------------ units
@dataclass(slots=True, eq=False)
class _Unit:
    """Groups stepped together over rows ``[lo, hi)``: intervals where each group either reads
    or is fill, walked by a cursor (``k``, ``row``)."""

    groups: tuple[int, ...]
    lo: int
    hi: int
    iv_lo: IntArray
    iv_hi: IntArray
    iv_read: BoolArray  # (intervals, groups)
    window: int  # rows of a read window (a multiple of the chunk extent)
    fill_rows: int  # rows of a fill step at most; 0: no limit
    k: int = 0
    row: int = 0

    @property
    def done(self) -> bool:
        return bool(self.k >= int(self.iv_lo.shape[0]))


def _covered(runs: IntArray, points: IntArray) -> BoolArray:
    """Whether each row of ``points`` lies in one of the sorted, disjoint ``runs``."""
    if runs.shape[0] == 0:
        return np.zeros(points.shape[0], dtype=np.bool_)
    idx = np.searchsorted(runs[:, 1], points, side="right")
    inside = idx < runs.shape[0]
    out = np.zeros(points.shape[0], dtype=np.bool_)
    out[inside] = runs[idx[inside], 0] <= points[inside]
    return out


def _make_unit(
    group_ids: Sequence[int], groups: Sequence[_Group], lo: int, hi: int, fill_rows: int
) -> _Unit:
    members = [groups[g] for g in group_ids]
    bounds = [np.array([lo, hi], dtype=np.int64)]
    for g in members:
        r = g.runs
        if r.shape[0]:
            flat = r.reshape(-1)
            bounds.append(flat[(flat > lo) & (flat < hi)])
    edges = np.unique(np.concatenate(bounds)) if hi > lo else np.empty(0, dtype=np.int64)
    if edges.shape[0] < 2:
        empty = np.empty(0, dtype=np.int64)
        no_reads = np.empty((0, len(members)), dtype=np.bool_)
        return _Unit(tuple(group_ids), lo, hi, empty, empty, no_reads, 1, 0)
    starts = edges[:-1]
    read = np.stack([_covered(g.runs, starts) for g in members], axis=1)
    keep = np.ones(starts.shape[0], dtype=np.bool_)
    if starts.shape[0] > 1:
        keep[1:] = np.any(read[1:] != read[:-1], axis=1)
    iv_lo = starts[keep]
    iv_hi = np.append(iv_lo[1:], edges[-1]).astype(np.int64)
    align = max([g.chunk_rows for g in members if g.chunk_rows] or [1])
    per_row = sum(g.decode_per_row() for g in members)
    window = max(1, int(SCAN_STEP_BYTES // max(per_row, 1.0)))
    if align > 1:
        window = max(align, window // align * align)
    return _Unit(tuple(group_ids), lo, hi, iv_lo, iv_hi, read[keep], window, fill_rows, 0, lo)


def _next_segment(unit: _Unit) -> tuple[int, int, BoolArray] | None:
    """The next segment of ``unit``: ``(r0, r1, read per group)``; ``None`` when done. A read
    window stops at the next multiple of the window (chunk-aligned); a fill segment at the
    interval's end or after ``fill_rows`` rows."""
    k = unit.k
    count = unit.iv_lo.shape[0]
    while k < count and unit.row >= int(unit.iv_hi[k]):
        k += 1
    unit.k = k
    if k >= count:
        return None
    r0 = max(unit.row, int(unit.iv_lo[k]))
    r1 = int(unit.iv_hi[k])
    read = unit.iv_read[k]
    if bool(read.any()):
        r1 = min(r1, (r0 // unit.window + 1) * unit.window)
    elif unit.fill_rows:
        r1 = min(r1, r0 + unit.fill_rows)
    return r0, r1, read


def _pick(units: Sequence[_Unit]) -> _Unit | None:
    """The unit whose next row is lowest (ties: the first), so groups progress together."""
    best: _Unit | None = None
    best_row = 0
    for unit in units:
        if unit.done:
            continue
        nxt = _peek_row(unit)
        if nxt is None:
            continue
        if best is None or nxt < best_row:
            best, best_row = unit, nxt
    return best


def _peek_row(unit: _Unit) -> int | None:
    k = unit.k
    count = unit.iv_lo.shape[0]
    while k < count and unit.row >= int(unit.iv_hi[k]):
        k += 1
    if k >= count:
        unit.k = k
        return None
    return max(unit.row, int(unit.iv_lo[k]))


def _rows_done(units: Sequence[_Unit]) -> int:
    """Rows every unit has passed (relative to its start)."""
    if not units:
        return 0
    return min((unit.hi if _peek_row(unit) is None else unit.row) - unit.lo for unit in units)


def _fill_rows_cap(emit_from: int, builders: int) -> int:
    """Rows of a fill step whose records stay within :data:`SCAN_FILL_STEP_RECORDS` summed over
    ``builders`` pyramids (``PyramidBuilder.records_emitted`` is an upper bound); 0: none."""
    if builders <= 0:
        return 0
    cap = SCAN_FILL_STEP_RECORDS // builders
    if dm.PyramidBuilder.records_emitted(1, emit_from) > cap:
        return 1
    lo, hi = 1, max(1, cap * dm.level_bucket(emit_from))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if dm.PyramidBuilder.records_emitted(mid, emit_from) <= cap:
            lo = mid
        else:
            hi = mid - 1
    return lo


# ------------------------------------------------------------------------------ reading
type _Consume = Callable[[int, int, dict[int, NDArray[Any] | None]], None]


def _read_window(  # noqa: PLR0917
    slicer: Slicer,
    handle: FileHandle,
    groups: Sequence[_Group],
    group_ids: Sequence[int],
    read: BoolArray,
    r0: int,
    r1: int,
    *,
    check: Callable[[], None],
    use_cache: bool,
    allowance: int,
    consume: _Consume,
) -> None:
    """Rows ``[r0, r1)`` of every group of a unit, in lockstep: ``consume(a, b, views)`` for
    consecutive row ranges, ``views[ref]`` the ref's raw 1-D values of rows ``[a, b)`` (``None``
    for a group that is fill there). ``check()`` runs before the reads are planned and before
    every block; every generator is closed before this returns."""
    readers: list[list[Any]] = []  # [group, generator, a, b, dest, values]
    try:
        for gi, g_id in enumerate(group_ids):
            if not bool(read[gi]):
                continue
            g = groups[g_id]
            check()
            request = ReadRequest(
                g.path,
                g.selection(r0, r1),
                fields=g.fields,
                use_cache=use_cache,
                target_block_bytes=g.target,
                block_axis=g.axis,
                allow_temporary_budget=allowance,
            )
            readers.append([g, slicer.iter_blocks(handle, request), r0, r0, None, None])
        pos = r0
        while pos < r1:
            end = r1
            for rd in readers:
                while rd[3] <= pos:
                    check()
                    item = next(rd[1], None)
                    if item is None:
                        raise TinyH5Error(
                            f"'{rd[0].path}' ended before row {pos:,} while it was being read.",
                            hint="Reopen the file.",
                        )
                    dest, values = item
                    span = dest[rd[0].axis_pos]
                    rd[2] = r0 + int(span.start)
                    rd[3] = r0 + int(span.stop)
                    rd[4] = dest
                    rd[5] = values
                    if rd[2] > pos:
                        raise TinyH5Error(
                            f"rows {pos:,} to {rd[2]:,} of '{rd[0].path}' were not read.",
                            hint="Reopen the file.",
                        )
                end = min(end, int(rd[3]))
            views: dict[int, NDArray[Any] | None] = {}
            fill_groups = [groups[g] for gi, g in enumerate(group_ids) if not bool(read[gi])]
            for g in fill_groups:
                for ri in g.refs:
                    views[ri] = None
            for rd in readers:
                g = rd[0]
                for k, ri in enumerate(g.refs):
                    v = g.view(k, rd[4], rd[5])
                    if v is None:
                        raise TinyH5Error(
                            f"a block of '{g.path}' does not hold one of its plotted columns.",
                            hint="Reopen the file.",
                        )
                    views[ri] = v[pos - rd[2] : end - rd[2]]
            consume(pos, end, views)
            pos = end
    finally:
        for rd in readers:
            rd[1].close()
        readers.clear()


def _agg_slice(r: _Ref, view: NDArray[Any] | None, s: int, e: int) -> NDArray[Any]:
    """Aggregation values of rows ``[s, e)`` of a window view (or the fill value)."""
    if view is None:
        if r.fill_value is None:
            raise TinyH5Error(f"'{r.ref.path}' has rows without a defined value.")
        return np.full(e - s, r.fill_value, dtype=r.agg)
    return numeric_block(view[s:e], r.spec, r.ref.part)


# ------------------------------------------------------------------------------ scans
@dataclass(slots=True, eq=False)
class _Track:
    """Pass-1 accumulators of one scanned column."""

    builder: dm.PyramidBuilder | None
    moments: st.Moments
    mono: st.MonotonicCheck | None
    pending: dict[int, list[dm.PyramidLevel]]  # new records of the UI levels
    taken: dict[int, int]  # records of each UI level handed out so far
    minpos: float | None = None  # smallest positive value (a density's log axis)
    maxpos: float | None = None


@dataclass(slots=True, eq=False)
class _HistAcc:
    ref: int
    integer: bool
    known: tuple[float | int, float | int] | None
    fine: st.FixedHistogram | st.IntHistogram | None = None
    adaptive: st.AdaptiveHistogram | None = None
    constants: dict[float, int] = field(default_factory=dict)  # pass-1 fill runs (adaptive)
    posinf: int = 0
    neginf: int = 0


#: ``_DensityAcc.x`` of a density against the row index (a scan of the Y column alone).
_ROWS: Final = -1


@dataclass(slots=True, eq=False)
class _DensityAcc:
    x: int  # the X ref, or _ROWS: the row index
    y: int
    spec: DensitySpec
    x_range: tuple[float, float] | None
    y_range: tuple[float, float] | None
    grid: st.Density2D | None = None


@dataclass(slots=True, eq=False)
class ScanState:
    """One scan in progress (opaque to callers): accumulators, row offsets and a lease only
    (rule 42). Created by :func:`plan_scan`; one thread at a time."""

    spec: ScanSpec
    n: int
    refs: list[_Ref]
    groups: list[_Group]
    tracks: list[_Track]
    hist: _HistAcc | None
    density: _DensityAcc | None
    ui_levels: tuple[int, ...]
    file_levels: frozenset[int]
    sink: LevelSink | None
    sink_ref: int
    x_ref: int | None
    passes: int
    pass_no: int
    units: list[_Unit]
    lease: BudgetLease
    temp_bytes: int
    budget: MemoryBudget
    started: float
    last_partial: float
    last_hist: float
    last_density: float
    finished: bool = False
    closed: bool = False
    pass1_done: bool = False
    fill_rows: int = 0
    step_bytes: int = 0  # reserved for the current fill step's records
    emit_from: int = 1  # spec.emit_from within the column's levels


def plan_scan(
    slicer: Slicer,
    handle: FileHandle,
    spec: ScanSpec,
    *,
    columns: Sequence[ColumnSpec],
    sink: LevelSink | None = None,
) -> ScanState:
    """Plan the scan of ``spec`` (one dataset): resolve its columns (``columns``: one spec per
    ref, or the dataset's specs, found by member path), list its fill runs, group its reads and
    reserve its temporaries (3.10). ``sink`` receives the deltas of ``spec.file_levels`` of
    the column ``spec.cache_key`` describes (its ``"column"`` is that ref's
    ``ColumnRef.cache_column()``; ``spec.refs[0]`` without a key) as they are taken, so the
    refs keep their order (ys, then x) whichever column is cached.

    Raises ``BudgetExceededError`` (with ``required_raise``) when the temporaries do not fit,
    ``TinyH5Error`` for a column whose length is not ``spec.n``, the Slicer's errors for the
    file, and ``ValueError`` for a spec it cannot scan."""
    if not spec.refs:
        raise ValueError("a scan needs at least one column")
    specs = [_spec_for(ref, columns, i) for i, ref in enumerate(spec.refs)]
    refs, infos, fills = _resolve(slicer, handle, spec.refs, specs, None)
    n = spec.n
    for r in refs:
        if r.n != n:
            raise TinyH5Error(_LENGTH_MESSAGE.format(path=r.ref.path, m=r.n, n=n))
    groups = _build_groups(refs, infos, fills, unchunked_target=SCAN_STEP_BYTES)
    top = dm.top_level(n)
    emit_from = min(max(1, spec.emit_from), top)
    ui_from = min(max(emit_from, spec.ui_from), top)
    ui_levels = tuple(range(ui_from, top + 1)) if spec.pyramid else ()
    file_levels = frozenset(lv for lv in spec.file_levels if emit_from <= lv <= top)
    tracks = [
        _Track(
            dm.PyramidBuilder(n, r.agg, emit_from=emit_from) if spec.pyramid else None,
            st.Moments(),
            st.MonotonicCheck() if x_capable(r.spec) else None,
            {lv: [] for lv in ui_levels},
            dict.fromkeys(ui_levels, 0),
        )
        for r in refs
    ]
    roles = spec.roles
    x_ref = next((i for i, role in enumerate(roles) if role == "x"), None)
    y_ref = next((i for i, role in enumerate(roles) if role == "y"), 0)
    hist = _plan_hist(spec, refs, y_ref)
    density = _plan_density(spec, refs, x_ref, y_ref)
    passes = 2 if (hist is not None and hist.known is None) or _density_unknown(density) else 1
    allowance = spec.allow_temporary_budget
    slice_items = DENSITY_SLICE if density is not None else SCAN_COMPUTE_SLICE
    temp = SCAN_TEMP_FACTOR * slice_items * _SLICE_ITEM_BYTES
    if hist is not None:
        temp += 2 * st.FINE_BINS * 8 + 2 * (1 << 14) * 8
    if density is not None:
        temp += density.spec.nx * density.spec.ny * (8 + 8 + 4)
    lease = _reserve(slicer.budget, temp, allowance, "plot scan temporaries")
    now = time.monotonic()
    state = ScanState(
        spec=spec,
        n=n,
        refs=refs,
        groups=groups,
        tracks=tracks,
        hist=hist,
        density=density,
        ui_levels=ui_levels,
        file_levels=file_levels,
        sink=sink if spec.pyramid else None,
        sink_ref=_sink_ref(spec),
        x_ref=x_ref,
        passes=passes,
        pass_no=1,
        units=[],
        lease=lease,
        temp_bytes=temp,
        budget=slicer.budget,
        started=now,
        last_partial=now,
        last_hist=now,
        last_density=now,
    )
    _start_known(state)
    state.emit_from = emit_from
    state.fill_rows = _fill_rows_cap(emit_from, len(refs)) if spec.pyramid else 0
    state.units = _scan_units(state, first=True)
    return state


def _sink_ref(spec: ScanSpec) -> int:
    """The ref whose levels go to the sink: the one ``spec.cache_key`` names, else 0."""
    key = spec.cache_key
    column = key.get("column") if key is not None else None
    if isinstance(column, str):
        for i, ref in enumerate(spec.refs):
            if ref.cache_column() == column:
                return i
    return 0


def _plan_hist(spec: ScanSpec, refs: Sequence[_Ref], y_ref: int) -> _HistAcc | None:
    h = spec.hist
    if h is None:
        return None
    r = refs[y_ref]
    integer = bool(h.integer) and r.agg.kind in "iu"
    known: tuple[float | int, float | int] | None = None
    if h.lo is not None and h.hi is not None:
        known = (h.lo, h.hi)
    elif spec.known_stats and spec.known_stats[y_ref] is not None:
        stats = spec.known_stats[y_ref]
        if stats is not None:
            known = (0, 0) if stats.min is None or stats.max is None else (stats.min, stats.max)
    return _HistAcc(y_ref, integer, known)


def _plan_density(
    spec: ScanSpec, refs: Sequence[_Ref], x_ref: int | None, y_ref: int
) -> _DensityAcc | None:
    d = spec.density
    if d is None:
        return None
    if x_ref == y_ref:
        raise ValueError("a density scan needs one 'y' column and at most one 'x' column")
    known = spec.known_stats if spec.known_stats else (None,) * len(refs)
    y_range = d.y_range if d.y_range is not None else _known_range(known[y_ref], log=d.log_y)
    if x_ref is None:  # against the row index: its range is known
        rows = refs[y_ref].n
        row_range = d.x_range if d.x_range is not None else _rows_range(rows, log=d.log_x)
        return _DensityAcc(_ROWS, y_ref, d, row_range, y_range)
    x_range = d.x_range if d.x_range is not None else _known_range(known[x_ref], log=d.log_x)
    return _DensityAcc(x_ref, y_ref, d, x_range, y_range)


def _rows_range(n: int, *, log: bool) -> tuple[float, float]:
    """The X range of a density against the row index: rows 0..n-1 (log10 of rows 1..n-1)."""
    last = float(max(n - 1, 0))
    if not log:
        return (0.0, last)
    return (0.0, math.log10(last)) if last >= 1.0 else (0.0, 1.0)


def _known_range(stats: st.ColumnStats | None, *, log: bool) -> tuple[float, float] | None:
    if stats is None:
        return None
    if stats.min is None or stats.max is None:
        return (0.0, 1.0)
    lo, hi = float(stats.min), float(stats.max)
    if not log:
        return (lo, hi)
    if hi <= 0.0:
        return (0.0, 1.0)
    if lo <= 0.0:
        return None  # the smallest positive value is not known
    return (math.log10(lo), math.log10(hi))


def _density_unknown(d: _DensityAcc | None) -> bool:
    return d is not None and (d.x_range is None or d.y_range is None)


def _start_known(state: ScanState) -> None:
    """Create the histogram and density accumulators whose ranges are known."""
    h = state.hist
    if h is not None and h.known is not None and h.fine is None:
        h.fine = _fine_hist(h, *h.known)
    elif h is not None and h.known is None and h.fine is None and h.adaptive is None:
        h.adaptive = st.AdaptiveHistogram()
    d = state.density
    if d is not None and d.x_range is not None and d.y_range is not None and d.grid is None:
        d.grid = st.Density2D(
            d.x_range, d.y_range, d.spec.nx, d.spec.ny, log_x=d.spec.log_x, log_y=d.spec.log_y
        )


def _fine_hist(
    h: _HistAcc, lo: float | int, hi: float | int
) -> st.FixedHistogram | st.IntHistogram:
    if h.integer:
        low, high = math.floor(lo), math.ceil(hi)
        return st.IntHistogram(int(low), int(max(low, high)))
    return st.FixedHistogram(float(lo), float(hi))


def _scan_units(state: ScanState, *, first: bool) -> list[_Unit]:
    """The units of a pass: one per group (a joint unit for a density, whose pairs need both
    columns at once); a second pass covers only the histogram's or density's groups."""
    groups = state.groups
    if first:
        wanted = set(range(len(state.refs)))
    else:
        wanted = set()
        if state.hist is not None:
            wanted.add(state.hist.ref)
        if state.density is not None:
            wanted |= {state.density.x, state.density.y} - {_ROWS}
    ids = [i for i, g in enumerate(groups) if wanted & set(g.refs)]
    density_now = state.density is not None and state.density.grid is not None
    fill_rows = state.fill_rows if first else 0
    if density_now and len(ids) > 1:
        return [_make_unit(ids, groups, 0, state.n, fill_rows)]
    return [_make_unit([g], groups, 0, state.n, fill_rows) for g in ids]


def _first_pass(state: ScanState) -> bool:
    return state.pass_no == 1


def _feed_scan(
    state: ScanState, a: int, b: int, views: dict[int, NDArray[Any] | None], group_refs: list[int]
) -> None:
    """Feed rows ``[a, b)`` of the given refs (raw window views) in compute slices."""
    first = _first_pass(state)
    d = state.density
    density_live = d is not None and d.grid is not None
    step = DENSITY_SLICE if density_live else SCAN_COMPUTE_SLICE
    for s in range(a, b, step):
        e = min(b, s + step)
        aggs: dict[int, NDArray[Any]] = {}
        for ri in group_refs:
            aggs[ri] = _agg_slice(state.refs[ri], views[ri], s - a, e - a)
        for ri, agg in aggs.items():
            _feed_values(state, ri, s, agg, first=first)
        if density_live and d is not None and d.grid is not None and d.y in aggs:
            if d.x == _ROWS:
                d.grid.update(np.arange(s, e, dtype=np.float64), aggs[d.y])
            elif d.x in aggs:
                d.grid.update(aggs[d.x], aggs[d.y])


def _feed_values(state: ScanState, ri: int, row: int, agg: NDArray[Any], *, first: bool) -> None:
    """One compute slice of one column into the accumulators of the current pass."""
    if first:
        t = state.tracks[ri]
        if t.builder is not None:
            t.builder.feed(agg)
        t.moments.update(agg)
        if t.mono is not None:
            t.mono.update(agg, row)
        d = state.density
        if d is not None and d.grid is None and ri in (d.x, d.y):
            log = d.spec.log_x if ri == d.x else d.spec.log_y
            if log:
                _track_positive(t, agg)
    h = state.hist
    if h is not None and ri == h.ref:
        if h.fine is not None:
            h.fine.update(agg)
            if agg.dtype.kind == "f":
                lo, hi = agg.min(), agg.max()
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    h.posinf += int(np.count_nonzero(np.isposinf(agg)))
                    h.neginf += int(np.count_nonzero(np.isneginf(agg)))
        elif h.adaptive is not None and first:
            h.adaptive.update(agg)


def _track_positive(t: _Track, agg: NDArray[Any]) -> None:
    with np.errstate(invalid="ignore"):
        pos = agg[agg > 0]
    if pos.shape[0] == 0:
        return
    lo, hi = float(pos.min()), float(pos.max())
    t.minpos = lo if t.minpos is None else min(t.minpos, lo)
    t.maxpos = hi if t.maxpos is None else max(t.maxpos, hi)


def _feed_constants(state: ScanState, r0: int, count: int, ref_ids: Sequence[int]) -> None:
    """``count`` rows from ``r0`` that hold their fill value, by arithmetic."""
    first = _first_pass(state)
    d = state.density
    for ri in ref_ids:
        r = state.refs[ri]
        value = r.fill_value
        if value is None:
            raise TinyH5Error(f"'{r.ref.path}' has rows without a defined value.")
        item = value.item()
        if first:
            t = state.tracks[ri]
            if t.builder is not None:
                t.builder.feed_constant(count, value)
            t.moments.update_constant(count, value)
            if t.mono is not None:
                t.mono.update_constant(count, value, r0)
            if d is not None and d.grid is None and ri in (d.x, d.y):
                log = d.spec.log_x if ri == d.x else d.spec.log_y
                if log:
                    _track_positive(t, np.asarray(value).reshape(1))
        h = state.hist
        if h is not None and ri == h.ref:
            if h.fine is not None:
                h.fine.update_constant(count, item)  # an int64 NAT counts as NaN
                if isinstance(item, float) and math.isinf(item):
                    if item > 0:
                        h.posinf += count
                    else:
                        h.neginf += count
            elif h.adaptive is not None and first and _finite_item(item):
                key = float(item)
                h.constants[key] = h.constants.get(key, 0) + count
    if d is not None and d.grid is not None and d.x == _ROWS and d.y in ref_ids:
        fill = state.refs[d.y].fill_value
        if fill is not None:
            d.grid.update_rows(r0, count, fill.item())  # an int64 NAT is not finite
    elif d is not None and d.grid is not None and d.x in ref_ids and d.y in ref_ids:
        fx, fy = state.refs[d.x].fill_value, state.refs[d.y].fill_value
        if fx is not None and fy is not None:
            d.grid.update_constant(count, fx.item(), fy.item())  # an int64 NAT is not finite


def _record_bytes(state: ScanState) -> int:
    """Bytes one emitted record takes while a fill step runs (the records, their concatenation
    and the compact delta)."""
    item = max((r.agg.itemsize for r in state.refs), default=8)
    records = _RECORD_INT_BYTES + 4 * item
    return 2 * records + 4 * item + 3 * 8 + 4 * 8


def _reserve_fill_step(state: ScanState, rows: int, columns: int) -> int:
    """Reserve the records a fill step of ``rows`` rows may emit for ``columns`` pyramids and
    return the rows reserved: fewer (halved until they fit) when memory is short, since fill
    steps are arithmetic and smaller ones only take more steps. Refused like a reservation
    when even one row's records do not fit."""
    per_record = _record_bytes(state) * max(1, columns)
    emit_from = state.emit_from
    allowance = state.spec.allow_temporary_budget
    while True:
        extra = dm.PyramidBuilder.records_emitted(rows, emit_from) * per_record
        if _grow(state.lease, state.budget, extra, allowance):
            state.step_bytes = extra
            return rows
        if rows <= 1:
            available = state.budget.available(READ_SCRATCH, borrow=True)
            error = BudgetExceededError(extra, available, account=READ_SCRATCH)
            error.required_raise = max(1, extra - available)
            error.detail = f"plot scan records: {fmt_bytes(extra)}"
            raise error
        rows = max(1, rows // 2)


def scan_step(
    state: ScanState, slicer: Slicer, handle: FileHandle, *, check: Callable[[], None]
) -> bool:
    """One segment of the scan (rule 32): one read window of one read group (one window of
    every group of a density), or one fill segment. ``False`` when every pass is done (the
    result is then ready); generators opened by the step are closed by it. Deltas of the file
    levels go to the sink at the end of the step: an ``OSError`` of the sink propagates, the
    scan stays consistent and may go on after :func:`detach_sink`."""
    if state.closed:
        raise ValueError("the scan was closed")
    if state.finished:
        return False
    to_sink: list[dm.PyramidLevel] = []
    try:
        more = _scan_segment(state, slicer, handle, check, to_sink)
        _write_sink(state, to_sink)
    finally:
        if state.step_bytes:  # a fill step's records: held until the sink took them
            state.step_bytes = 0
            state.lease.shrink(state.temp_bytes)
    return more


def _scan_segment(
    state: ScanState,
    slicer: Slicer,
    handle: FileHandle,
    check: Callable[[], None],
    to_sink: list[dm.PyramidLevel],
) -> bool:
    unit = _pick(state.units)
    while unit is None:
        if not _end_pass(state, to_sink):
            return False
        unit = _pick(state.units)
    seg = _next_segment(unit)
    if seg is None:  # cannot happen: _pick returned a unit with a next row
        return True
    r0, r1, read = seg
    in_unit = {ri for g in unit.groups for ri in state.groups[g].refs}
    ref_ids = [ri for ri in _pass_refs(state) if ri in in_unit]
    if not bool(read.any()):
        if _first_pass(state) and state.spec.pyramid:
            r1 = r0 + _reserve_fill_step(state, r1 - r0, len(ref_ids))
        _feed_constants(state, r0, r1 - r0, ref_ids)
        _take_deltas(state, to_sink)
    else:

        def consume(a: int, b: int, views: dict[int, NDArray[Any] | None]) -> None:
            _feed_scan(state, a, b, views, ref_ids)

        _read_window(
            slicer,
            handle,
            state.groups,
            unit.groups,
            read,
            r0,
            r1,
            check=check,
            use_cache=False,
            allowance=state.spec.allow_temporary_budget,
            consume=consume,
        )
        _take_deltas(state, to_sink)
    unit.row = r1
    if _pick(state.units) is None:
        return _end_pass(state, to_sink)
    return True


def _pass_refs(state: ScanState) -> list[int]:
    """The columns the current pass feeds: all of them in pass 1, the histogram's or the
    density's in pass 2."""
    if _first_pass(state):
        return list(range(len(state.refs)))
    out: list[int] = []
    if state.hist is not None:
        out.append(state.hist.ref)
    if state.density is not None:
        out += [ri for ri in (state.density.x, state.density.y) if ri != _ROWS]
    return out


def _take_deltas(state: ScanState, to_sink: list[dm.PyramidLevel]) -> None:
    """Move the builders' new records to the pending UI deltas and the sink's queue."""
    for ri, t in enumerate(state.tracks):
        if t.builder is None:
            continue
        for delta in t.builder.take_deltas():
            if delta.count == 0:
                continue
            if delta.level in t.pending:
                t.pending[delta.level].append(delta)
            if ri == state.sink_ref and state.sink is not None and delta.level in state.file_levels:
                to_sink.append(delta)


def _write_sink(state: ScanState, to_sink: list[dm.PyramidLevel]) -> None:
    sink = state.sink
    if sink is None or not to_sink:
        return
    while to_sink:
        sink.write(to_sink.pop(0))


def _end_pass(state: ScanState, to_sink: list[dm.PyramidLevel]) -> bool:
    """Finish the current pass; start the next one (``True``) or finish the scan (``False``)."""
    if state.pass_no == 1:
        for t in state.tracks:
            if t.builder is not None:
                t.builder.finish()
        _take_deltas(state, to_sink)
        state.pass1_done = True
    if state.pass_no < state.passes:
        state.pass_no += 1
        _start_second(state)
        state.units = _scan_units(state, first=False)
        return True
    state.finished = True
    state.units = []
    return False


def _start_second(state: ScanState) -> None:
    """Create the histogram and density of pass 2 from pass 1's ranges."""
    h = state.hist
    if h is not None and h.fine is None:
        m = state.tracks[h.ref].moments
        lo: float | int = 0 if m.vmin is None else m.vmin
        hi: float | int = 0 if m.vmax is None else m.vmax
        h.known = (lo, hi)
        h.fine = _fine_hist(h, lo, hi)
        h.adaptive = None
        h.constants = {}
    d = state.density
    if d is not None and d.grid is None:
        if d.x_range is None:  # never for the row index (_rows_range)
            d.x_range = _pass_range(state.tracks[d.x], log=d.spec.log_x)
        if d.y_range is None:
            d.y_range = _pass_range(state.tracks[d.y], log=d.spec.log_y)
        _start_known(state)


def _pass_range(t: _Track, *, log: bool) -> tuple[float, float]:
    if log:
        if t.minpos is None or t.maxpos is None:
            return (0.0, 1.0)
        return (math.log10(t.minpos), math.log10(t.maxpos))
    m = t.moments
    if m.vmin is None or m.vmax is None:
        return (0.0, 1.0)
    return (float(m.vmin), float(m.vmax))


def _join(
    level: int, n: int, j0: int, dtype: np.dtype[Any], parts: list[dm.PyramidLevel]
) -> dm.PyramidLevel:
    """The pending deltas of one level as one delta from record ``j0`` (empty when none)."""
    if len(parts) == 1:
        return parts[0]
    names = ("vmin", "vmax", "first", "last", "imin_off", "imax_off", "nbad")
    if not parts:
        od = dm.offset_dtype(level)
        arrays = [np.empty(0, dtype=dtype if k < 4 else od) for k in range(7)]
    else:
        arrays = [np.concatenate([getattr(p, name) for p in parts]) for name in names]
    return dm.PyramidLevel(level, n, j0, *arrays)


def _deltas(state: ScanState) -> tuple[tuple[dm.PyramidLevel, ...], ...]:
    out: list[tuple[dm.PyramidLevel, ...]] = []
    for ri, t in enumerate(state.tracks):
        if t.builder is None:
            out.append(())
            continue
        dtype = state.refs[ri].agg
        levels: list[dm.PyramidLevel] = []
        for lv in state.ui_levels:
            parts = t.pending[lv]
            t.pending[lv] = []
            joined = _join(lv, state.n, t.taken[lv], dtype, parts)
            t.taken[lv] += joined.count
            levels.append(joined)
        out.append(tuple(levels))
    return tuple(out)


def _monotonic(state: ScanState) -> tuple[Sortedness | None, int | None]:
    if state.x_ref is None:
        return None, None
    mono = state.tracks[state.x_ref].mono
    if mono is None:
        return None, None
    return mono.sorted, mono.first_break_row


def _hist_snapshot(state: ScanState) -> HistSnapshot | None:
    h = state.hist
    if h is None:
        return None
    if h.fine is not None:
        fine = h.fine
        if isinstance(fine, st.IntHistogram):
            below, above = fine.below, fine.above
            n_inf = 0
            n_nan = fine.nan
            width = fine.width
            integer = True
        else:
            below, above = fine.below - h.neginf, fine.above - h.posinf
            n_inf = h.posinf + h.neginf
            n_nan = fine.nan
            width = 0
            integer = False
        counts = fine.counts.copy()
        return HistSnapshot(
            counts=counts,
            lo=fine.lo,
            hi=fine.hi,
            integer=integer,
            width=width,
            n_finite=int(counts.sum()) + below + above,
            n_nan=n_nan,
            n_inf=n_inf,
            below=below,
            above=above,
            exact=True,
        )
    if h.adaptive is None:
        return None
    m = state.tracks[h.ref].moments
    if m.vmin is None or m.vmax is None:
        return None
    lo, hi = float(m.vmin), float(m.vmax)
    _, shares = h.adaptive.rebin(lo, hi, st.FINE_BINS)
    counts = np.rint(shares).astype(np.int64)
    if h.constants:
        extra = st.FixedHistogram(lo, hi)
        for value, count in h.constants.items():
            extra.update_constant(count, value)
        counts += extra.counts
        lo, hi = extra.lo, extra.hi
    return HistSnapshot(
        counts=counts,
        lo=lo,
        hi=hi,
        integer=False,
        width=0,
        n_finite=m.n,
        n_nan=m.n_nan,
        n_inf=m.n_posinf + m.n_neginf,
        below=0,
        above=0,
        exact=False,
    )


def _density_snapshot(state: ScanState) -> DensitySnapshot | None:
    d = state.density
    if d is None or d.grid is None:
        return None
    g = d.grid
    return DensitySnapshot(
        counts=g.snapshot(),
        x_range=g.x_range,
        y_range=g.y_range,
        log_x=g.log_x,
        log_y=g.log_y,
        n_in=g.n_in,
        n_dropped=g.n_dropped,
        n_nonpositive=g.n_nonpositive,
        exact=True,
    )


def scan_partial(state: ScanState, *, now: float) -> ScanPartial | None:
    """The scan's progress when its cadence is due (``now``: ``time.monotonic()``; due every
    ``spec.partial_ms`` since the plan or the last partial, so ``partial_ms=0`` gives one per
    call): the rows of the current pass, the new records of the UI levels per column (one delta
    per level from ``ui_from`` up, possibly empty), the statistics so far, the X column's
    sortedness, and a histogram or density snapshot when their own cadence is due. ``None``
    when nothing is due. The sink is touched first (its ``OSError`` propagates, and the pending
    records stay for the next partial)."""
    if state.closed:
        return None
    if (now - state.last_partial) * 1000.0 < state.spec.partial_ms:
        return None
    state.last_partial = now
    if state.sink is not None:
        state.sink.touch()
    hist = density = None
    if (now - state.last_hist) * 1000.0 >= state.spec.hist_ms:
        hist = _hist_snapshot(state)
        if hist is not None:
            state.last_hist = now
    if (now - state.last_density) * 1000.0 >= state.spec.density_ms:
        density = _density_snapshot(state)
        if density is not None:
            state.last_density = now
    sorted_, break_row = _monotonic(state)
    spec = state.spec
    done = state.n if state.finished else _rows_done(state.units)
    return ScanPartial(
        view=spec.view,
        gen=spec.gen,
        path=spec.path,
        scan_id=spec.scan_id,
        rows_done=done,
        rows_total=state.n,
        pass_no=min(state.pass_no, state.passes),
        passes=state.passes,
        deltas=_deltas(state),
        stats=tuple(t.moments.result(rows=state.n, exact=state.pass1_done) for t in state.tracks),
        monotonic=sorted_,
        first_break_row=break_row,
        hist=hist,
        density=density,
        pid=os.getpid(),
    )


def scan_result(state: ScanState) -> ScanResult:
    """The end of a finished scan: the remaining deltas, exact statistics, the X column's
    sortedness and the final histogram or density. ``cache_path`` is ``None``: the worker
    replaces it (``dataclasses.replace``) once it committed the sink's file."""
    if not state.finished:
        raise ValueError("the scan has not finished")
    if state.closed:
        raise ValueError("the scan was closed")
    sorted_, break_row = _monotonic(state)
    spec = state.spec
    return ScanResult(
        view=spec.view,
        gen=spec.gen,
        path=spec.path,
        scan_id=spec.scan_id,
        deltas=_deltas(state),
        stats=tuple(t.moments.result(rows=state.n, exact=True) for t in state.tracks),
        monotonic=sorted_,
        first_break_row=break_row,
        hist=_hist_snapshot(state),
        density=_density_snapshot(state),
        cache_path=None,
        rows_done=state.n,
        elapsed_ms=(time.monotonic() - state.started) * 1000.0,
    )


def sink_header(state: ScanState) -> tuple[st.ColumnStats, Mapping[str, object]]:
    """What the sink's file header records (``PyramidWriter.finish``): the statistics of the
    sink's column and its sortedness ``{"sorted": ..., "first_break_row": ...}`` (``sorted``
    is ``None`` for a column that cannot be an X axis)."""
    t = state.tracks[state.sink_ref]
    stats = t.moments.result(rows=state.n, exact=state.pass1_done)
    if t.mono is None:
        return stats, {"sorted": None, "first_break_row": None}
    return stats, {"sorted": t.mono.sorted, "first_break_row": t.mono.first_break_row}


def detach_sink(state: ScanState) -> None:
    """Stop writing to the sink (the worker aborted its writer after an ``OSError``)."""
    state.sink = None


def close_scan(state: ScanState) -> None:
    """Release the scan's reservations and accumulators. Idempotent; any thread that owns it."""
    state.closed = True
    state.lease.release()
    state.units = []
    state.sink = None
    for t in state.tracks:
        t.builder = None
        t.pending = {lv: [] for lv in t.pending}
    if state.hist is not None:
        state.hist.fine = None
        state.hist.adaptive = None
    if state.density is not None:
        state.density.grid = None


# ------------------------------------------------------------------------------ range M4
@dataclass(slots=True, eq=False)
class _YTrack:
    """Range M4 by X of one Y column: finished records, the open (last) record and its bucket."""

    parts: list[dm.BucketRecords] = field(default_factory=list)
    carry: dm.BucketRecords | None = None
    carry_id: int = -1


@dataclass(slots=True, eq=False)
class RangeState:
    """The exact M4 of one view in progress (opaque to callers; rule 42). Created by
    :func:`plan_range`; one thread at a time."""

    spec: RangeSpec | ViewRequest
    n: int
    ys: list[_Ref]
    x: _Ref | None
    y_axes: tuple[AxisSpec, ...]
    x_axis: AxisSpec | None
    groups: list[_Group]
    units: list[_Unit]
    edges: IntArray  # row-index X: the bucket edges
    accs: list[dm.M4Accumulator]  # row-index X
    tracks: list[_YTrack]  # X column
    x_carry: float | None
    x_dec: bool | None
    cand_rows: list[IntArray]
    cand_x: list[FloatArray]
    use_cache: bool
    lease: BudgetLease
    lead_bad: int = 0  # rows read before the first finite X (they take its position)
    finished: bool = False
    closed: bool = False


def plan_range(
    slicer: Slicer,
    handle: FileHandle,
    spec: RangeSpec | ViewRequest,
    *,
    columns: Sequence[ColumnSpec],
    axes: Sequence[AxisSpec],
    rows: tuple[int, int] | None = None,
) -> RangeState:
    """Plan the raw M4 of a view (3.6 #6, #8) on its ``PixelGrid``: by row index when
    ``spec.x`` is ``None`` (edges of ``decimate.pixel_edges``), else by the X column's values
    (edges per block from ``pixel_edges_by_x``, non-finite X filled forward [CS3]; a row whose X
    is not finite has no position: its Y is left out of the bucket's extremes and counted in its
    ``nbad``, so the line breaks there). ``columns`` and ``axes`` describe ``spec.refs`` then
    ``spec.x`` (one entry each; ``columns`` may also be one dataset's specs, found by member
    path). Rows ``[i0, i1)`` are read, only ``rows`` when given (``Served.unresolved``). A
    ``ViewRequest`` (I/O thread) reads through the block cache, a ``RangeSpec`` (worker) does
    not."""
    refs = list(spec.refs)
    if not refs:
        raise ValueError("a view needs at least one series")
    if not spec.x1 >= spec.x0:
        raise ValueError(f"a view range needs x0 <= x1, not {spec.x0!r}, {spec.x1!r}")
    all_refs = [*refs, *([spec.x] if spec.x is not None else [])]
    if len(axes) != len(all_refs):
        raise ValueError(f"plan_range needs {len(all_refs)} axes (the series, then X)")
    specs = [_spec_for(ref, columns, i) for i, ref in enumerate(all_refs)]
    resolved, infos, fills = _resolve(slicer, handle, all_refs, specs, None)
    n = resolved[0].n
    for r in resolved:
        if r.n != n:
            raise TinyH5Error(_LENGTH_MESSAGE.format(path=r.ref.path, m=r.n, n=n))
    use_cache = isinstance(spec, ViewRequest)
    groups = _build_groups(resolved, infos, fills, unchunked_target=SCAN_STEP_BYTES)
    lo = max(0, min(spec.i0, n))
    hi = max(lo, min(spec.i1, n)) if spec.grid.columns else lo  # nothing is painted
    if rows is not None:
        lo = max(lo, rows[0])
        hi = max(lo, min(hi, rows[1]))
    ys = resolved[: len(refs)]
    x = resolved[len(refs)] if spec.x is not None else None
    edges = np.empty(0, dtype=np.int64)
    accs: list[dm.M4Accumulator] = []
    if x is None:
        e = dm.pixel_edges(spec.x0, spec.x1, spec.grid, n)
        if e.shape[0]:
            e = np.unique(np.clip(e, lo, hi))
        edges = e if e.shape[0] >= 2 else np.empty(0, dtype=np.int64)
        accs = [dm.M4Accumulator(edges, r.agg) for r in ys]
        if edges.shape[0] >= 2:
            lo, hi = int(edges[0]), int(edges[-1])
        else:
            hi = lo
    buckets = max(1, spec.grid.columns + 1)
    item = max(r.agg.itemsize for r in resolved)
    per_bucket = (_RECORD_INT_BYTES + 4 * item + 1) * len(ys) + 4 * 16
    temp = SCAN_TEMP_FACTOR * SCAN_COMPUTE_SLICE * _SLICE_ITEM_BYTES + buckets * per_bucket
    lease = _reserve(slicer.budget, temp, spec.allow_temporary_budget, "plot view temporaries")
    if x is None:
        units = [_make_unit([g], groups, lo, hi, 0) for g in range(len(groups))]
    else:
        units = [_make_unit(list(range(len(groups))), groups, lo, hi, 0)]
    return RangeState(
        spec=spec,
        n=n,
        ys=ys,
        x=x,
        y_axes=tuple(axes[: len(refs)]),
        x_axis=axes[len(refs)] if x is not None else None,
        groups=groups,
        units=units,
        edges=edges,
        accs=accs,
        tracks=[_YTrack() for _ in ys],
        x_carry=None,
        x_dec=None,
        cand_rows=[],
        cand_x=[],
        use_cache=use_cache,
        lease=lease,
    )


def range_step(
    state: RangeState, slicer: Slicer, handle: FileHandle, *, check: Callable[[], None]
) -> bool:
    """One segment of the view's rows (rule 32); ``False`` once every row is done (the points
    are then ready). Generators opened by the step are closed by it."""
    if state.closed:
        raise ValueError("the view was closed")
    if state.finished:
        return False
    unit = _pick(state.units)
    if unit is None:
        state.finished = True
        return False
    seg = _next_segment(unit)
    if seg is None:
        return True
    r0, r1, read = seg
    if not bool(read.any()):
        _range_constants(state, r0, r1)
    else:

        def consume(a: int, b: int, views: dict[int, NDArray[Any] | None]) -> None:
            _range_feed(state, a, b, views, unit)

        _read_window(
            slicer,
            handle,
            state.groups,
            unit.groups,
            read,
            r0,
            r1,
            check=check,
            use_cache=state.use_cache,
            allowance=state.spec.allow_temporary_budget,
            consume=consume,
        )
    unit.row = r1
    if _pick(state.units) is None:
        state.finished = True
        return False
    return True


def _range_feed(
    state: RangeState, a: int, b: int, views: dict[int, NDArray[Any] | None], unit: _Unit
) -> None:
    refs_here = {ri for g in unit.groups for ri in state.groups[g].refs}
    ny = len(state.ys)
    for s in range(a, b, SCAN_COMPUTE_SLICE):
        e = min(b, s + SCAN_COMPUTE_SLICE)
        if state.x is None:
            for t, (r, acc) in enumerate(zip(state.ys, state.accs, strict=True)):
                if t in refs_here:
                    acc.feed(s, _agg_slice(r, views[t], s - a, e - a))
            continue
        x, x_axis = state.x, state.x_axis
        if x_axis is None:
            raise ValueError("a view by X needs the X column's axis")
        xc = _to_coords(_agg_slice(x, views[ny], s - a, e - a), x_axis)
        ys = [_agg_slice(r, views[t], s - a, e - a) for t, r in enumerate(state.ys)]
        _x_slice(state, s, xc, ys)


def _x_bucket(state: RangeState, xc: float, dec: bool) -> int | None:
    """The bucket (boundary interval) of the plot coordinate ``xc``; ``None`` outside."""
    spec = state.spec
    e = dm.pixel_edges_by_x(
        np.array([xc], dtype=np.float64), 0, spec.x0, spec.x1, spec.grid, decreasing=dec
    )
    k = e.shape[0] - 1
    hits = np.flatnonzero((e[:-1] == 0) & (e[1:] == 1))
    if hits.shape[0] == 0:
        return None
    j = int(hits[0])
    return k - 1 - j if dec else j


def _x_slice(state: RangeState, a: int, xc: FloatArray, ys: Sequence[NDArray[Any]]) -> None:
    """Rows ``[a, a + len(xc))`` of a view by X: per Y, the M4 of each bucket over the rows
    whose X is finite, merged with the bucket the previous slice left open."""
    spec = state.spec
    m = xc.shape[0]
    bad = ~np.isfinite(xc)
    good_idx = np.flatnonzero(~bad)
    prev = state.x_carry
    lead = 0
    if prev is None:  # rows before the first finite X take its position (fill_forward)
        if good_idx.shape[0] == 0:
            state.lead_bad += m
            return
        lead, state.lead_bad = state.lead_bad, 0
    xf = dm.fill_forward(xc, carry=prev)
    if good_idx.shape[0]:
        first, last = float(xc[good_idx[0]]), float(xc[good_idx[-1]])
        if state.x_dec is None:
            if prev is not None and first != prev:
                state.x_dec = first < prev
            elif last != first:
                state.x_dec = last < first
        state.x_carry = last
    dec = bool(state.x_dec)
    e = dm.pixel_edges_by_x(xf, a, spec.x0, spec.x1, spec.grid, decreasing=dec)
    k = e.shape[0] - 1
    if k < 1:
        return
    lo, hi = int(e[0]), int(e[-1])
    if hi <= lo:
        return
    inner = bad[lo - a : hi - a]
    if bool(inner.any()):
        step = np.diff(inner.astype(np.int8), prepend=np.int8(0), append=np.int8(0))
        run_lo = np.flatnonzero(step == 1).astype(np.int64) + lo
        run_hi = np.flatnonzero(step == -1).astype(np.int64) + lo
    else:
        run_lo = run_hi = np.empty(0, dtype=np.int64)
    cut = e[(e > lo) & (e < hi)]
    seg = np.unique(np.concatenate([np.array([lo, hi], np.int64), cut, run_lo, run_hi]))
    jr = np.searchsorted(e, run_lo, side="right") - 1
    run_ids = (k - 1 - jr) if dec else jr
    run_len = run_hi - run_lo
    if lead:
        j0 = int(np.searchsorted(e, a + int(good_idx[0]), side="right")) - 1
        if 0 <= j0 < k:
            run_ids = np.concatenate([np.array([k - 1 - j0 if dec else j0], np.int64), run_ids])
            run_len = np.concatenate([np.array([lead], np.int64), run_len])
    for t, y in enumerate(ys):
        rec = dm.aggregate(y[lo - a : hi - a], lo, seg)
        j = np.searchsorted(e, rec.start, side="right") - 1
        ids = ((k - 1 - j) if dec else j).astype(np.int64)
        good = ~bad[rec.start - a]
        _merge_track(state.tracks[t], _take(rec, good), ids[good], run_ids, run_len, dec)
        _candidates(state, state.tracks[t], a, m, xf)


def _merge_track(  # noqa: PLR0917
    track: _YTrack,
    rec: dm.BucketRecords,
    ids: IntArray,
    run_ids: IntArray,
    run_len: IntArray,
    dec: bool,
) -> None:
    """Merge one slice's records (bucket ``ids``, monotone) into ``track``; add the rows whose X
    is not finite (``run_ids``/``run_len``) to their bucket's ``nbad``."""
    parts: list[dm.BucketRecords] = []
    id_parts: list[IntArray] = []
    if track.carry is not None:
        parts.append(track.carry)
        id_parts.append(np.array([track.carry_id], dtype=np.int64))
    if rec.n:
        parts.append(rec)
        id_parts.append(ids)
    if not parts:
        return
    allrec = parts[0] if len(parts) == 1 else dm.BucketRecords.concat(parts)
    allids = id_parts[0] if len(id_parts) == 1 else np.concatenate(id_parts)
    heads = np.flatnonzero(allids[1:] != allids[:-1]) + 1
    offsets = np.concatenate([np.array([0], np.int64), heads, np.array([allrec.n], np.int64)])
    merged = dm.merge_groups(allrec, offsets)
    mids = allids[offsets[:-1]]
    nbad = merged.nbad.copy()
    if run_ids.shape[0]:
        key = -mids if dec else mids
        rkey = -run_ids if dec else run_ids
        pos = np.searchsorted(key, rkey)
        ok = pos < key.shape[0]
        ok[ok] = key[pos[ok]] == rkey[ok]
        p = pos[ok]
        lens = run_len[ok]
        if p.shape[0]:
            heads_p = np.flatnonzero(np.diff(p, prepend=np.int64(-1)) != 0)
            nbad[p[heads_p]] += np.add.reduceat(lens, heads_p)
    merged = _with_nbad(merged, nbad)
    count = merged.n
    if count > 1:
        track.parts.append(merged.take(0, count - 1))
    track.carry = merged.take(count - 1, count)
    track.carry_id = int(mids[-1])


def _candidates(state: RangeState, track: _YTrack, a: int, m: int, xf: FloatArray) -> None:
    """Keep the X of the rows the open and new records point at that lie in this slice."""
    recs = [*track.parts[-1:], *([track.carry] if track.carry is not None else [])]
    if not recs:
        return
    rows = np.concatenate(
        [
            np.concatenate([r.start, r.stop - 1, r.imin[r.imin >= 0], r.imax[r.imax >= 0]])
            for r in recs
        ]
    )
    inside = (rows >= a) & (rows < a + m)
    if bool(inside.any()):
        picked = rows[inside]
        state.cand_rows.append(picked)
        state.cand_x.append(xf[picked - a].astype(np.float64))


def _range_constants(state: RangeState, r0: int, r1: int) -> None:
    """Rows ``[r0, r1)`` where every column holds its fill value."""
    count = r1 - r0
    if state.x is None:
        for r, acc in zip(state.ys, state.accs, strict=True):
            if r.fill_value is None:
                raise TinyH5Error(f"'{r.ref.path}' has rows without a defined value.")
            acc.feed_constant(r0, count, r.fill_value)
        return
    x, x_axis = state.x, state.x_axis
    if x_axis is None:
        raise ValueError("a view by X needs the X column's axis")
    if x.fill_value is None:
        raise TinyH5Error(f"'{x.ref.path}' has rows without a defined value.")
    xc = float(_to_coords(np.asarray(x.fill_value).reshape(1), x_axis)[0])
    dec = bool(state.x_dec)
    if not math.isfinite(xc):
        carry = state.x_carry
        if carry is None:
            state.lead_bad += count
            return
        bucket = _x_bucket(state, carry, dec)
        for t in state.tracks:
            if t.carry is not None and bucket is not None and t.carry_id == bucket:
                t.carry = _with_nbad(t.carry, t.carry.nbad + np.int64(count))
        return
    prev = state.x_carry
    if state.x_dec is None and prev is not None and xc != prev:
        state.x_dec = xc < prev
        dec = bool(state.x_dec)
    state.x_carry = xc
    bucket = _x_bucket(state, xc, dec)
    if bucket is None:
        return
    empty = np.empty(0, dtype=np.int64)
    for r, t in zip(state.ys, state.tracks, strict=True):
        if r.fill_value is None:
            raise TinyH5Error(f"'{r.ref.path}' has rows without a defined value.")
        rec = dm.const_records(np.array([r0, r1], dtype=np.int64), r.fill_value, r.agg)
        _merge_track(t, rec, np.array([bucket], dtype=np.int64), empty, empty, dec)
        rows = np.array([r0, r1 - 1], dtype=np.int64)
        state.cand_rows.append(rows)
        state.cand_x.append(np.full(2, xc, dtype=np.float64))


def range_points(state: RangeState) -> tuple[dm.LinePoints, ...]:
    """The points of the view per Y column (``line_points`` of its M4 records): x and y in
    linear plot coordinates (``to_coords`` of each series' axis; rows for the row index), x the
    stored X of each point's row (all exact), in non-decreasing x (a decreasing X is served
    reversed)."""
    if not state.finished:
        raise ValueError("the view has not been read yet")
    out: list[dm.LinePoints] = []
    lookup = None if state.x is None else _XLookup(state.cand_rows, state.cand_x)
    for t, r in enumerate(state.ys):
        axis = state.y_axes[t]

        def y_of(values: NDArray[Any], axis: AxisSpec = axis) -> FloatArray:
            return _to_coords(values, axis)

        if state.x is None:
            rec = state.accs[t].result()
        else:
            track = state.tracks[t]
            parts = [*track.parts, *([track.carry] if track.carry is not None else [])]
            rec = dm.BucketRecords.concat(parts) if parts else dm.BucketRecords.empty(r.agg)
        pts = dm.line_points(rec, x_of_rows=lookup, y_of_values=y_of)
        if state.x is not None and state.x_dec:
            pts = dm.LinePoints(
                pts.x[::-1].copy(),
                pts.y[::-1].copy(),
                pts.rows[::-1].copy(),
                pts.values[::-1].copy(),
                pts.x_exact[::-1].copy(),
            )
        out.append(pts)
    return tuple(out)


class _XLookup:
    """``x_of_rows`` of a view by X: the stored X (plot coordinates) of the rows the records
    point at, kept while they were read; every x is exact."""

    __slots__ = ("_rows", "_x")

    def __init__(self, rows: Sequence[IntArray], xs: Sequence[FloatArray]) -> None:
        if rows:
            rows_u, first = np.unique(np.concatenate(rows), return_index=True)
            self._rows: IntArray = rows_u.astype(np.int64)
            self._x: FloatArray = np.concatenate(xs)[first].astype(np.float64)
        else:
            self._rows = np.empty(0, dtype=np.int64)
            self._x = np.empty(0, dtype=np.float64)

    def __call__(self, rows: IntArray) -> tuple[FloatArray, BoolArray]:
        exact = np.ones(rows.shape[0], dtype=np.bool_)
        if self._rows.shape[0] == 0:
            return np.full(rows.shape[0], np.nan, dtype=np.float64), exact
        idx = np.clip(np.searchsorted(self._rows, rows), 0, self._rows.shape[0] - 1)
        xs = np.where(self._rows[idx] == rows, self._x[idx], np.nan).astype(np.float64)
        return xs, exact


def close_range(state: RangeState) -> None:
    """Release the view's reservation and records. Idempotent."""
    state.closed = True
    state.lease.release()
    state.units = []
    state.accs = []
    state.tracks = []
    state.cand_rows = []
    state.cand_x = []


# ------------------------------------------------------------------------------ coarse preview
@dataclass(slots=True, eq=False)
class _Stream:
    """The read spans of one read group: within its written runs, cut at the chunk grid
    (batched for small chunks) or in 1 MiB windows."""

    group: int
    runs: IntArray
    span_rows: int
    cum: IntArray  # spans before each run (cumulative)
    total: int
    order: _SpreadOrder

    def span(self, k: int) -> tuple[int, int]:
        run = int(np.searchsorted(self.cum, k, side="right"))
        before = int(self.cum[run - 1]) if run else 0
        r0 = int(self.runs[run, 0]) + (k - before) * self.span_rows
        return r0, min(r0 + self.span_rows, int(self.runs[run, 1]))


@dataclass(slots=True, eq=False)
class CoarseState:
    """The coarse preview of one request in progress (opaque to callers; rule 42). Created by
    :func:`plan_coarse`; the I/O thread only. ``spans_total``, ``spans_read``, ``rows_read`` and
    ``skipped`` are what ``CoarseDone`` reports."""

    request: CoarseRequest
    refs: list[_Ref]
    groups: list[_Group]
    streams: list[_Stream]
    constants: list[tuple[int, int, int]]  # (group, r0, r1): fill runs, returned first
    lease: BudgetLease
    next_constant: int = 0
    next_stream: int = 0
    spans_total: int = 0
    spans_read: int = 0
    rows_read: int = 0
    skipped: int = 0
    closed: bool = False

    @property
    def done(self) -> bool:
        return self.closed or (
            self.next_constant >= len(self.constants)
            and all(s.order.produced >= s.total for s in self.streams)
        )


def plan_coarse(
    slicer: Slicer,
    handle: FileHandle,
    request: CoarseRequest,
    *,
    columns: Sequence[Sequence[ColumnSpec]],
    fills: Sequence[FillRuns | None],
) -> CoarseState:
    """Plan the coarse preview of ``request`` (3.4): per ref, ``columns[i]`` are the column
    specs of its dataset (found by member path) and ``fills[i]`` its ``FillRuns``. Fill runs
    become constant spans (one record per run, no read), returned first; every read group gets
    its spans in :func:`spread_order`, and groups take turns span by span. A group whose chunk
    decodes more than :data:`COARSE_CHUNK_MAX_BYTES` is skipped (counted, never read)."""
    refs_in = list(request.refs)
    if len(columns) != len(refs_in) or len(fills) != len(refs_in):
        raise ValueError("plan_coarse needs one column list and one FillRuns per ref")
    specs = [_spec_for(ref, columns[i], None) for i, ref in enumerate(refs_in)]
    refs, infos, runs = _resolve(slicer, handle, refs_in, specs, fills)
    for r in refs:
        if r.n != request.n:
            raise TinyH5Error(_LENGTH_MESSAGE.format(path=r.ref.path, m=r.n, n=request.n))
    groups = _build_groups(refs, infos, runs, unchunked_target=COARSE_CONTIG_SPAN_BYTES)
    n = request.n
    streams: list[_Stream] = []
    constants: list[tuple[int, int, int]] = []
    skipped = 0
    for gi, g in enumerate(groups):
        for r0, r1 in _gaps(g.runs, n):
            constants.append((gi, r0, r1))
        if g.chunk_rows:
            batch = 1
            if g.chunk_bytes < _COARSE_SMALL_CHUNK:
                batch = max(1, COARSE_BATCH_BYTES // max(1, g.chunk_bytes))
            span_rows = g.chunk_rows * batch
        else:
            span_rows = max(1, COARSE_CONTIG_SPAN_BYTES // g.row_bytes)
        written = g.runs
        counts = -(-(written[:, 1] - written[:, 0]) // span_rows)
        cum = _int_cumsum(counts.astype(np.int64))
        total = int(cum[-1]) if cum.shape[0] else 0
        if g.chunk_rows and g.chunk_bytes > COARSE_CHUNK_MAX_BYTES:
            skipped += total
            continue
        if total:
            streams.append(_Stream(gi, written, span_rows, cum, total, _SpreadOrder(total)))
    temp = SCAN_TEMP_FACTOR * SCAN_COMPUTE_SLICE * _SLICE_ITEM_BYTES
    lease = _reserve(slicer.budget, temp, 0, "plot preview temporaries")
    state = CoarseState(request, refs, groups, streams, constants, lease)
    state.spans_total = len(constants) + skipped + sum(s.total for s in streams)
    state.skipped = skipped
    return state


def _gaps(runs: IntArray, n: int) -> list[tuple[int, int]]:
    """The row ranges of ``[0, n)`` outside ``runs``."""
    out: list[tuple[int, int]] = []
    pos = 0
    for r0, r1 in runs.tolist():
        if r0 > pos:
            out.append((pos, int(r0)))
        pos = max(pos, int(r1))
    if pos < n:
        out.append((pos, n))
    return out


def coarse_step(state: CoarseState, slicer: Slicer, handle: FileHandle) -> CoarseSpan | None:
    """The next span of the preview: the constant spans first (no read), then one read span of
    one read group (one chunk, a batch of small chunks, or a 1 MiB window): its records per
    ref over ``even_edges(r0, r1, min(r1 - r0, COARSE_SPAN_BUCKETS))``. ``None`` when every span
    was returned. A group whose read is refused for memory is skipped from then on."""
    if state.closed:
        return None
    if state.next_constant < len(state.constants):
        gi, r0, r1 = state.constants[state.next_constant]
        state.next_constant += 1
        state.spans_read += 1
        g = state.groups[gi]
        edges = np.array([r0, r1], dtype=np.int64)
        records = []
        for ri in g.refs:
            r = state.refs[ri]
            if r.fill_value is None:
                raise TinyH5Error(f"'{r.ref.path}' has rows without a defined value.")
            records.append(dm.const_records(edges, r.fill_value, r.agg))
        return CoarseSpan(g.path, g.refs, r0, r1, tuple(records), True)
    streams = state.streams
    for _ in range(len(streams)):
        if not streams:
            break
        idx = state.next_stream % len(streams)
        stream = streams[idx]
        k = stream.order.next()
        if k is None:
            streams.pop(idx)
            continue
        state.next_stream = idx + 1
        r0, r1 = stream.span(k)
        try:
            span = _coarse_read(state, slicer, handle, gi=stream.group, r0=r0, r1=r1)
        except (BudgetExceededError, ChunkTooLargeError):
            state.skipped += stream.total - stream.order.produced + 1
            streams.pop(idx)
            continue
        if stream.order.produced >= stream.total:
            streams.pop(idx)
            state.next_stream = idx
        state.spans_read += 1
        state.rows_read += r1 - r0
        return span
    return None


def _coarse_read(
    state: CoarseState, slicer: Slicer, handle: FileHandle, *, gi: int, r0: int, r1: int
) -> CoarseSpan:
    g = state.groups[gi]
    request = ReadRequest(
        g.path,
        g.selection(r0, r1),
        fields=g.fields,
        use_cache=False,
        target_block_bytes=g.target,
        block_axis=g.axis,
    )
    edges = dm.even_edges(r0, r1, min(r1 - r0, COARSE_SPAN_BUCKETS))
    records: list[dm.BucketRecords] = []
    with slicer.read(handle, request) as result:
        values = result.array
        dest = tuple(slice(0, s, 1) for s in values.shape)
        for k, ri in enumerate(g.refs):
            r = state.refs[ri]
            view = g.view(k, dest, values)
            if view is None:  # cannot happen: the read covers the group's bounding box
                raise TinyH5Error(f"a read of '{g.path}' does not hold one of its columns.")
            acc = dm.M4Accumulator(edges, r.agg)
            for s in range(0, r1 - r0, SCAN_COMPUTE_SLICE):
                e = min(r1 - r0, s + SCAN_COMPUTE_SLICE)
                acc.feed(r0 + s, numeric_block(view[s:e], r.spec, r.ref.part))
            records.append(acc.result())
    return CoarseSpan(g.path, g.refs, r0, r1, tuple(records), False)


def close_coarse(state: CoarseState) -> None:
    """Release the preview's reservation. Idempotent."""
    state.closed = True
    state.lease.release()
    state.streams = []
    state.constants = []

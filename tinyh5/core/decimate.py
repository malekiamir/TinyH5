"""The Decimator: M4 aggregation, the device-pixel grid, the min/max pyramid and its serving.

Pure module (rule R14): it imports the standard library, NumPy and ``tinyh5.core.util`` only.
Its functions run on any thread: the UI thread serves views from the levels it holds
(:func:`serve`, :func:`line_points`), the I/O thread computes raw M4 of views, the coarse
preview and small scans, and the worker builds pyramids. Objects with state
(:class:`LevelBuffer`, :class:`M4Accumulator`, :class:`PyramidBuilder`) are used by one thread
at a time.

**Records** [DC1][DC4]. An M4 record describes the rows ``[start, stop)`` of one bucket:
``vmin``/``vmax`` are the minimum and maximum of its *finite* values (NaN and ±Inf are left
out; in int64 data the code :data:`NAT`, NumPy's NaT, is non-finite, because time columns
aggregate as int64 counts, so -2**63 in a plain int64 column counts as missing too),
``imin``/``imax`` the first rows holding them, ``first``/``last``
the raw values at ``start`` and ``stop - 1`` bit for bit (NaN kept), and ``nbad`` the count of
non-finite values. A bucket without a finite value has ``vmin = vmax = NaN`` (floats) or
:data:`NAT` (int64) and ``imin = imax = -1``. Values keep their aggregation dtype
(:func:`agg_dtype`), so int64 and uint64 stay exact above 2**53 [SC26]; ``vmin`` is always the
value stored at row ``imin`` (ties go to the smaller row), so every result here is
bit-identical however the rows were split into blocks [DC13].

**Levels.** Level ``L`` (``L >= 1``) of an ``n``-row column has one record per
``64 ** L`` rows; level 1 aggregates raw values and level ``L + 1`` merges 64 level-``L``
records. :class:`PyramidLevel` stores records compactly (offsets of the extremes from the
bucket start in :func:`offset_dtype`), :class:`LevelBuffer` holds a whole level allocated up
front and filled by deltas, :class:`PyramidBuilder` streams a column into its levels in one
pass, and :func:`serve` merges levels into the buckets of a view, choosing a level per bucket
[DC3][DC12][CR6].

**Edges.** Bucket edges are int64 rows (rule 28). :class:`PixelGrid` describes the device
columns a view paints, so that buckets follow the device pixels of the view's real mapping
[CS1]; :func:`pixel_edges` (row index X) and :func:`pixel_edges_by_x` (a monotonic X column)
turn it into row edges, :func:`even_edges` splits a row range evenly in exact integer
arithmetic [DC9].

**I/O-thread safety** (rule 29). No function here calls ``np.repeat``, ``np.bincount`` or
``np.add.at`` (they hold the GIL [DC8]); the accumulating calls, the running maximum of
:func:`fill_forward` and the running sums :func:`serve` gathers records with, run in slices
of at most :data:`GIL_CALL_MAX` elements. Aggregation gathers buckets into padded 2-D batches
of at most 2**18 elements, so its temporaries stay below 6 times the input block [DC21].
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from tinyh5.core.util import MiB

__all__ = [
    "FACTOR",
    "GIL_CALL_MAX",
    "IMMEDIATE_RECORDS_PER_COLUMN",
    "IMMEDIATE_TOTAL_MAX",
    "NAT",
    "RAW_M4_MAX_POINTS",
    "SERVE_MAX_RECORDS",
    "TOP_RECORDS_MAX",
    "UI_LEVEL_MAX_BYTES",
    "BucketRecords",
    "LevelBuffer",
    "LinePoints",
    "M4Accumulator",
    "PixelGrid",
    "PyramidBuilder",
    "PyramidLevel",
    "Selector",
    "Served",
    "agg_dtype",
    "aggregate",
    "aggregate_uniform",
    "const_records",
    "even_edges",
    "fill_forward",
    "level_bucket",
    "level_count",
    "level_nbytes",
    "line_points",
    "merge_groups",
    "merge_pieces",
    "offset_dtype",
    "pixel_edges",
    "pixel_edges_by_x",
    "record_nbytes",
    "serve",
    "snap_edges",
    "to_real",
    "top_level",
    "ui_from_level",
    "ui_level_cap",
]

#: Records of level L merged into one record of level L + 1 (and raw rows per level-1 record).
FACTOR: Final = 64
#: Settled serve: records read per series once the view settles [DC12][CR6].
SERVE_MAX_RECORDS: Final = 1 << 18
#: Immediate redraw: records per bucket column per series [CR6].
IMMEDIATE_RECORDS_PER_COLUMN: Final = 16
#: Immediate redraw: records of all series together [CR6].
IMMEDIATE_TOTAL_MAX: Final = 1 << 17
#: Input rows of one raw M4 (about 20 ms of M4 [DC7]).
RAW_M4_MAX_POINTS: Final = 1 << 22
#: Largest element count of one GIL-holding NumPy call on the I/O thread (rule 29) [DC8].
GIL_CALL_MAX: Final = 1 << 16
#: The top level of a pyramid has at most this many records.
TOP_RECORDS_MAX: Final = 64
#: Largest level a plot keeps in memory per column (3.5).
UI_LEVEL_MAX_BYTES: Final = 8 * MiB
#: The int64 code of NaT: a non-finite value in int64 (time) data.
NAT: Final = int(np.iinfo(np.int64).min)

type IntArray = NDArray[np.int64]
type FloatArray = NDArray[np.float64]
type BoolArray = NDArray[np.bool_]
type Array = NDArray[Any]

#: Padded elements per gathered batch: bounds the temporaries of one aggregation call.
_GATHER_MAX: Final = 1 << 18
#: The most bucket columns a pixel grid may have (a 16K display at DPR 4 has about 61,000), so
#: that a broken mapping cannot make :meth:`PixelGrid.boundaries` allocate without bound.
_GRID_COLUMNS_MAX: Final = 1 << 20
#: The largest float64 below 2**63: clipping to it makes a float -> int64 cast safe.
_BELOW_2_63: Final = 2.0**63 - 1024.0
#: Levels :meth:`PyramidBuilder.records_emitted` sums over (64**L passes 2**126 beyond them).
_RECORD_BOUND_LEVELS: Final = 21
_I64: Final = np.dtype(np.int64)
_I64_MAX: Final = int(np.iinfo(np.int64).max)
_FIELDS: Final = ("start", "stop", "vmin", "vmax", "first", "last", "imin", "imax", "nbad")
_VALUE_FIELDS: Final = ("vmin", "vmax", "first", "last")
_LEVEL_ARRAYS: Final = ("vmin", "vmax", "first", "last", "imin_off", "imax_off", "nbad")


class Selector(StrEnum):
    """What a complex value contributes to a plot (its part); other values ignore it."""

    VALUE = "value"
    ABS = "abs"
    PHASE = "phase"
    REAL = "real"
    IMAG = "imag"


# ------------------------------------------------------------------------------ value kinds
def _native(dtype: np.dtype[Any]) -> np.dtype[Any]:
    return dtype if dtype.isnative else dtype.newbyteorder("=")


def agg_dtype(dtype: np.dtype[Any], selector: Selector = Selector.VALUE) -> np.dtype[Any]:
    """The dtype a column's values aggregate in: float16 -> float32 (exact), bool -> uint8,
    complex c8 / c16 -> float32 / float64 (any part), other ints and floats unchanged (in native
    byte order), datetime64 / timedelta64 -> int64 counts of their unit; anything else
    :class:`ValueError`. ``selector`` matters for complex values only (all parts share a dtype)."""
    dt = np.dtype(dtype)
    kind = dt.kind
    if dt.fields is not None or dt.subdtype is not None:
        raise ValueError(f"no aggregation dtype for the compound or array dtype {dt}")
    if kind == "b":
        return np.dtype(np.uint8)
    if kind == "c":
        return np.dtype(f"f{dt.itemsize // 2}")
    if kind == "f":
        return np.dtype(np.float32) if dt.itemsize == 2 else _native(dt)
    if kind in "iu":
        return _native(dt)
    if kind in "mM":
        return _I64
    raise ValueError(f"no aggregation dtype for {dt} (selector {Selector(selector).value})")


def to_real(block: NDArray[Any], selector: Selector = Selector.VALUE) -> NDArray[Any]:
    """``block`` as aggregation values (:func:`agg_dtype`): the magnitude, phase (radians), real
    or imaginary part of complex values, computing only the selected one [DC5]
    (:attr:`Selector.VALUE` on complex values means the magnitude, the default part); bool as
    uint8 and datetime64 / timedelta64 as int64 counts (NaT = :data:`NAT`), both views;
    float16 as float32; other ints and floats as they are (a native-byte-order copy of
    big-endian data). Any other dtype raises :class:`ValueError`."""
    a = np.asarray(block)
    dt = a.dtype
    kind = dt.kind
    if dt.fields is not None or dt.subdtype is not None:
        raise ValueError(f"no aggregation values for the compound or array dtype {dt}")
    if kind == "c":
        part = Selector(selector)
        if part in (Selector.VALUE, Selector.ABS):
            out: NDArray[Any] = np.abs(a)
        elif part is Selector.PHASE:
            out = np.angle(a)
        elif part is Selector.REAL:
            out = a.real
        else:
            out = a.imag
        return out.astype(agg_dtype(dt), copy=False)
    if kind == "b":
        return a.view(np.uint8)
    if kind == "f" and dt.itemsize == 2:
        return a.astype(np.float32)
    if kind in "fiu":
        return a if dt.isnative else a.astype(_native(dt))
    if kind in "mM":
        native = a if dt.isnative else a.astype(_native(dt))
        return native.view(np.int64)
    raise ValueError(f"no aggregation values for dtype {dt}")


def _block(values: NDArray[Any]) -> NDArray[Any]:
    """A 1-D block of aggregation values."""
    v = to_real(values)
    if v.ndim != 1:
        raise ValueError(f"expected a 1-D block of values, not shape {v.shape}")
    return v


def _bad_mask(a: NDArray[Any]) -> BoolArray | None:
    """Non-finite values (NaN, ±Inf; :data:`NAT` in int64), or ``None`` for kinds without any."""
    if a.dtype.kind == "f":
        return ~np.isfinite(a)
    if a.dtype == _I64:
        return np.asarray(a == NAT)
    return None


def _none_value(dtype: np.dtype[Any]) -> object:
    """The vmin/vmax of a bucket without a finite value."""
    return math.nan if dtype.kind == "f" else NAT


def _agg_scalar(value: object, dtype: np.dtype[Any]) -> NDArray[Any]:
    """``value`` (a fill value: a NumPy or Python scalar) as a 1-element array of the
    aggregation dtype of ``dtype``."""
    target = agg_dtype(dtype)
    if value is None:
        raise ValueError("a constant run needs a value; the fill value is undefined")
    a = np.asarray(value)
    if a.size != 1:
        raise ValueError(f"a constant run needs one value, not {a.size}")
    source = np.dtype(dtype)
    if a.dtype.kind in "mM" and source.kind == a.dtype.kind and a.dtype != source:
        a = a.astype(source)  # a time in another unit: counted in the column's unit
    a = to_real(a.reshape(1))
    if a.dtype == target:
        return a.copy()
    if target.kind in "iu":
        if a.dtype.kind == "f":
            f = float(a[0])
            if not f.is_integer():
                raise ValueError(f"the value {f!r} is not an integer of {target}")
            number = int(f)
        else:
            number = int(a[0])
        info = np.iinfo(target)
        if not info.min <= number <= info.max:
            raise ValueError(f"the value {number} is outside {target}")
        return np.array([number], dtype=target)
    with np.errstate(over="ignore"):
        return a.astype(target)


def _records(arrays: Sequence[NDArray[Any]]) -> BucketRecords:
    """Records from one array per field, in the order of ``_FIELDS``."""
    a = arrays
    return BucketRecords(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8])


def _owned(a: NDArray[Any]) -> NDArray[Any]:
    """``a`` itself when it owns its C-contiguous memory, else a copy that does."""
    if a.base is None and a.flags.c_contiguous:
        return a
    return a.copy()


# ------------------------------------------------------------------------------ level arithmetic
def level_bucket(level: int) -> int:
    """Rows per record of ``level`` (``64 ** level``, ``level >= 1``)."""
    if level < 1:
        raise ValueError(f"levels start at 1, not {level}")
    return int(FACTOR**level)


def level_count(n: int, level: int) -> int:
    """Records of ``level`` for an ``n``-row column: ``ceil(n / 64 ** level)``."""
    if n < 0:
        raise ValueError(f"a column has at least 0 rows, not {n}")
    return -(-n // level_bucket(level))


def top_level(n: int) -> int:
    """The smallest level ``L >= 1`` with at most :data:`TOP_RECORDS_MAX` records."""
    level = 1
    while level_count(n, level) > TOP_RECORDS_MAX:
        level += 1
    return level


def offset_dtype(level: int) -> np.dtype[Any]:
    """The dtype of a level's extreme offsets and non-finite counts (both at most
    ``64 ** level``): uint8 (L1), uint16 (L2), uint32 (L3-L5), uint64 (L6 and above)."""
    bucket = level_bucket(level)
    for dt in (np.uint8, np.uint16, np.uint32):
        if bucket <= int(np.iinfo(dt).max):
            return np.dtype(dt)
    return np.dtype(np.uint64)


def record_nbytes(dtype: np.dtype[Any], level: int) -> int:
    """Bytes of one compact record: 4 values (vmin, vmax, first, last) in the aggregation dtype
    of ``dtype`` and 3 offsets (imin_off, imax_off, nbad): f8 L1 35, L2 38, L3+ 44 [DC11]."""
    return 4 * agg_dtype(dtype).itemsize + 3 * offset_dtype(level).itemsize


def level_nbytes(n: int, dtype: np.dtype[Any], level: int) -> int:
    """Bytes of the whole of ``level`` for an ``n``-row column."""
    return level_count(n, level) * record_nbytes(dtype, level)


def ui_level_cap(columns: int, plot_buffers_limit: int) -> int:
    """The largest level (bytes) a plot keeps in memory per column (3.5):
    ``min(UI_LEVEL_MAX_BYTES, plot_buffers_limit // (4 * columns))``, ``columns`` counting
    every Y and an X column."""
    if columns < 1:
        raise ValueError(f"a plot has at least one column, not {columns}")
    return min(UI_LEVEL_MAX_BYTES, max(0, plot_buffers_limit) // (4 * columns))


def ui_from_level(n: int, dtype: np.dtype[Any], cap: int) -> int:
    """``Lui``: the finest level whose full array fits ``cap`` bytes, or :func:`top_level` when
    none does (3.5)."""
    top = top_level(n)
    for level in range(1, top):
        if level_nbytes(n, dtype, level) <= cap:
            return level
    return top


# ------------------------------------------------------------------------------ records
@dataclass(frozen=True, slots=True, eq=False)
class BucketRecords:
    """M4 records of consecutive buckets [start[j], stop[j]) in increasing row order."""

    start: IntArray
    stop: IntArray
    vmin: NDArray[Any]  # min/max of the finite values (NaN / NAT when none)
    vmax: NDArray[Any]
    first: NDArray[Any]  # values[start], values[stop - 1], bit for bit
    last: NDArray[Any]
    imin: IntArray  # first row holding vmin / vmax; -1 when none
    imax: IntArray
    nbad: IntArray  # non-finite values (NaN, ±Inf, NaT)

    def __post_init__(self) -> None:
        count = self.start.shape[0]
        for name in _FIELDS:
            arr = getattr(self, name)
            if arr.ndim != 1 or arr.shape[0] != count:
                raise ValueError(f"record field {name} has shape {arr.shape}, not ({count},)")

    @property
    def n(self) -> int:
        """The number of records."""
        return int(self.start.shape[0])

    @property
    def nbytes(self) -> int:
        return sum(int(getattr(self, name).nbytes) for name in _FIELDS)

    def take(self, j0: int, j1: int) -> BucketRecords:
        """Records ``j0 .. j1 - 1`` (views of these arrays)."""
        if not 0 <= j0 <= j1 <= self.n:
            raise ValueError(f"records {j0}..{j1} are outside 0..{self.n}")
        return _records([getattr(self, name)[j0:j1] for name in _FIELDS])

    @staticmethod
    def empty(dtype: np.dtype[Any]) -> BucketRecords:
        """No records, with values in the aggregation dtype of ``dtype``."""
        dt = agg_dtype(dtype)
        ints = [np.empty(0, dtype=np.int64) for _ in range(5)]
        vals = [np.empty(0, dtype=dt) for _ in range(4)]
        return _records([ints[0], ints[1], *vals, ints[2], ints[3], ints[4]])

    @staticmethod
    def concat(parts: Sequence[BucketRecords]) -> BucketRecords:
        """The records of ``parts`` in sequence, in newly allocated arrays."""
        if not parts:
            raise ValueError("nothing to concatenate")
        dt = parts[0].vmin.dtype
        if any(p.vmin.dtype != dt for p in parts):
            raise ValueError("records of different dtypes cannot be concatenated")
        return _records([np.concatenate([getattr(p, name) for p in parts]) for name in _FIELDS])


@dataclass(frozen=True, slots=True, eq=False)
class PyramidLevel:
    """Records j0 .. j0 + count - 1 of level `level` of an n-row column: bucket j covers rows
    [j * b, min((j + 1) * b, n)), b = 64 ** level. Compact arrays; offsets are from the
    bucket start, and an offset equal to b means "no finite value"."""

    level: int
    n: int
    j0: int
    vmin: NDArray[Any]
    vmax: NDArray[Any]
    first: NDArray[Any]
    last: NDArray[Any]
    imin_off: NDArray[Any]  # offset_dtype(level)
    imax_off: NDArray[Any]
    nbad: NDArray[Any]

    def __post_init__(self) -> None:
        count = self.vmin.shape[0]
        for name in _LEVEL_ARRAYS:
            arr = getattr(self, name)
            if arr.ndim != 1 or arr.shape[0] != count:
                raise ValueError(f"level field {name} has shape {arr.shape}, not ({count},)")
        if self.j0 < 0 or self.j0 + count > level_count(self.n, self.level):
            raise ValueError(
                f"records {self.j0}..{self.j0 + count} are outside level {self.level} of "
                f"{self.n:,} rows ({level_count(self.n, self.level)} records)"
            )

    @property
    def bucket(self) -> int:
        """Rows per record."""
        return level_bucket(self.level)

    @property
    def count(self) -> int:
        return int(self.vmin.shape[0])

    @property
    def rows(self) -> tuple[int, int]:
        """The rows the records cover: ``(j0 * b, min((j0 + count) * b, n))``."""
        b = self.bucket
        return self.j0 * b, min((self.j0 + self.count) * b, self.n)

    @property
    def nbytes(self) -> int:
        return sum(int(getattr(self, name).nbytes) for name in _LEVEL_ARRAYS)

    def records(self, j0: int, j1: int) -> BucketRecords:
        """Records ``j0 .. j1 - 1`` (absolute indices of the level, inside ``self.j0 ..
        self.j0 + count``) with absolute rows; the values are views of this level's arrays."""
        if not self.j0 <= j0 <= j1 <= self.j0 + self.count:
            raise ValueError(
                f"records {j0}..{j1} are outside {self.j0}..{self.j0 + self.count} of level "
                f"{self.level}"
            )
        i0, i1 = j0 - self.j0, j1 - self.j0
        b = self.bucket
        start = np.arange(j0, j1, dtype=np.int64) * np.int64(b)
        stop = start + np.minimum(np.int64(b), np.int64(self.n) - start)
        off_min = self.imin_off[i0:i1].astype(np.int64)
        off_max = self.imax_off[i0:i1].astype(np.int64)
        imin = np.where(off_min >= b, np.int64(-1), start + off_min)
        imax = np.where(off_max >= b, np.int64(-1), start + off_max)
        return BucketRecords(
            start,
            stop,
            self.vmin[i0:i1],
            self.vmax[i0:i1],
            self.first[i0:i1],
            self.last[i0:i1],
            imin.astype(np.int64),
            imax.astype(np.int64),
            self.nbad[i0:i1].astype(np.int64),
        )

    @staticmethod
    def from_records(level: int, n: int, j0: int, rec: BucketRecords) -> PyramidLevel:
        """``rec`` (records of the level's buckets ``j0 ..`` in order) as a compact level."""
        b = level_bucket(level)
        count = rec.n
        if j0 < 0 or j0 + count > level_count(n, level):
            raise ValueError(f"records {j0}..{j0 + count} are outside level {level} of {n:,} rows")
        start = np.arange(j0, j0 + count, dtype=np.int64) * np.int64(b)
        stop = start + np.minimum(np.int64(b), np.int64(n) - start)
        if not (np.array_equal(rec.start, start) and np.array_equal(rec.stop, stop)):
            raise ValueError(f"the records are not the buckets {j0}..{j0 + count} of level {level}")
        od = offset_dtype(level)
        imin_off = np.where(rec.imin < 0, np.int64(b), rec.imin - start).astype(od)
        imax_off = np.where(rec.imax < 0, np.int64(b), rec.imax - start).astype(od)
        return PyramidLevel(
            level,
            n,
            j0,
            _owned(rec.vmin),
            _owned(rec.vmax),
            _owned(rec.first),
            _owned(rec.last),
            imin_off,
            imax_off,
            rec.nbad.astype(od),
        )


class LevelBuffer:
    """A level allocated at its full size, filled by deltas in order (UI and I/O thread)."""

    __slots__ = ("_arrays", "_capacity", "_dtype", "_filled", "_level", "_n")

    def __init__(self, level: int, n: int, dtype: np.dtype[Any]) -> None:
        self._level = level
        self._n = n
        self._dtype = agg_dtype(dtype)
        self._capacity = level_count(n, level)
        od = offset_dtype(level)
        self._arrays: dict[str, NDArray[Any]] = {
            name: np.empty(self._capacity, dtype=self._dtype if name in _VALUE_FIELDS else od)
            for name in _LEVEL_ARRAYS
        }
        self._filled = 0

    @property
    def level(self) -> int:
        return self._level

    @property
    def n(self) -> int:
        return self._n

    @property
    def capacity(self) -> int:
        """Records of the whole level."""
        return self._capacity

    @property
    def filled(self) -> int:
        """Records present (a prefix)."""
        return self._filled

    @property
    def nbytes(self) -> int:
        """Bytes of the full allocation."""
        return sum(int(a.nbytes) for a in self._arrays.values())

    def _check(self, delta: PyramidLevel) -> None:
        if delta.level != self._level or delta.n != self._n:
            raise ValueError(
                f"a delta of level {delta.level} ({delta.n:,} rows) does not fit level "
                f"{self._level} ({self._n:,} rows)"
            )
        for name in _LEVEL_ARRAYS:
            want = self._arrays[name].dtype
            if getattr(delta, name).dtype != want:
                raise ValueError(f"field {name} is {getattr(delta, name).dtype}, not {want}")

    def append(self, delta: PyramidLevel) -> None:
        """Adds ``delta``'s records after the filled prefix (``delta.j0`` must equal
        :attr:`filled`, else :class:`ValueError`)."""
        self._check(delta)
        if delta.j0 != self._filled:
            raise ValueError(f"a delta from record {delta.j0} cannot follow {self._filled} records")
        end = self._filled + delta.count
        for name in _LEVEL_ARRAYS:
            self._arrays[name][self._filled : end] = getattr(delta, name)
        self._filled = end

    def fill_all(self, level: PyramidLevel) -> None:
        """Replaces the contents by ``level`` (records from 0: a cache file's level, the end of
        an I/O-thread scan). A complete level whose arrays are owned, C-contiguous, writeable
        and of the buffer's dtypes is adopted without a copy (they become this buffer's
        allocation: after :meth:`reset`, appends write into them); anything else is copied."""
        self._check(level)
        if level.j0 != 0:
            raise ValueError(f"a level filled whole starts at record 0, not {level.j0}")
        arrays = [getattr(level, name) for name in _LEVEL_ARRAYS]
        adopt = level.count == self._capacity and all(
            a.base is None and a.flags.c_contiguous and a.flags.writeable for a in arrays
        )
        if adopt:
            self._arrays = dict(zip(_LEVEL_ARRAYS, arrays, strict=True))
        else:
            for name, a in zip(_LEVEL_ARRAYS, arrays, strict=True):
                self._arrays[name][: level.count] = a
        self._filled = level.count

    def reset(self) -> None:
        """Forgets the records (a new scan, 3.7); the allocation is kept."""
        self._filled = 0

    def view(self) -> PyramidLevel:
        """Records ``0 .. filled - 1`` (views, no copy)."""
        f = self._filled
        a = self._arrays
        return PyramidLevel(
            self._level,
            self._n,
            0,
            a["vmin"][:f],
            a["vmax"][:f],
            a["first"][:f],
            a["last"][:f],
            a["imin_off"][:f],
            a["imax_off"][:f],
            a["nbad"][:f],
        )


# ------------------------------------------------------------------------------ pixel grid
@dataclass(frozen=True, slots=True)
class PixelGrid:
    """Where the view paints: x0 maps to device x `left_dev`, x1 to `left_dev + width_dev`
    (ViewBox.mapViewToScene of the two ends x devicePixelRatioF(), 3.6). Buckets are `stride`
    device columns wide; under `log_x` plot x is log10 of the row or X value.

    A grid of zero width (a view not laid out yet) has no columns: its boundaries and edges
    are empty, so nothing is drawn. A position or width that is not finite, or more than
    2**20 bucket columns, is refused with :class:`ValueError`."""

    left_dev: float
    width_dev: float
    stride: int = 1
    log_x: bool = False

    def __post_init__(self) -> None:
        if operator.index(self.stride) < 1:
            raise ValueError(f"a pixel grid's stride is at least 1, not {self.stride}")
        if not (math.isfinite(self.left_dev) and math.isfinite(self.width_dev)):
            raise ValueError(
                f"a pixel grid needs a finite position and width, not {self.left_dev!r}, "
                f"{self.width_dev!r}"
            )
        if self.columns > _GRID_COLUMNS_MAX:
            raise ValueError(
                f"a pixel grid of {self.width_dev!r} device pixels in steps of {self.stride} "
                f"has more than {_GRID_COLUMNS_MAX:,} columns"
            )

    @property
    def columns(self) -> int:
        """Bucket columns: ``ceil((left_dev + width_dev) / stride) - floor(left_dev / stride)``."""
        if not self.width_dev > 0:
            return 0
        return math.ceil((self.left_dev + self.width_dev) / self.stride) - math.floor(
            self.left_dev / self.stride
        )

    def boundaries(self, x0: float, x1: float) -> FloatArray:
        """The data value at each bucket boundary ``c = stride * k``, ``k = floor(left /
        stride) .. ceil((left + width) / stride)``: ``x0 + (c - left_dev) * (x1 - x0) /
        width_dev`` evaluated in this order, then ``10 ** v`` under ``log_x`` (``inf`` beyond
        the float range). Spans beyond the float range are computed at half scale."""
        if not self.width_dev > 0:
            return np.empty(0, dtype=np.float64)
        k0 = math.floor(self.left_dev / self.stride)
        k1 = math.ceil((self.left_dev + self.width_dev) / self.stride)
        c = np.arange(k0, k1 + 1, dtype=np.float64) * float(self.stride)
        lo, hi = float(x0), float(x1)
        span = hi - lo
        with np.errstate(over="ignore", invalid="ignore"):
            if math.isfinite(span) or not (math.isfinite(lo) and math.isfinite(hi)):
                v: FloatArray = lo + (c - self.left_dev) * span / self.width_dev
            else:  # both bounds are finite but their difference overflows: half scale
                v = (lo / 2.0 + (c - self.left_dev) / self.width_dev * (hi / 2.0 - lo / 2.0)) * 2.0
            if self.log_x:
                v = np.power(10.0, v)
        return v


def _even_edges_at(start: int, stop: int, nbuckets: int, i: IntArray) -> IntArray:
    """Edges ``i`` of :func:`even_edges`: ``start + i*q + (i*r)//nb``."""
    q, r = divmod(stop - start, nbuckets)
    out: IntArray = np.int64(start) + i * np.int64(q) + (i * np.int64(r)) // np.int64(nbuckets)
    return out


def even_edges(start: int, stop: int, nbuckets: int) -> IntArray:
    """``nbuckets + 1`` edges splitting rows ``[start, stop)`` evenly: ``start + i*q +
    (i*r)//nb`` with ``q, r = divmod(stop - start, nb)``, equal to the Python-int
    ``start + (i * n) // nb``; exact for ``n < 2**63`` and ``nb < 2**31`` [DC9]."""
    nb = operator.index(nbuckets)
    if not 1 <= nb < 1 << 31:
        raise ValueError(f"need 1 <= nbuckets < 2**31, not {nb}")
    if stop < start or stop - start > _I64_MAX:
        raise ValueError(f"cannot split rows {start}..{stop}")
    return _even_edges_at(start, stop, nb, np.arange(nb + 1, dtype=np.int64))


def _dedupe(e: IntArray) -> IntArray:
    """``e`` without consecutive repeats."""
    if e.shape[0] < 2:
        return e
    keep = np.empty(e.shape[0], dtype=np.bool_)
    keep[0] = True
    np.not_equal(e[1:], e[:-1], out=keep[1:])
    return e[keep]


def _ceil_rows(b: FloatArray, n: int) -> IntArray:
    """``ceil(b)`` clipped to ``[0, n]`` as exact int64 rows."""
    c = np.ceil(np.clip(b, 0.0, _BELOW_2_63)).astype(np.int64)
    out: IntArray = np.minimum(c, np.int64(n))
    return out


def pixel_edges(x0: float, x1: float, grid: PixelGrid, n: int) -> IntArray:
    """Row edges of a row-index X on ``grid``: ``ceil(grid.boundaries(x0, x1))`` clipped to
    ``[0, n]``, repeated edges dropped [CS1]. Rows before the first edge and after the last one
    lie outside the painted columns."""
    if not x1 >= x0:
        raise ValueError(f"a view range needs x0 <= x1, not {x0!r}, {x1!r}")
    b = grid.boundaries(x0, x1)
    if b.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if bool(np.isnan(b).any()):
        raise ValueError(f"the view range {x0!r}..{x1!r} gives no boundaries")
    return _dedupe(_ceil_rows(b, n))


def _last_true(mask: BoolArray) -> NDArray[np.intp]:
    """For each position, the index of the last True at or before it (-1 before the first),
    as a running maximum in slices of :data:`GIL_CALL_MAX` (rule 29)."""
    n = mask.shape[0]
    idx = np.where(mask, np.arange(n), -1)
    out = np.empty(n, dtype=np.intp)
    carry = -1
    for s in range(0, n, GIL_CALL_MAX):
        part = out[s : s + GIL_CALL_MAX]
        np.maximum.accumulate(idx[s : s + GIL_CALL_MAX], out=part)
        if carry >= 0:
            np.maximum(part, carry, out=part)
        carry = int(part[-1])
    return out


def fill_forward(x: NDArray[Any], carry: float | int | None = None) -> NDArray[Any]:
    """``x`` with each non-finite value (NaN, ±Inf, :data:`NAT` in int64) replaced by the last
    finite value before it; values before the first finite one take ``carry`` when it is given,
    else the first finite value. ``x`` itself when nothing needs replacing (also when it holds
    no finite value and no ``carry``) [CS3]."""
    a = np.asarray(x)
    bad = _bad_mask(a)
    if bad is None or not bool(bad.any()):
        return a
    good = ~bad
    if not bool(good.any()):
        if carry is None:
            return a
        out = np.empty_like(a)
        out[...] = np.asarray(carry).astype(a.dtype)
        return out
    filled: NDArray[Any] = a[np.maximum(_last_true(good), 0)]
    first = int(np.argmax(good))
    if first:
        filled[:first] = a[first] if carry is None else np.asarray(carry).astype(a.dtype)
    return filled


def _int_thresholds(x: NDArray[Any], b: FloatArray) -> NDArray[np.intp]:
    """``searchsorted(x, b, "left")`` for sorted integer ``x`` and float boundaries, exact:
    ``v >= b`` is ``v >= ceil(b)`` for integers, compared in ``x``'s own dtype."""
    info = np.iinfo(x.dtype)
    c = np.ceil(b)
    below = c <= float(info.min)
    above = c >= float(info.max) + 1.0  # exact: max + 1 is a power of two or small
    safe = np.where(below | above, 0.0, c).astype(x.dtype)
    pos = np.searchsorted(x, safe, side="left")
    pos[below] = 0
    pos[above] = x.shape[0]
    return pos


def pixel_edges_by_x(
    x: NDArray[Any],
    row0: int,
    x0: float,
    x1: float,
    grid: PixelGrid,
    *,
    decreasing: bool | None = None,
) -> IntArray:
    """Row edges of a monotonic X block whose first row is ``row0``: one edge per boundary of
    ``grid`` (repeats kept), ``searchsorted(fill_forward(x), grid.boundaries(x0, x1), "left") +
    row0`` for a non-decreasing X, so bucket ``j`` (rows ``edges[j] .. edges[j+1]``) holds the
    values in ``[boundary j, boundary j+1)`` [DC20][CS3]. A non-increasing X is searched
    reversed and its edges returned in row order, so bucket ``j`` then holds the values of
    boundary interval ``K - 1 - j`` (``K`` intervals). ``decreasing`` gives the direction (a
    column's known sortedness, so that every block of it is labelled alike); ``None`` detects
    it from the block: decreasing when its last finite value is below its first (a constant
    block counts as increasing). Integer X values are compared exactly. An X without a finite
    value positions no row (every edge is ``row0``)."""
    xs = to_real(x)
    if xs.ndim != 1:
        raise ValueError(f"expected a 1-D X block, not shape {xs.shape}")
    b = grid.boundaries(x0, x1)
    if b.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if bool(np.isnan(b).any()):
        raise ValueError(f"the view range {x0!r}..{x1!r} gives no boundaries")
    m = xs.shape[0]
    filled = fill_forward(xs)
    bad = _bad_mask(filled)
    if m == 0 or (bad is not None and bool(bad.all())):
        return np.full(b.shape[0], row0, dtype=np.int64)
    if decreasing is None:
        decreasing = m >= 2 and bool(filled[-1] < filled[0])
    sorted_x = filled[::-1] if decreasing else filled
    if sorted_x.dtype.kind in "iu":
        pos = _int_thresholds(sorted_x, b)
    else:
        pos = np.searchsorted(sorted_x, b, side="left")
    edges = (m - pos)[::-1] if decreasing else pos
    out: IntArray = edges.astype(np.int64) + np.int64(row0)
    return out


def _snap(e: IntArray, bucket: int | IntArray, n: int) -> IntArray:
    """Each row of ``e`` moved to the nearest boundary of a level with ``bucket`` rows per
    record (``0, b, 2b, ..`` and ``n``; ties to the later boundary), clipped to ``[0, n]``.
    ``bucket`` is one size or one size per row."""
    b = np.asarray(bucket, dtype=np.int64)
    nn = np.int64(n)
    c = np.clip(e, 0, nn)
    q = c // b
    down = q * b
    last_q = nn // b  # boundaries q*b <= n exist for q <= last_q
    up = np.where(q < last_q, (np.minimum(q, last_q - 1) + 1) * b, nn)
    out: IntArray = np.where(up - c <= c - down, up, down).astype(np.int64)
    return out


def snap_edges(edges: IntArray, bucket: int, n: int) -> IntArray:
    """``round(e / b) * b`` clipped to ``[0, n]``, repeated edges dropped: each edge moves to the
    nearest record boundary of a level (the last, partial record ends at ``n``; ties go to the
    later boundary)."""
    if bucket < 1:
        raise ValueError(f"a level bucket has at least 1 row, not {bucket}")
    e = np.asarray(edges, dtype=np.int64)
    return _dedupe(_snap(e, bucket, n))


# ------------------------------------------------------------------------------ M4 kernel
def _finite(a: NDArray[Any]) -> BoolArray:
    if a.dtype.kind == "f":
        return np.isfinite(a)
    return np.asarray(a != NAT)


def _fix_rows(
    ylo: NDArray[Any],
    yhi: NDArray[Any],
    rows: NDArray[np.intp],
    real: IntArray | None,
    out: tuple[NDArray[Any], NDArray[Any], IntArray, IntArray, IntArray],
) -> None:
    """Recomputes the rows ``rows`` of a 2-D batch that hold non-finite values: extremes of the
    finite values only, their first positions, and the non-finite count (``real``: the true
    length of each padded row)."""
    vmin, vmax, amin, amax, nbad = out
    same = ylo is yhi
    slo = ylo[rows]
    shi = slo if same else yhi[rows]
    fin_lo = _finite(slo)
    fin_hi = fin_lo if same else _finite(shi)
    width = slo.shape[1]
    if real is None:
        nbad[rows] = width - fin_lo.sum(axis=1)
    else:
        inside = np.arange(width) < real[rows][:, None]
        nbad[rows] = (inside & ~fin_lo).sum(axis=1)
    none = ~fin_lo.any(axis=1)
    r = np.arange(rows.shape[0])
    if slo.dtype.kind == "f":
        t = np.where(fin_lo, slo, np.inf)
        a2 = t.argmin(axis=1)
        v2 = t[r, a2]
        u = np.where(fin_hi, shi, -np.inf)
        c2 = u.argmax(axis=1)
        x2 = u[r, c2]
        v2 = np.where(none, np.nan, v2)
        x2 = np.where(none, np.nan, x2)
    else:  # int64 with NAT, the smallest int64
        v2 = np.where(fin_lo, slo, _I64_MAX).min(axis=1)
        a2 = (fin_lo & (slo == v2[:, None])).argmax(axis=1)
        x2 = shi.max(axis=1)
        c2 = (fin_hi & (shi == x2[:, None])).argmax(axis=1)
        v2 = np.where(none, NAT, v2)
        x2 = np.where(none, NAT, x2)
    vmin[rows] = v2
    vmax[rows] = x2
    amin[rows] = np.where(none, -1, a2)
    amax[rows] = np.where(none, -1, c2)


def _rows_extremes(
    ylo: NDArray[Any],
    yhi: NDArray[Any],
    real: IntArray | None,
    out: tuple[NDArray[Any], NDArray[Any], IntArray, IntArray, IntArray],
) -> None:
    """Per row of a 2-D batch: the minimum of ``ylo`` and maximum of ``yhi`` over the finite
    values with their first positions (-1 without a finite value) and the non-finite count of
    ``ylo``. ``real`` gives the true length of rows padded by repeating their last element
    (a repeat never wins a first-position argmin/argmax). Fast path [DC6]: argmin/argmax return
    the first NaN and take ±Inf (or NAT) as extremes, so a row is all-finite exactly when the
    extremes they find are finite; only the other rows are recomputed."""
    vmin, vmax, amin, amax, nbad = out
    m, width = ylo.shape
    r = np.arange(m)
    a = ylo.argmin(axis=1)
    c = yhi.argmax(axis=1)
    vmin[:] = ylo[r, a]
    vmax[:] = yhi[r, c]
    amin[:] = a
    amax[:] = c
    nbad[:] = 0
    if ylo.dtype.kind == "f":
        bad = ~(np.isfinite(vmin) & np.isfinite(vmax))
    elif ylo.dtype == _I64:
        bad = (vmin == NAT) | (vmax == NAT)
    else:
        return
    rows = np.flatnonzero(bad)
    step = max(1, _GATHER_MAX // max(1, width))
    for s in range(0, rows.shape[0], step):
        _fix_rows(ylo, yhi, rows[s : s + step], real, out)


def _size_classes(sizes: IntArray) -> list[NDArray[np.intp]]:
    """Bucket indices grouped by power-of-two size class (padding within a class < 2x)."""
    exps = np.frexp(sizes.astype(np.float64))[1]
    return [np.flatnonzero(exps == e) for e in np.unique(exps).tolist()]


def _seg_extremes(
    lo_src: NDArray[Any], hi_src: NDArray[Any], offs: IntArray, sizes: IntArray
) -> tuple[NDArray[Any], NDArray[Any], IntArray, IntArray, IntArray]:
    """Per segment ``[offs[j], offs[j] + sizes[j])`` (``sizes >= 1``): the finite minimum of
    ``lo_src``, the finite maximum of ``hi_src``, their first offsets inside the segment (-1
    when none) and the non-finite count of ``lo_src``. Equal contiguous segments are reshaped
    (a view); others are gathered into padded batches of at most ``_GATHER_MAX`` elements."""
    m = offs.shape[0]
    out = (
        np.empty(m, dtype=lo_src.dtype),
        np.empty(m, dtype=hi_src.dtype),
        np.empty(m, dtype=np.int64),
        np.empty(m, dtype=np.int64),
        np.empty(m, dtype=np.int64),
    )
    if m == 0:
        return out
    same = lo_src is hi_src
    s0 = int(sizes.min())
    s1 = int(sizes.max())
    o0 = int(offs[0])

    def run(
        ylo: NDArray[Any], yhi: NDArray[Any], real: IntArray | None, sel: slice | NDArray[np.intp]
    ) -> None:
        if isinstance(sel, slice):  # contiguous rows: write into the outputs directly
            views = (out[0][sel], out[1][sel], out[2][sel], out[3][sel], out[4][sel])
            _rows_extremes(ylo, yhi, real, views)
            return
        k = ylo.shape[0]
        part = (
            np.empty(k, dtype=out[0].dtype),
            np.empty(k, dtype=out[1].dtype),
            np.empty(k, dtype=np.int64),
            np.empty(k, dtype=np.int64),
            np.empty(k, dtype=np.int64),
        )
        _rows_extremes(ylo, yhi, real, part)
        for dst, src in zip(out, part, strict=True):
            dst[sel] = src

    if s0 == s1 and (m == 1 or bool(np.all(np.diff(offs) == s0))):  # equal contiguous buckets
        per = max(1, _GATHER_MAX // s0)
        for j in range(0, m, per):
            k = min(m, j + per)
            ylo = lo_src[o0 + j * s0 : o0 + k * s0].reshape(k - j, s0)
            yhi = ylo if same else hi_src[o0 + j * s0 : o0 + k * s0].reshape(k - j, s0)
            run(ylo, yhi, None, slice(j, k))
        return out
    classes = [np.arange(m)] if s1 <= 2 * s0 else _size_classes(sizes)
    for idx in classes:
        width = int(sizes[idx].max())
        per = max(1, _GATHER_MAX // width)
        for j in range(0, idx.shape[0], per):
            sel = idx[j : j + per]
            o = offs[sel]
            s = sizes[sel]
            if sel.shape[0] == 1:  # one contiguous segment: a view
                a, z = int(o[0]), int(o[0] + s[0])
                ylo = lo_src[a:z].reshape(1, z - a)
                yhi = ylo if same else hi_src[a:z].reshape(1, z - a)
                run(ylo, yhi, None, sel)
                continue
            g = o[:, None] + np.arange(width, dtype=np.int64)[None, :]
            np.minimum(g, (o + s - 1)[:, None], out=g)
            ylo = lo_src[g]
            yhi = ylo if same else hi_src[g]
            run(ylo, yhi, None if bool(np.all(s == width)) else s, sel)
    return out


def _m4(v: NDArray[Any], row0: int, starts: IntArray, stops: IntArray) -> BucketRecords:
    """M4 records of the non-empty buckets ``[starts[j], stops[j])`` of the block ``v``."""
    offs = starts - np.int64(row0)
    sizes = stops - starts
    vmin, vmax, a, c, nbad = _seg_extremes(v, v, offs, sizes)
    imin = np.where(a >= 0, starts + a, np.int64(-1)).astype(np.int64)
    imax = np.where(c >= 0, starts + c, np.int64(-1)).astype(np.int64)
    return BucketRecords(starts, stops, vmin, vmax, v[offs], v[offs + sizes - 1], imin, imax, nbad)


# ------------------------------------------------------------------------------ aggregation
def aggregate(values: NDArray[Any], row0: int, edges: IntArray) -> BucketRecords:
    """M4 records of ``values`` (rows ``row0 ..``) over the buckets ``[edges[j], edges[j+1])``
    [DC1][DC6]. Edges are non-decreasing and inside the block's rows; empty buckets (repeated
    edges) are left out."""
    v = _block(values)
    e = np.asarray(edges, dtype=np.int64).reshape(-1)
    if e.shape[0] < 2:
        return BucketRecords.empty(v.dtype)
    if bool(np.any(e[1:] < e[:-1])):
        raise ValueError("bucket edges must be non-decreasing")
    if int(e[0]) < row0 or int(e[-1]) > row0 + v.shape[0]:
        raise ValueError(
            f"edges {int(e[0])}..{int(e[-1])} leave the rows {row0}..{row0 + v.shape[0]}"
        )
    keep = e[1:] > e[:-1]
    starts = e[:-1][keep]
    stops = e[1:][keep]
    if starts.shape[0] == 0:
        return BucketRecords.empty(v.dtype)
    return _m4(v, row0, starts.copy(), stops.copy())


def aggregate_uniform(values: NDArray[Any], row0: int, bucket: int) -> BucketRecords:
    """M4 records of ``values`` (rows ``row0 ..``) over the buckets ``[k*b, (k+1)*b)`` cut to
    the block's rows (the first and last bucket may be partial); whole buckets are reshaped,
    not gathered [DC6]."""
    v = _block(values)
    b = operator.index(bucket)
    if b < 1:
        raise ValueError(f"a bucket has at least 1 row, not {b}")
    m = v.shape[0]
    if m == 0:
        return BucketRecords.empty(v.dtype)
    end = row0 + m
    f = min(-(-row0 // b) * b, end)
    last = max(f, (end // b) * b)
    parts: list[BucketRecords] = []
    if f > row0:
        parts.append(_m4(v, row0, np.array([row0], np.int64), np.array([f], np.int64)))
    if last > f:
        starts = np.arange(f, last, b, dtype=np.int64)
        parts.append(_m4(v, row0, starts, starts + np.int64(b)))
    if end > last:
        parts.append(_m4(v, row0, np.array([last], np.int64), np.array([end], np.int64)))
    return parts[0] if len(parts) == 1 else BucketRecords.concat(parts)


def const_records(edges: IntArray, value: object, dtype: np.dtype[Any]) -> BucketRecords:
    """Records of the buckets ``[edges[j], edges[j+1])`` when every row holds ``value`` (a fill
    run), by arithmetic in O(len(edges)); empty buckets are left out. ``value`` is converted to
    the aggregation dtype of ``dtype`` (a complex value: its magnitude); a NaN, ±Inf or NAT
    value gives ``vmin = vmax = NaN``/``NAT``, ``imin = imax = -1`` and ``nbad`` = rows."""
    scalar = _agg_scalar(value, dtype)
    e = np.asarray(edges, dtype=np.int64).reshape(-1)
    if e.shape[0] >= 2 and bool(np.any(e[1:] < e[:-1])):
        raise ValueError("bucket edges must be non-decreasing")
    if e.shape[0] < 2:
        starts = np.empty(0, dtype=np.int64)
        stops = np.empty(0, dtype=np.int64)
    else:
        keep = e[1:] > e[:-1]
        starts = e[:-1][keep].copy()
        stops = e[1:][keep].copy()
    count = starts.shape[0]
    bad = _bad_mask(scalar)
    finite = bad is None or not bool(bad[0])
    fill = np.full(count, scalar[0], dtype=scalar.dtype)
    if finite:
        extreme = fill.copy()
        rows = starts.copy()
        nbad = np.zeros(count, dtype=np.int64)
    else:
        extreme = np.full(count, _none_value(scalar.dtype), dtype=scalar.dtype)
        rows = np.full(count, -1, dtype=np.int64)
        nbad = stops - starts
    return BucketRecords(
        starts, stops, extreme, extreme.copy(), fill, fill.copy(), rows, rows.copy(), nbad
    )


def _check_pair(a: BucketRecords, b: BucketRecords) -> None:
    if a.n != b.n:
        raise ValueError(f"cannot merge {a.n} records with {b.n}")
    if a.vmin.dtype != b.vmin.dtype:
        raise ValueError(f"cannot merge {a.vmin.dtype} records with {b.vmin.dtype}")


def merge_pieces(a: BucketRecords, b: BucketRecords) -> BucketRecords:
    """Element-wise merge of two pieces of the same buckets, in any order: ``first`` from the
    piece with the smaller start, ``last`` from the larger stop, extremes by value with ties to
    the smaller row, ``nbad`` summed; a piece without a finite value never replaces a stored
    extreme [DC13][TS2]. Associative."""
    _check_pair(a, b)
    a_none = a.imin < 0
    b_none = b.imin < 0
    both = ~a_none & ~b_none
    take_min = (a_none & ~b_none) | (
        both & ((b.vmin < a.vmin) | ((b.vmin == a.vmin) & (b.imin < a.imin)))
    )
    take_max = (a_none & ~b_none) | (
        both & ((b.vmax > a.vmax) | ((b.vmax == a.vmax) & (b.imax < a.imax)))
    )
    b_first = b.start < a.start
    b_last = b.stop > a.stop
    return BucketRecords(
        np.minimum(a.start, b.start),
        np.maximum(a.stop, b.stop),
        np.where(take_min, b.vmin, a.vmin),
        np.where(take_max, b.vmax, a.vmax),
        np.where(b_first, b.first, a.first),
        np.where(b_last, b.last, a.last),
        np.where(take_min, b.imin, a.imin),
        np.where(take_max, b.imax, a.imax),
        a.nbad + b.nbad,
    )


def merge_groups(rec: BucketRecords, offsets: IntArray) -> BucketRecords:
    """Records ``offsets[k] .. offsets[k+1] - 1`` of ``rec`` merged into one each (level L to
    L + 1, serving); empty groups are left out."""
    o = np.asarray(offsets, dtype=np.int64).reshape(-1)
    if o.shape[0] < 2:
        return BucketRecords.empty(rec.vmin.dtype)
    if bool(np.any(o[1:] < o[:-1])) or int(o[0]) < 0 or int(o[-1]) > rec.n:
        raise ValueError(f"group offsets must be non-decreasing inside 0..{rec.n}")
    keep = o[1:] > o[:-1]
    gs = o[:-1][keep]
    ge = o[1:][keep]
    if gs.shape[0] == 0:
        return BucketRecords.empty(rec.vmin.dtype)
    sizes = ge - gs
    if int(sizes.max()) == 1:  # one record per group: the records themselves (copies)
        return _records([getattr(rec, name)[gs] for name in _FIELDS])
    vmin, vmax, a, c, _ = _seg_extremes(rec.vmin, rec.vmax, gs, sizes)
    imin = np.where(a >= 0, rec.imin[gs + np.maximum(a, 0)], np.int64(-1)).astype(np.int64)
    imax = np.where(c >= 0, rec.imax[gs + np.maximum(c, 0)], np.int64(-1)).astype(np.int64)
    base = int(gs[0])
    nbad = np.add.reduceat(rec.nbad[base : int(ge[-1])], gs - base).astype(np.int64)
    first = rec.first[gs]
    last = rec.last[ge - 1]
    return BucketRecords(rec.start[gs], rec.stop[ge - 1], vmin, vmax, first, last, imin, imax, nbad)


class M4Accumulator:
    """M4 over fixed row edges, fed in increasing row order (gaps between feeds are allowed only
    where no edge range is left unfed at result()).

    A bucket's record covers the rows fed into it (its edges when every row was fed); buckets
    nothing was fed into are left out of :meth:`result`, as are empty buckets."""

    __slots__ = ("_dtype", "_edges", "_fed_to", "_seen", "_state")

    def __init__(self, edges: IntArray, dtype: np.dtype[Any]) -> None:
        e = np.asarray(edges, dtype=np.int64).reshape(-1).copy()
        if e.shape[0] >= 2 and bool(np.any(e[1:] < e[:-1])):
            raise ValueError("bucket edges must be non-decreasing")
        self._edges = e
        self._dtype = agg_dtype(dtype)
        nb = max(0, e.shape[0] - 1)
        self._state = BucketRecords(
            np.zeros(nb, dtype=np.int64),
            np.zeros(nb, dtype=np.int64),
            np.zeros(nb, dtype=self._dtype),
            np.zeros(nb, dtype=self._dtype),
            np.zeros(nb, dtype=self._dtype),
            np.zeros(nb, dtype=self._dtype),
            np.full(nb, -1, dtype=np.int64),
            np.full(nb, -1, dtype=np.int64),
            np.zeros(nb, dtype=np.int64),
        )
        self._seen = np.zeros(nb, dtype=np.bool_)
        self._fed_to: int | None = None

    def _span(self, row0: int, count: int) -> tuple[int, int] | None:
        """The fed rows inside the edges, after checking the order."""
        if self._fed_to is not None and row0 < self._fed_to:
            raise ValueError(f"rows from {row0} cannot follow rows up to {self._fed_to}")
        self._fed_to = row0 + count
        if self._edges.shape[0] < 2:
            return None
        lo = max(row0, int(self._edges[0]))
        hi = min(row0 + count, int(self._edges[-1]))
        return (lo, hi) if lo < hi else None

    def _piece_edges(self, lo: int, hi: int) -> IntArray:
        e = self._edges
        inner = e[np.searchsorted(e, lo, side="right") : np.searchsorted(e, hi, side="left")]
        return np.concatenate([np.array([lo], np.int64), inner, np.array([hi], np.int64)])

    def _merge(self, rec: BucketRecords) -> None:
        """Stores the records of one fed piece (one per bucket it touches, in order); only the
        first bucket can hold rows of an earlier feed, and it is merged with them."""
        if rec.n == 0:
            return
        ids = np.searchsorted(self._edges, rec.start, side="right") - 1
        st = self._state
        first_id = int(ids[0])
        head = rec.take(0, 1)
        if bool(self._seen[first_id]):
            head = merge_pieces(st.take(first_id, first_id + 1), head)
        for name in _FIELDS:
            dst = getattr(st, name)
            dst[ids[1:]] = getattr(rec, name)[1:]
            dst[first_id] = getattr(head, name)[0]
        self._seen[ids] = True

    def feed(self, row0: int, values: NDArray[Any]) -> None:
        """Values of rows ``row0 ..``; rows outside the edges are ignored."""
        v = _block(values)
        if v.dtype != self._dtype:
            raise ValueError(f"values of {v.dtype} cannot feed an M4 of {self._dtype}")
        span = self._span(row0, v.shape[0])
        if span is None:
            return
        lo, hi = span
        self._merge(aggregate(v[lo - row0 : hi - row0], lo, self._piece_edges(lo, hi)))

    def feed_constant(self, row0: int, count: int, value: object) -> None:
        """``count`` rows from ``row0`` that all hold ``value``, in O(buckets spanned)."""
        if count < 0:
            raise ValueError(f"a run has at least 0 rows, not {count}")
        span = self._span(row0, count)
        if span is None:
            return
        lo, hi = span
        self._merge(const_records(self._piece_edges(lo, hi), value, self._dtype))

    def result(self) -> BucketRecords:
        """The records of every bucket fed so far, in row order (copies)."""
        keep = np.flatnonzero(self._seen)
        st = self._state
        return _records([getattr(st, name)[keep] for name in _FIELDS])


# ------------------------------------------------------------------------------ the pyramid
class PyramidBuilder:
    """Levels emit_from .. top of an n-row column, fed in row order over any block boundaries.
    Bit-identical results for any boundaries; carries < 64 values or records per level [DC13].

    Every level (also those below ``emit_from``, which are computed but never emitted) keeps one
    partial record of its current bucket; a block becomes level-1 pieces by reshaping, and the
    pieces of each level are merged 64 at a time into those of the next. A record is emitted as
    soon as its bucket's rows are all fed, so the last (partial) bucket of every level is
    emitted with the column's last row."""

    __slots__ = ("_carry", "_done", "_dtype", "_emit_from", "_n", "_pending", "_taken", "_top")

    def __init__(
        self, n: int, dtype: np.dtype[Any], *, emit_from: int = 1, top: int | None = None
    ) -> None:
        if n < 0:
            raise ValueError(f"a column has at least 0 rows, not {n}")
        self._n = n
        self._dtype = agg_dtype(dtype)
        self._top = top_level(n) if top is None else top
        if not 1 <= emit_from <= self._top:
            raise ValueError(f"cannot emit levels {emit_from}..{self._top}")
        self._emit_from = emit_from
        self._done = 0
        self._carry: list[BucketRecords | None] = [None] * (self._top + 1)
        self._pending: dict[int, list[BucketRecords]] = {lv: [] for lv in self.levels}
        self._taken: dict[int, int] = dict.fromkeys(self.levels, 0)

    @property
    def rows_done(self) -> int:
        return self._done

    @property
    def levels(self) -> range:
        """The levels emitted."""
        return range(self._emit_from, self._top + 1)

    @staticmethod
    def records_emitted(count: int, emit_from: int) -> int:
        """An upper bound of the records a run of ``count`` rows makes the builder emit at every
        level from ``emit_from`` up (a fill segment is split to keep it below
        ``SCAN_FILL_STEP_RECORDS``, 3.5): ``count // 64**L + 2`` per level."""
        if count <= 0:
            return 0
        first = max(1, emit_from)
        return sum(count // FACTOR**lv + 2 for lv in range(first, first + _RECORD_BOUND_LEVELS))

    def _absorb(self, level: int, pieces: BucketRecords) -> None:
        """Merges this block's ``level`` pieces with the carried partial record, keeps the last
        record as the carry while its bucket is incomplete, and queues the complete ones."""
        if pieces.n == 0:
            return
        parts: list[BucketRecords] = []
        carry = self._carry[level]
        if carry is not None:
            parts.append(merge_pieces(carry, pieces.take(0, 1)))
            if pieces.n > 1:
                parts.append(pieces.take(1, pieces.n))
        else:
            parts.append(pieces)
        tail = parts[-1]
        b = level_bucket(level)
        s = int(tail.start[-1])
        end = min((s // b + 1) * b, self._n)
        if int(tail.stop[-1]) < end:
            self._carry[level] = _records([np.array(getattr(tail, name)[-1:]) for name in _FIELDS])
            parts[-1] = tail.take(0, tail.n - 1)
        else:
            self._carry[level] = None
        if level >= self._emit_from:
            self._pending[level].extend(p for p in parts if p.n)

    def _advance(self, count: int) -> tuple[int, int]:
        p = self._done
        q = p + count
        if q > self._n:
            raise ValueError(f"{q:,} rows fed into a column of {self._n:,} rows")
        self._done = q
        return p, q

    def feed(self, values: NDArray[Any]) -> None:
        """The values of the next rows."""
        v = _block(values)
        if v.dtype != self._dtype:
            raise ValueError(f"values of {v.dtype} cannot feed a pyramid of {self._dtype}")
        if v.shape[0] == 0:
            return
        p, _ = self._advance(v.shape[0])
        pieces = aggregate_uniform(v, p, FACTOR)
        self._absorb(1, pieces)
        for level in range(2, self._top + 1):
            b = np.int64(level_bucket(level))
            heads = pieces.start % b == 0
            heads[0] = True
            offsets = np.append(np.flatnonzero(heads), pieces.n)
            pieces = merge_groups(pieces, offsets)
            self._absorb(level, pieces)

    def feed_constant(self, count: int, value: object) -> None:
        """``count`` rows that all hold ``value`` (a fill run), by arithmetic: whole buckets of
        every emitted level directly, partial ones merged with the carries; cost
        O(records emitted)."""
        if count < 0:
            raise ValueError(f"a run has at least 0 rows, not {count}")
        if count == 0:
            return
        scalar = _agg_scalar(value, self._dtype)
        p, q = self._advance(count)
        for level in range(1, self._top + 1):
            b = level_bucket(level)
            head_end = min((p // b + 1) * b, q)
            if level >= self._emit_from:
                inner = (
                    np.arange(head_end, q, b, dtype=np.int64)
                    if head_end < q
                    else np.empty(0, dtype=np.int64)
                )
                edges = np.concatenate([np.array([p], np.int64), inner, np.array([q], np.int64)])
            else:  # only the two partial ends matter for the carry of a level never emitted
                tail_start = max(head_end, ((q - 1) // b) * b)
                edges = _dedupe(np.array([p, head_end, tail_start, q], dtype=np.int64))
            self._absorb(level, const_records(edges, scalar[0], self._dtype))

    def finish(self) -> None:
        """Checks that every row was fed. The last (partial) bucket of each level was emitted with
        the last row, so nothing is carried after this."""
        if self._done != self._n:
            raise ValueError(f"only {self._done:,} of {self._n:,} rows were fed")
        if any(c is not None for c in self._carry):
            raise ValueError("a partial bucket is left after the last row")

    def take_deltas(self) -> tuple[PyramidLevel, ...]:
        """Per emitted level, the complete records since the last call (possibly none)."""
        out: list[PyramidLevel] = []
        for level in self.levels:
            parts = self._pending[level]
            self._pending[level] = []
            rec = BucketRecords.concat(parts) if parts else BucketRecords.empty(self._dtype)
            out.append(PyramidLevel.from_records(level, self._n, self._taken[level], rec))
            self._taken[level] += rec.n
        return tuple(out)


# ------------------------------------------------------------------------------ serving
@dataclass(frozen=True, slots=True, eq=False)
class Served:
    records: BucketRecords  # one merged record per served bucket, in row order
    levels: tuple[int, ...]  # the levels used, finest first
    unresolved: tuple[int, int] | None  # rows of buckets narrower than the finest level given


def _int_cumsum(a: IntArray) -> IntArray:
    """The running sum of an int64 array, in calls of at most :data:`GIL_CALL_MAX` elements
    (an integer cumsum holds the GIL, rule 29)."""
    out = np.empty(a.shape[0], dtype=np.int64)
    carry = 0
    for s in range(0, a.shape[0], GIL_CALL_MAX):
        part = out[s : s + GIL_CALL_MAX]
        np.cumsum(a[s : s + GIL_CALL_MAX], out=part)
        if carry:
            part += np.int64(carry)
        carry = int(part[-1])
    return out


def _concat_ranges(lo: IntArray, hi: IntArray) -> tuple[IntArray, IntArray]:
    """The integers of the ranges ``[lo[i], hi[i])`` one after another, and the offsets of the
    ranges in that sequence (``len(lo) + 1`` of them, the last one its length); vectorised
    without ``np.repeat`` (rule 29)."""
    offsets = np.zeros(lo.shape[0] + 1, dtype=np.int64)
    offsets[1:] = _int_cumsum(hi - lo)
    pos = np.arange(int(offsets[-1]), dtype=np.int64)
    which = np.searchsorted(offsets, pos, side="right") - 1
    out: IntArray = lo[which] + (pos - offsets[which])
    return out, offsets


def _level_records_at(level: PyramidLevel, idx: IntArray) -> BucketRecords:
    """The records ``idx`` (absolute indices inside the level's window, increasing) with
    absolute rows, in new arrays."""
    i = idx - np.int64(level.j0)
    b = np.int64(level.bucket)
    start = idx * b
    stop = start + np.minimum(b, np.int64(level.n) - start)
    off_min = level.imin_off[i].astype(np.int64)
    off_max = level.imax_off[i].astype(np.int64)
    return BucketRecords(
        start,
        stop,
        level.vmin[i],
        level.vmax[i],
        level.first[i],
        level.last[i],
        np.where(off_min >= b, np.int64(-1), start + off_min),
        np.where(off_max >= b, np.int64(-1), start + off_max),
        level.nbad[i].astype(np.int64),
    )


def _fit_width(width: IntArray) -> IntArray | int:
    """The bucket widths the level choice compares: the widths themselves, or for buckets of
    one width (a linear axis, where pixel edges give widths ``q`` and ``q + 1`` and the end
    buckets may be cut short) their largest width, for every bucket, so that all of them take
    one level (3.6 #5)."""
    nb = width.shape[0]
    inner = width[1:-1] if nb >= 3 else width
    top = int(inner.max())
    if top - int(inner.min()) <= 1 and int(width[0]) <= top + 1 and int(width[-1]) <= top + 1:
        return int(width.max())
    return width


def _claims(
    lo: IntArray, hi: IntArray, level: IntArray
) -> tuple[IntArray, IntArray, NDArray[np.intp]]:
    """The rows each run keeps when snapped runs overlap: every row goes to the coarsest run
    whose span ``[lo, hi)`` holds it (the earlier run between two of one level). Returns the
    claimed pieces ``(u, v, run)`` in row order; a run may keep none, one or several."""
    cuts = np.unique(np.concatenate([lo, hi]))
    i_lo = np.searchsorted(cuts, lo)
    i_hi = np.searchsorted(cuts, hi)
    owner = np.full(cuts.shape[0] - 1, -1, dtype=np.intp)
    # Lowest priority first, so that the last write is the coarsest, earliest run.
    order = np.lexsort((-np.arange(lo.shape[0]), level))
    for k in order.tolist():
        owner[i_lo[k] : i_hi[k]] = k
    change = np.flatnonzero(owner[1:] != owner[:-1]) + 1
    first = np.concatenate([[0], change]).astype(np.intp)
    end = np.concatenate([change, [owner.shape[0]]]).astype(np.intp)
    kept = owner[first] >= 0
    return cuts[first[kept]], cuts[end[kept]], owner[first[kept]]


def serve(levels: Sequence[PyramidLevel], edges: IntArray, *, max_records: int) -> Served:
    """The records of the buckets ``[edges[j], edges[j+1])`` merged from ``levels`` with a level
    per bucket (3.6 #5): the finest level that covers the bucket with at most
    ``max(1, max_records // buckets)`` records in it (``ceil(width / 64**L)``), else the
    coarsest level that covers it; buckets no level covers are left out [DC3][DC12][CR6].

    - Buckets of one width (widths ``q`` and ``q + 1`` inside, the end buckets possibly cut
      short: a linear axis) are all compared at their largest width, so every bucket takes
      one level, the finest within ``max_records``.
    - Runs of buckets on one level are snapped to that level's records, a boundary between two
      runs to the coarser of their levels, and buckets that collapse onto one record merge.
    - Where snapping makes runs overlap (a narrow run between two coarser ones), every row goes
      to the coarsest run that spans it (the earlier one between equals).
    - ``unresolved`` is the row range of the buckets narrower than the finest level given,
      where raw rows would be exact.

    Vectorised: the cost grows with the buckets and records, not with the number of runs
    (an irregular X column makes the level alternate from bucket to bucket)."""
    lv = sorted(levels, key=lambda x: x.level)
    if not lv:
        return Served(BucketRecords.empty(np.dtype(np.float64)), (), None)
    if len({x.level for x in lv}) != len(lv):
        raise ValueError("serve takes each level once")
    n = lv[0].n
    dt = lv[0].vmin.dtype
    if any(x.n != n or x.vmin.dtype != dt for x in lv):
        raise ValueError("serve takes levels of one column")
    e = np.clip(np.asarray(edges, dtype=np.int64).reshape(-1), 0, np.int64(n))
    if e.shape[0] >= 2 and bool(np.any(e[1:] < e[:-1])):
        raise ValueError("bucket edges must be non-decreasing")
    empty = Served(BucketRecords.empty(dt), (), None)
    if e.shape[0] < 2:
        return empty
    keep = e[1:] > e[:-1]
    s = e[:-1][keep]
    t = e[1:][keep]
    nb = s.shape[0]
    if nb == 0:
        return empty
    width = t - s
    narrow = np.flatnonzero(width < lv[0].bucket)
    unresolved = None if narrow.shape[0] == 0 else (int(s[narrow[0]]), int(t[narrow[-1]]))

    # The level of each bucket (an index into lv; -1: no level covers it). A bucket fits level
    # L when ceil(width / 64**L) <= per, that is width <= per * 64**L.
    fit_width = _fit_width(width)
    per = max(1, max_records // nb)
    choice = np.full(nb, -1, dtype=np.intp)
    covered: list[BoolArray] = []
    for i, level in enumerate(lv):
        cov_lo, cov_hi = level.rows
        cov = (s >= np.int64(cov_lo)) & (t <= np.int64(cov_hi))
        covered.append(cov)
        fits = fit_width <= np.int64(min(per * level.bucket, _I64_MAX))
        choice[cov & fits & (choice < 0)] = i
    for i in range(len(lv) - 1, -1, -1):  # nothing fits: the coarsest level covering the bucket
        choice[covered[i] & (choice < 0)] = i

    # Runs of buckets on one level.
    cut = np.flatnonzero(choice[1:] != choice[:-1]) + 1
    run_a = np.concatenate([[0], cut]).astype(np.int64)
    run_z = np.concatenate([cut, [nb]]).astype(np.int64)
    run_c = choice[run_a]
    if run_a.shape[0] == 1:  # one level for every bucket: snap every edge to it
        if int(run_c[0]) < 0:
            return Served(BucketRecords.empty(dt), (), unresolved)
        return _serve_one(lv[int(run_c[0])], np.concatenate([s, t[-1:]]), unresolved)

    # Boundaries snapped to the coarser level of the buckets on either side.
    sizes = np.array([1, *(x.bucket for x in lv)], dtype=np.int64)  # by choice + 1
    side = np.zeros(nb + 1, dtype=np.intp)
    side[:-1] = choice + 1
    side[1:] = np.maximum(side[1:], choice + 1)  # levels are sorted: the larger index is coarser
    snapped = _snap(np.concatenate([s, t[-1:]]), sizes[side], n)

    # Run spans clipped to the records of their level.
    chosen = run_c >= 0
    run_a, run_z, run_c = run_a[chosen], run_z[chosen], run_c[chosen]
    rows = np.array([x.rows for x in lv], dtype=np.int64).reshape(-1, 2)
    lo = np.maximum(snapped[run_a], rows[run_c, 0])
    hi = np.minimum(snapped[run_z], rows[run_c, 1])
    valid = hi > lo
    run_a, run_z, run_c, lo, hi = run_a[valid], run_z[valid], run_c[valid], lo[valid], hi[valid]
    if run_a.shape[0] == 0:
        return Served(BucketRecords.empty(dt), (), unresolved)
    if bool(np.all(hi[:-1] <= lo[1:])):  # disjoint runs in row order: every run keeps its span
        piece_u, piece_v, piece_run = lo, hi, np.arange(lo.shape[0], dtype=np.intp)
    else:
        level_no = np.array([x.level for x in lv], dtype=np.int64)
        piece_u, piece_v, piece_run = _claims(lo, hi, level_no[run_c])

    # One entry per bucket of each piece: the bucket's snapped rows clamped into the piece.
    pa = run_a[piece_run]
    pz = run_z[piece_run]
    j, offsets = _concat_ranges(pa, pz)
    which = np.searchsorted(offsets, np.arange(j.shape[0], dtype=np.int64), side="right") - 1
    u = piece_u[which]
    v = piece_v[which]
    left = np.where(j == pa[which], u, np.clip(snapped[j], u, v))
    right = np.where(j == pz[which] - 1, v, np.clip(snapped[j + 1], u, v))
    alive = right > left
    left, right = left[alive], right[alive]
    entry_c = run_c[piece_run][which][alive]

    # The records of each entry merged, one level at a time, in row order.
    parts: list[tuple[NDArray[np.intp], BucketRecords]] = []
    for i, level in enumerate(lv):
        mine = np.flatnonzero(entry_c == i)
        if mine.shape[0]:
            parts.append((mine, _merge_entries(level, left[mine], right[mine])))
    if len(parts) == 1:
        merged = parts[0][1]
    else:
        count = left.shape[0]
        out: list[NDArray[Any]] = [np.empty(count, dtype=np.int64) for _ in range(2)]
        out += [np.empty(count, dtype=dt) for _ in range(4)]
        out += [np.empty(count, dtype=np.int64) for _ in range(3)]
        for mine, rec in parts:
            for dst, name in zip(out, _FIELDS, strict=True):
                dst[mine] = getattr(rec, name)
        merged = _records(out)
    used = tuple(lv[i].level for i in range(len(lv)) if bool(np.any(entry_c == i)))
    return Served(merged, used, unresolved)


def _merge_entries(level: PyramidLevel, left: IntArray, right: IntArray) -> BucketRecords:
    """One record per row range ``[left[k], right[k])`` (increasing, disjoint, on the level's
    record boundaries), merged from ``level``'s records."""
    b = np.int64(level.bucket)
    first_rec = left // b
    end_rec = -(-right // b)
    if bool(np.all(first_rec[1:] == end_rec[:-1])):  # one stretch of records: views
        base = int(first_rec[0])
        groups = np.append(first_rec, end_rec[-1]) - np.int64(base)
        return merge_groups(level.records(base, int(end_rec[-1])), groups)
    idx, groups = _concat_ranges(first_rec, end_rec)
    return merge_groups(_level_records_at(level, idx), groups)


def _serve_one(level: PyramidLevel, bounds: IntArray, unresolved: tuple[int, int] | None) -> Served:
    """Every bucket on ``level``: the edges snapped to its records and clipped to the rows it
    holds, collapsed buckets merged."""
    lo, hi = level.rows
    e = _dedupe(np.clip(_snap(bounds, level.bucket, level.n), lo, hi))
    if e.shape[0] < 2:
        return Served(BucketRecords.empty(level.vmin.dtype), (), unresolved)
    return Served(_merge_entries(level, e[:-1], e[1:]), (level.level,), unresolved)


# ------------------------------------------------------------------------------ line points
@dataclass(frozen=True, slots=True, eq=False)
class LinePoints:
    x: FloatArray  # plot coordinates
    y: FloatArray
    rows: IntArray  # the source row of each point
    values: NDArray[Any]  # the aggregated stored value (agg dtype), for exact readouts
    x_exact: BoolArray  # x is the stored X of that row (False: interpolated on levels)

    @property
    def nbytes(self) -> int:
        """Bytes of the arrays (at most 33 per point for values of 8 bytes or less)."""
        arrays = (self.x, self.y, self.rows, self.values, self.x_exact)
        return sum(int(a.nbytes) for a in arrays)


def _default_y(values: NDArray[Any]) -> FloatArray:
    y: FloatArray = values.astype(np.float64)
    if values.dtype == _I64:
        y[values == NAT] = np.nan
    return y


def line_points(
    rec: BucketRecords,
    *,
    x_of_rows: Callable[[IntArray], tuple[FloatArray, BoolArray]] | None = None,
    y_of_values: Callable[[NDArray[Any]], FloatArray] | None = None,
    gap_marker: bool = True,
) -> LinePoints:
    """The points pyqtgraph draws for ``rec`` [DC10]: per bucket, in row order, its first value
    (row ``start``), the earlier and the later extreme, and its last value (row ``stop - 1``);
    every non-finite y (a NaN or ±Inf first or last value) is NaN, a bucket without a finite
    value has NaN y at its extremes (rows ``start``), and with
    ``gap_marker`` a 5th point ``(x of last, NaN)`` follows every bucket whose non-finite values
    are not all at its first and last row, so any non-finite value inside a pixel breaks the
    line there (product decision 7 #12). ``x_of_rows`` maps rows to plot x and ``x_exact``
    (default: the rows, all exact), ``y_of_values`` maps values to plot y (default: float64,
    :data:`NAT` as NaN). Length ``4 * buckets + markers``; x is non-decreasing."""
    nb = rec.n
    dt = rec.vmin.dtype
    none = rec.imin < 0
    any_none = bool(none.any())
    swap = rec.imax < rec.imin
    markers: BoolArray | None = None
    bad_first = _bad_mask(rec.first)
    bad_last = _bad_mask(rec.last)
    if gap_marker and bad_first is not None and bad_last is not None:
        markers = rec.nbad > bad_first.astype(np.int64) + bad_last.astype(np.int64)
        if not bool(markers.any()):
            markers = None
    k = 4 if markers is None else 5  # points per bucket before the markers are picked
    rows_flat = np.empty(nb * k, dtype=np.int64)  # owned arrays, filled column by column
    vals_flat = np.empty(nb * k, dtype=dt)
    rows_k = rows_flat.reshape(nb, k)
    rows_k[:, 0] = rec.start
    rows_k[:, 1] = np.where(swap, rec.imax, rec.imin)
    rows_k[:, 2] = np.where(swap, rec.imin, rec.imax)
    rows_k[:, 3] = rec.stop - 1
    vals_k = vals_flat.reshape(nb, k)
    vals_k[:, 0] = rec.first
    vals_k[:, 1] = np.where(swap, rec.vmax, rec.vmin)
    vals_k[:, 2] = np.where(swap, rec.vmin, rec.vmax)
    vals_k[:, 3] = rec.last
    if any_none:  # no finite value: the extremes sit at the bucket's first row, as gaps
        rows_k[none, 1] = rec.start[none]
        rows_k[none, 2] = rec.start[none]
    if markers is None:
        rows = rows_flat
        values = vals_flat
        gaps: BoolArray | None = None
        if any_none:
            gaps = np.zeros(nb * 4, dtype=np.bool_)
            gaps.reshape(nb, 4)[none, 1:3] = True
    else:
        rows_k[:, 4] = rec.stop - 1
        vals_k[:, 4] = _none_value(dt)
        keep = np.ones((nb, 5), dtype=np.bool_)
        keep[:, 4] = markers
        gap5 = np.zeros((nb, 5), dtype=np.bool_)
        gap5[:, 1] = none
        gap5[:, 2] = none
        gap5[:, 4] = True
        rows = rows_k[keep]
        values = vals_k[keep]
        gaps = gap5[keep]
    y = _default_y(values) if y_of_values is None else np.array(y_of_values(values), np.float64)
    if y.shape != rows.shape:
        raise ValueError("x_of_rows and y_of_values must give one value per point")
    if gaps is not None:
        y[gaps] = np.nan
    bad_y = ~np.isfinite(y)
    if bool(bad_y.any()):
        y[bad_y] = np.nan  # NaN and ±Inf break the line alike [DC10]
    if x_of_rows is None:
        x = rows.astype(np.float64)
        exact = np.ones(rows.shape[0], dtype=np.bool_)
    else:
        xx, ee = x_of_rows(rows)
        x = np.array(xx, dtype=np.float64)
        exact = np.array(ee, dtype=np.bool_)
    if x.shape != rows.shape or exact.shape != rows.shape or y.shape != rows.shape:
        raise ValueError("x_of_rows and y_of_values must give one value per point")
    return LinePoints(x, y, rows, values, exact)

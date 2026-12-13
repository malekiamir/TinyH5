"""Brute-force and exact references for Milestone 4's core tests (contract 8.1.1).

Everything here is written for clarity, not speed, and independently of the code under test:
it imports only the standard library and NumPy (never ``tinyh5.core.decimate`` or
``tinyh5.core.stats``), so a test compares two implementations, not one with itself.

* **M4 records** (contract 4.1.1, [DC1][DC4]): :func:`brute_m4` loops over the buckets in
  Python; :func:`reduceat_level` builds a pyramid level with ``np.fmin.reduceat`` (a second,
  vectorised formulation). Both return :class:`BruteRecords`, whose fields are named as
  ``decimate.BucketRecords``; :func:`compare_records` reports the fields that differ.
* **Edges**: :func:`even_edges_ref` (Python ints [DC9]); the device-pixel grid of 3.6 #2 from
  an explicit mapping in Python floats, per boundary (:func:`brute_boundaries`,
  :func:`brute_pixel_edges`), its exact rational counterpart (:func:`exact_pixel_edges`); X
  buckets of a monotonic X column over its finite rows (:func:`brute_x_buckets`,
  :func:`buckets_of_rows`) [CS3][DC20]; :func:`brute_fill_forward`.
* **Monotonicity** of the finite subsequence (:func:`brute_sortedness`) [DC19].
* **Statistics**: exact mean and population variance with rational arithmetic
  (:func:`exact_moments`, exact sums of float mantissas and Python ints; ``Fraction`` results),
  the overflow-safe scaled ``fsum`` (``fsum(x / 2**k) / n * 2**k``) [TS5], exact counts and
  min/max in the source kind (:func:`brute_counts`) [DC14].
* **Histograms**: NumPy's uniform edges, built at half scale where ``hi - lo`` overflows
  (:func:`histogram_edges`) [TS5]; :func:`brute_histogram`; exact integer bins
  (:func:`int_histogram`) and their display edges ``lo - 0.5 + j*k*w0``; the 2-D density by
  ``np.histogram2d`` of the (log10-mapped) pairs (:func:`brute_density`) [DC16][DC18].
* **Raster**: the column-coverage model of a 1 px polyline (:func:`raster_columns`,
  :func:`diff_pixels`), a port of ``$M4/probe-decim/raster_check.py`` [DC2].

Conventions (contract 4.1.1 and rule 30): a value is non-finite when it is NaN or ±Inf, or, for
int64 time data (``nat=True``), the NaT code :data:`NAT`; a bucket with no finite value has
``vmin = vmax = NaN`` (floats) or :data:`NAT` (int64 time data) and ``imin = imax = -1``;
``first``/``last`` are the raw values at the bucket's first and last row. Tests compare with
``equal_nan=True`` and never assert the sign of zero.
"""

from __future__ import annotations

import bisect
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DBL_MAX",
    "FACTOR",
    "FINE_BINS",
    "M4_FIELDS",
    "NAT",
    "NO_POSITION",
    "BruteRecords",
    "DensityRef",
    "ExactMoments",
    "HistogramRef",
    "IntHistogramRef",
    "Sortedness",
    "agg_values",
    "boundary_ambiguity",
    "brute_boundaries",
    "brute_counts",
    "brute_density",
    "brute_fill_forward",
    "brute_histogram",
    "brute_level",
    "brute_m4",
    "brute_pixel_edges",
    "brute_sortedness",
    "brute_x_buckets",
    "buckets_of_rows",
    "compare_records",
    "diff_pixels",
    "even_edges_ref",
    "exact_mean_std",
    "exact_moments",
    "exact_pixel_edges",
    "fraction_sqrt",
    "histogram_edges",
    "int_display_edges",
    "int_histogram",
    "level_edges",
    "nonfinite",
    "raster_columns",
    "reduceat_level",
    "scaled_fsum_mean_std",
]

#: Records per bucket of the next level (contract 4.1.1 ``decimate.FACTOR``).
FACTOR: Final = 64
#: The int64 code of NaT: a non-finite value in int64 time data.
NAT: Final = int(np.iinfo(np.int64).min)
DBL_MAX: Final = float(np.finfo(np.float64).max)
#: Fine bins of the fixed histogram (contract 4.1.2 ``stats.FINE_BINS``).
FINE_BINS: Final = 72_000
#: Field names of an M4 record set, as ``decimate.BucketRecords`` names them.
M4_FIELDS: Final = ("start", "stop", "vmin", "vmax", "first", "last", "imin", "imax", "nbad")
#: :func:`brute_x_buckets` for a row whose X value is non-finite (it has no position).
NO_POSITION: Final = -2

type Array = NDArray[Any]
type IntArray = NDArray[np.int64]
type FloatArray = NDArray[np.float64]


# ---------------------------------------------------------------------------------- values
def agg_values(values: Array, selector: str = "value") -> Array:
    """The aggregation values of contract 4.1.1 (``agg_dtype`` / ``to_real``), written out:
    bool -> uint8, float16 -> float32 (exact), complex -> the selected part (``"abs"``,
    ``"phase"``, ``"real"``, ``"imag"``; c8 -> float32, c16 -> float64), datetime64 and
    timedelta64 -> int64 counts of their unit (NaT -> :data:`NAT`), other ints and floats
    unchanged. ``selector`` may be a ``decimate.Selector`` (a ``StrEnum``)."""
    a = np.asarray(values)
    kind = a.dtype.kind
    part = str(selector)
    if kind == "c":
        real = np.dtype(np.float32) if a.dtype.itemsize <= 8 else np.dtype(np.float64)
        if part == "abs":
            out = np.abs(a)
        elif part == "phase":
            out = np.angle(a)
        elif part == "real":
            out = a.real
        elif part == "imag":
            out = a.imag
        else:
            raise ValueError(f"complex values need a part (abs, phase, real, imag), not {part!r}")
        return np.asarray(out, dtype=real)
    if part != "value":
        raise ValueError(f"the part {part!r} applies to complex values only, not to {a.dtype}")
    if kind == "b":
        return a.astype(np.uint8)
    if kind == "f" and a.dtype.itemsize == 2:
        return a.astype(np.float32)
    if kind in "mM":
        native = a.astype(a.dtype.newbyteorder("="), copy=False)
        return np.ascontiguousarray(native).view(np.int64)
    if kind in "iuf":
        return a
    raise ValueError(f"no aggregation values for dtype {a.dtype}")


def nonfinite(values: Array, *, nat: bool = False) -> NDArray[np.bool_]:
    """True where a value is NaN or ±Inf (floats), or :data:`NAT` (int64 with ``nat``)."""
    a = np.asarray(values)
    if a.dtype.kind == "f":
        return ~np.isfinite(a)
    if nat and a.dtype.kind == "i" and a.dtype.itemsize == 8:
        return np.asarray(a == NAT)
    return np.zeros(a.shape, dtype=np.bool_)


def _none_value(dtype: np.dtype[Any]) -> object:
    """The vmin/vmax of a bucket without a finite value."""
    if dtype.kind == "f":
        return math.nan
    return NAT  # only int64 time data can have a bucket without a finite value


# ---------------------------------------------------------------------------------- records
@dataclass(frozen=True, slots=True, eq=False)
class BruteRecords:
    """M4 records of consecutive buckets ``[start[j], stop[j])``; the fields of
    ``decimate.BucketRecords``. ``vmin``/``vmax``/``first``/``last`` have the aggregation dtype;
    the others are int64."""

    start: IntArray
    stop: IntArray
    vmin: Array
    vmax: Array
    first: Array
    last: Array
    imin: IntArray
    imax: IntArray
    nbad: IntArray

    @property
    def n(self) -> int:
        return int(self.start.shape[0])

    def take(self, j0: int, j1: int) -> BruteRecords:
        return BruteRecords(*(getattr(self, name)[j0:j1] for name in M4_FIELDS))


def _same(a: Array, b: Array, *, bitwise: bool) -> bool:
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        return False
    if bitwise and x.dtype.kind == y.dtype.kind == "f" and x.dtype.itemsize == y.dtype.itemsize:
        width = np.dtype(f"u{x.dtype.itemsize}")
        native = x.dtype.newbyteorder("=")
        xb = x.astype(native, copy=False).view(width)
        yb = y.astype(native, copy=False).view(width)
        return bool(np.array_equal(xb, yb))
    if x.dtype.kind in "fc" or y.dtype.kind in "fc":
        return bool(np.array_equal(x, y, equal_nan=True))
    return bool(np.array_equal(x, y))  # integers compare exactly, uint64 above 2**63 included


def compare_records(
    got: object,
    want: object,
    *,
    fields: Sequence[str] = M4_FIELDS,
    bitwise_first_last: bool = True,
) -> list[str]:
    """The names of the record fields that differ, with the first differing bucket (``[]``
    when every field matches). Floats compare with ``equal_nan=True`` (so ``-0.0 == 0.0``);
    ``first`` and ``last`` are raw values copied bit for bit and compare bitwise unless
    ``bitwise_first_last`` is False. Works on any objects with these attributes."""
    problems: list[str] = []
    for name in fields:
        a = np.asarray(getattr(got, name))
        b = np.asarray(getattr(want, name))
        bitwise = bitwise_first_last and name in ("first", "last")
        if _same(a, b, bitwise=bitwise):
            continue
        if a.shape != b.shape:
            problems.append(f"{name}: shape {a.shape} != {b.shape}")
            continue
        index = next(
            j for j in range(a.shape[0]) if not _same(a[j : j + 1], b[j : j + 1], bitwise=bitwise)
        )
        problems.append(f"{name}[{index}]: {a[index]!r} != {b[index]!r}")
    return problems


def _records(cols: dict[str, list[Any]], dtype: np.dtype[Any]) -> BruteRecords:
    """Records from one list per field of :data:`M4_FIELDS`."""
    ints = {"start", "stop", "imin", "imax", "nbad"}
    arrays = [
        np.array(cols[name], dtype=np.int64 if name in ints else dtype).reshape(-1)
        for name in M4_FIELDS
    ]
    return BruteRecords(*arrays)


def brute_m4(
    values: Array,
    row0: int,
    edges: Sequence[int] | IntArray,
    *,
    nat: bool = False,
    selector: str = "value",
) -> BruteRecords:
    """M4 records of ``values`` (rows ``row0 ..``) over the buckets ``[edges[j], edges[j+1])``,
    one Python loop iteration per bucket [DC1]. ``values`` are raw: :func:`agg_values` is
    applied first (``selector`` for complex values). Edges must be non-decreasing and inside
    the rows given; empty buckets (repeated edges) are left out, as ``M4Accumulator.result``
    leaves them out."""
    v = agg_values(values, selector)
    e = [int(x) for x in edges]
    if any(b < a for a, b in itertools.pairwise(e)):
        raise ValueError("edges must be non-decreasing")
    if e and (e[0] < row0 or e[-1] > row0 + v.shape[0]):
        raise ValueError(f"edges {e[0]}..{e[-1]} leave the rows {row0}..{row0 + v.shape[0]}")
    cols: dict[str, list[Any]] = {name: [] for name in M4_FIELDS}
    for s, t in itertools.pairwise(e):
        if t == s:
            continue
        seg = v[s - row0 : t - row0]
        bad = nonfinite(seg, nat=nat)
        good = np.flatnonzero(~bad)
        if good.size:
            finite = seg[good]
            lo, hi = finite.min(), finite.max()
            imin = s + int(good[np.flatnonzero(finite == lo)[0]])
            imax = s + int(good[np.flatnonzero(finite == hi)[0]])
        else:
            lo = hi = _none_value(v.dtype)
            imin = imax = -1
        for name, value in (
            ("start", s),
            ("stop", t),
            ("vmin", lo),
            ("vmax", hi),
            ("first", seg[0]),
            ("last", seg[-1]),
            ("imin", imin),
            ("imax", imax),
            ("nbad", int(bad.sum())),
        ):
            cols[name].append(value)
    return _records(cols, v.dtype)


def level_edges(n: int, level: int) -> IntArray:
    """Row edges of level ``level`` (>= 1) of an ``n``-row column: ``j * 64**level`` clipped to
    ``n`` (Python ints: ``64**11`` is beyond int64)."""
    if level < 1:
        raise ValueError(f"levels start at 1, not {level}")
    b = FACTOR**level
    count = -(-n // b)
    return np.array([min(j * b, n) for j in range(count + 1)] if n else [0], dtype=np.int64)


def brute_level(
    values: Array, level: int, *, nat: bool = False, selector: str = "value"
) -> BruteRecords:
    """Level ``level`` of the pyramid of ``values`` by :func:`brute_m4`: record ``j`` covers rows
    ``[j * 64**level, min((j + 1) * 64**level, n))``."""
    v = np.asarray(values)
    return brute_m4(v, 0, level_edges(v.shape[0], level), nat=nat, selector=selector)


def reduceat_level(
    values: Array, level: int, *, nat: bool = False, selector: str = "value"
) -> BruteRecords:
    """Level ``level`` of the pyramid by ``np.fmin.reduceat`` / ``np.fmax.reduceat`` over the
    values with their non-finite ones masked (contract 8.1.1); the first rows of the extremes
    by a masked ``np.minimum.reduceat`` of row numbers. Vectorised, so it suits levels of a few
    hundred thousand rows where :func:`brute_level` loops per bucket."""
    v = agg_values(values, selector)
    n = int(v.shape[0])
    if n == 0:
        return _records({name: [] for name in M4_FIELDS}, v.dtype)
    edges = level_edges(n, level)
    starts = edges[:-1]
    stops = edges[1:]
    sizes = stops - starts
    bad = nonfinite(v, nat=nat)
    if v.dtype.kind == "f":
        masked = np.where(bad, np.nan, v).astype(v.dtype, copy=False)
        vmin = np.fmin.reduceat(masked, starts)
        vmax = np.fmax.reduceat(masked, starts)
    else:
        info = np.iinfo(v.dtype)
        vmin = np.minimum.reduceat(np.where(bad, info.max, v).astype(v.dtype), starts)
        vmax = np.maximum.reduceat(np.where(bad, info.min, v).astype(v.dtype), starts)
    nbad = np.add.reduceat(bad.astype(np.int64), starts)
    none = nbad == sizes
    if v.dtype.kind != "f" and none.any():
        vmin[none] = NAT
        vmax[none] = NAT
    rows = np.arange(n, dtype=np.int64)
    bucket = np.repeat(np.arange(starts.shape[0]), sizes)
    imin = np.minimum.reduceat(np.where(~bad & (v == vmin[bucket]), rows, n), starts)
    imax = np.minimum.reduceat(np.where(~bad & (v == vmax[bucket]), rows, n), starts)
    imin[none] = -1
    imax[none] = -1
    return BruteRecords(
        starts.copy(),
        stops.copy(),
        vmin,
        vmax,
        v[starts].copy(),
        v[stops - 1].copy(),
        imin.astype(np.int64),
        imax.astype(np.int64),
        nbad.astype(np.int64),
    )


# ---------------------------------------------------------------------------------- edges
def even_edges_ref(start: int, stop: int, nbuckets: int) -> list[int]:
    """``start + (i * (stop - start)) // nbuckets`` in Python ints, ``i = 0 .. nbuckets``
    [DC9]: exact for any length."""
    if nbuckets < 1:
        raise ValueError(f"need at least one bucket, not {nbuckets}")
    n = stop - start
    return [start + (i * n) // nbuckets for i in range(nbuckets + 1)]


def _grid_columns(left_dev: float, width_dev: float, stride: int) -> tuple[int, int]:
    """``(k0, k1)``: the boundary indices ``floor(left / stride) .. ceil((left + width) /
    stride)`` of contract 4.1.1 ``PixelGrid``."""
    if stride < 1 or not width_dev > 0:
        raise ValueError(f"need stride >= 1 and width > 0, not {stride}, {width_dev}")
    return math.floor(left_dev / stride), math.ceil((left_dev + width_dev) / stride)


def brute_boundaries(
    x0: float,
    x1: float,
    left_dev: float,
    width_dev: float,
    *,
    stride: int = 1,
    log_x: bool = False,
) -> list[float]:
    """The data value at each bucket boundary of the device-pixel grid, one Python float per
    boundary: ``c = stride * k`` for ``k = floor(left/stride) .. ceil((left+width)/stride)``,
    ``v = x0 + (c - left_dev) * (x1 - x0) / width_dev`` evaluated left to right as written in
    contract 4.1.1, then ``10 ** v`` under ``log_x`` (an overflow gives ``inf``)."""
    k0, k1 = _grid_columns(left_dev, width_dev, stride)
    out: list[float] = []
    for k in range(k0, k1 + 1):
        c = float(stride * k)
        v = x0 + (c - left_dev) * (x1 - x0) / width_dev
        if log_x:
            try:
                v = 10.0**v
            except OverflowError:
                v = math.inf
        out.append(v)
    return out


def _edge_of(value: float | Fraction, n: int) -> int:
    """``ceil(value)`` clipped to ``[0, n]`` (row index X)."""
    if value <= 0:
        return 0
    if value >= n:
        return n
    return math.ceil(value)


def _dedupe(edges: list[int]) -> IntArray:
    out: list[int] = []
    for e in edges:
        if not out or e != out[-1]:
            out.append(e)
    return np.array(out, dtype=np.int64)


def brute_pixel_edges(
    x0: float,
    x1: float,
    left_dev: float,
    width_dev: float,
    n: int,
    *,
    stride: int = 1,
    log_x: bool = False,
) -> IntArray:
    """Row edges of a row-index X on the device-pixel grid (contract 3.6 #2, ``pixel_edges``):
    ``ceil`` of each :func:`brute_boundaries` value clipped to ``[0, n]``, repeated edges
    dropped [CS1]. Under ``log_x`` the plot coordinate is log10 of the row."""
    bounds = brute_boundaries(x0, x1, left_dev, width_dev, stride=stride, log_x=log_x)
    if any(math.isnan(b) for b in bounds):
        raise ValueError("a boundary is NaN")
    return _dedupe([_edge_of(b, n) for b in bounds])


def exact_pixel_edges(
    x0: float, x1: float, left_dev: float, width_dev: float, n: int, *, stride: int = 1
) -> IntArray:
    """:func:`brute_pixel_edges` (linear X) with every boundary computed exactly in rational
    arithmetic from the same float inputs: where it differs, a float boundary rounded across an
    integer row (:func:`boundary_ambiguity`)."""
    k0, k1 = _grid_columns(left_dev, width_dev, stride)
    fx0, fx1, fleft, fwidth = (Fraction(v) for v in (x0, x1, left_dev, width_dev))
    edges = [
        _edge_of(fx0 + (Fraction(stride * k) - fleft) * (fx1 - fx0) / fwidth, n)
        for k in range(k0, k1 + 1)
    ]
    return _dedupe(edges)


def boundary_ambiguity(
    x0: float, x1: float, left_dev: float, width_dev: float, *, stride: int = 1
) -> list[int]:
    """Boundary positions (0-based, in :func:`brute_boundaries` order) whose exact rational
    value lies within 8 ulps of an integer row: there float rounding decides the row, and an
    implementation that evaluates the same formula in another order may legitimately land one
    row away from :func:`brute_pixel_edges`."""
    k0, k1 = _grid_columns(left_dev, width_dev, stride)
    fx0, fx1, fleft, fwidth = (Fraction(v) for v in (x0, x1, left_dev, width_dev))
    scale = max(abs(x0), abs(x1), 1.0)
    out = []
    for i, k in enumerate(range(k0, k1 + 1)):
        exact = fx0 + (Fraction(stride * k) - fleft) * (fx1 - fx0) / fwidth
        tolerance = Fraction(8 * math.ulp(max(scale, abs(float(exact)))))
        if abs(exact - round(exact)) <= tolerance:
            out.append(i)
    return out


def brute_x_buckets(x: Array, boundaries: Sequence[float], *, nat: bool = False) -> IntArray:
    """For every row of an X block, the bucket its value falls in: ``k`` with
    ``boundaries[k] <= x < boundaries[k + 1]``, ``-1`` below the first boundary,
    ``len(boundaries) - 1`` at or above the last, :data:`NO_POSITION` for a non-finite X (such a
    row has no position, contract 3.6 #9). Compared in Python numbers, so int64 X values above
    2**53 are compared exactly. The same for increasing and decreasing X: the bucket of a value
    does not depend on the order of the rows [CS3][DC20]."""
    bounds = [float(b) for b in boundaries]
    if any(b2 < b1 for b1, b2 in itertools.pairwise(bounds)):
        raise ValueError("boundaries must be non-decreasing")
    a = np.asarray(x)
    bad = nonfinite(a, nat=nat)
    out = np.empty(a.shape[0], dtype=np.int64)
    for i, (value, skip) in enumerate(zip(a.tolist(), bad.tolist(), strict=True)):
        out[i] = NO_POSITION if skip else bisect.bisect_right(bounds, value) - 1
    return out


def buckets_of_rows(edges: Sequence[int] | IntArray, rows: Sequence[int] | IntArray) -> IntArray:
    """The bucket of each row under non-decreasing row ``edges``: ``k`` with
    ``edges[k] <= row < edges[k + 1]``, ``-1`` before the first edge, ``len(edges) - 1`` at or
    after the last (the convention of :func:`brute_x_buckets`)."""
    e = np.asarray(edges, dtype=np.int64)
    r = np.asarray(rows, dtype=np.int64)
    return (np.searchsorted(e, r, side="right") - 1).astype(np.int64)


def brute_fill_forward(x: Array, carry: float | int | None = None, *, nat: bool = False) -> Array:
    """Contract 4.1.1 ``fill_forward``, one row at a time: each non-finite value is replaced by
    the last finite value before it; values before the first finite one take ``carry`` when it
    is given, else the first finite value. An X without any finite value and no carry is
    returned unchanged (a copy)."""
    a = np.array(x, copy=True)
    bad = nonfinite(a, nat=nat)
    good = np.flatnonzero(~bad)
    last: object = carry
    if last is None and good.size:
        last = a[good[0]]
    if last is None:
        return a
    for i in range(a.shape[0]):
        if bad[i]:
            a[i] = last
        else:
            last = a[i]
    return a


# ---------------------------------------------------------------------------------- order
@dataclass(frozen=True, slots=True)
class Sortedness:
    """Sortedness of the finite subsequence (contract 4.1.2 ``MonotonicCheck``)."""

    sorted: str  # "increasing", "decreasing", "constant" or "no"
    non_decreasing: bool
    non_increasing: bool
    first_break_row: int | None
    n_nonfinite: int


def brute_sortedness(x: Array, row0: int = 0, *, nat: bool = False) -> Sortedness:
    """One Python comparison per pair of consecutive finite values (non-finite rows skipped, so
    an inversion hidden behind a NaN counts) [DC19]. ``first_break_row`` is the first row whose
    value is smaller than the previous finite value, or larger when the first change was a
    decrease; ``None`` while the data is sorted. Values compare as Python numbers (uint64 and
    int64 exactly)."""
    a = np.asarray(x)
    bad = nonfinite(a, nat=nat).tolist()
    prev: Any = None
    direction = 0
    non_decreasing = non_increasing = True
    first_break: int | None = None
    for i, (value, skip) in enumerate(zip(a.tolist(), bad, strict=True)):
        if skip:
            continue
        if prev is not None and value != prev:
            step = 1 if value > prev else -1
            if step > 0:
                non_increasing = False
            else:
                non_decreasing = False
            if direction == 0:
                direction = step
            elif step != direction and first_break is None:
                first_break = row0 + i
        prev = value
    if non_decreasing and non_increasing:
        label = "constant"
    elif non_decreasing:
        label = "increasing"
    elif non_increasing:
        label = "decreasing"
    else:
        label = "no"
    return Sortedness(label, non_decreasing, non_increasing, first_break, int(sum(bad)))


# ---------------------------------------------------------------------------------- stats
def brute_counts(values: Array, *, nat: bool = False) -> dict[str, object]:
    """Exact counts and finite min/max in the source kind (Python ints for integers, floats for
    floats; ``None`` without a finite value): ``n``, ``n_finite``, ``n_nan`` (NaN, or NaT with
    ``nat``), ``n_posinf``, ``n_neginf``, ``min``, ``max``."""
    a = np.asarray(values)
    if a.dtype.kind == "f":
        n_nan = int(np.isnan(a).sum())
        n_posinf = int(np.isposinf(a).sum())
        n_neginf = int(np.isneginf(a).sum())
    else:
        n_nan = int(nonfinite(a, nat=nat).sum())
        n_posinf = n_neginf = 0
    finite = a[~nonfinite(a, nat=nat)]
    low: object = None
    high: object = None
    if finite.size:
        low, high = finite.min().item(), finite.max().item()
    return {
        "n": int(a.shape[0]),
        "n_finite": int(finite.shape[0]),
        "n_nan": n_nan,
        "n_posinf": n_posinf,
        "n_neginf": n_neginf,
        "min": low,
        "max": high,
    }


def _shifted_sum(terms: IntArray, shifts: IntArray, term_bits: int) -> int:
    """``sum(terms[i] << shifts[i])`` in Python ints, for int64 ``terms`` of magnitude below
    ``2**term_bits`` and non-negative ``shifts``: grouped by shift, each group summed in int64
    chunks small enough never to overflow."""
    if terms.shape[0] == 0:
        return 0
    order = np.argsort(shifts, kind="stable")
    t = terms[order]
    s = shifts[order]
    cuts = np.flatnonzero(np.diff(s)) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [t.shape[0]]])
    chunk = 1 << max(0, 62 - term_bits)
    total = 0
    for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
        group = t[a:b]
        partial = sum(np.add.reduceat(group, np.arange(0, group.shape[0], chunk)).tolist())
        total += partial << int(s[a])
    return total


def _float_sums(x: FloatArray) -> tuple[Fraction, Fraction]:
    """Exact ``sum(x)`` and ``sum(x * x)`` of finite float64 values as Fractions: each value is
    ``mant * 2**exp`` with an integer ``mant`` of at most 53 bits (``np.frexp``), the squares are
    built from 26/27-bit halves of the mantissa so every partial product fits int64."""
    if x.shape[0] == 0:
        return Fraction(0), Fraction(0)
    frac, exp2 = np.frexp(x)
    mant = np.ldexp(frac, 53).astype(np.int64)  # exact: |mant| < 2**53
    exp = exp2.astype(np.int64) - 53  # x == mant * 2**exp
    low_exp = int(exp.min())
    shift = exp - low_exp
    total = _shifted_sum(mant, shift, 53)
    hi = mant >> 26  # floor, also for negative mantissas
    lo = mant - (hi << 26)  # 0 <= lo < 2**26
    terms = np.concatenate([hi * hi, 2 * hi * lo, lo * lo])
    shifts = np.concatenate([2 * shift + 52, 2 * shift + 26, 2 * shift])
    squares = _shifted_sum(terms, shifts, 55)
    return _scaled(total, low_exp), _scaled(squares, 2 * low_exp)


def _scaled(value: int, exp: int) -> Fraction:
    return Fraction(value << exp) if exp >= 0 else Fraction(value, 1 << -exp)


@dataclass(frozen=True, slots=True)
class ExactMoments:
    """Exact moments of the finite values: their count, sum, mean and population variance
    (``None`` without a finite value)."""

    n: int
    total: Fraction
    mean: Fraction | None
    var: Fraction | None

    @property
    def mean_float(self) -> float | None:
        """The mean correctly rounded to float64."""
        return None if self.mean is None else float(self.mean)

    @property
    def std_float(self) -> float | None:
        """The population standard deviation, within 1 ulp."""
        return None if self.var is None else fraction_sqrt(self.var)


def exact_moments(values: Array, *, nat: bool = False) -> ExactMoments:
    """Mean and population variance (ddof 0) of the finite values in rational arithmetic, with
    no rounding at all: floats (f2, f4, f8) by exact mantissa sums, integers (uint64 and the full
    int64 range included) as Python ints. NaN, ±Inf and, with ``nat``, NaT are left out. About
    0.1 s per 10**6 values."""
    a = np.asarray(values)
    finite = a[~nonfinite(a, nat=nat)]
    n = int(finite.shape[0])
    if a.dtype.kind == "f":
        total, squares = _float_sums(finite.astype(np.float64))
    elif a.dtype.kind in "iub":
        ints = [int(v) for v in finite.tolist()]
        total, squares = Fraction(sum(ints)), Fraction(sum(v * v for v in ints))
    else:
        raise ValueError(f"no exact moments for dtype {a.dtype}")
    if n == 0:
        return ExactMoments(0, Fraction(0), None, None)
    mean = total / n
    return ExactMoments(n, total, mean, squares / n - mean * mean)


def fraction_sqrt(value: Fraction) -> float:
    """``sqrt(value)`` of a non-negative Fraction as a float, within 1 ulp, for any magnitude a
    float64 can hold (integer square root at 64 or more significant bits)."""
    if value < 0:
        raise ValueError(f"no real square root of {value}")
    if value == 0:
        return 0.0
    p, q = value.numerator, value.denominator
    # 2k extra bits so the integer root keeps at least 64 significant bits.
    k = (128 - (p.bit_length() - q.bit_length())) // 2 + 1
    if k >= 0:
        root = math.isqrt((p << (2 * k)) // q)
        return float(Fraction(root, 1 << k))
    root = math.isqrt(p // (q << (-2 * k)))
    return float(Fraction(root << -k))


def exact_mean_std(values: Array, *, nat: bool = False) -> tuple[float, float] | None:
    """``(mean, std)`` of the finite values from :func:`exact_moments`, rounded once (``None``
    without a finite value)."""
    m = exact_moments(values, nat=nat)
    if m.mean_float is None or m.std_float is None:
        return None
    return m.mean_float, m.std_float


def scaled_fsum_mean_std(values: Array) -> tuple[float, float] | None:
    """The overflow-safe scaled ``fsum`` reference [TS5]: with ``2**k`` above the largest
    magnitude, ``mean = fsum(x / 2**k) / n * 2**k`` and ``std = sqrt(fsum(d * d) / n) * 2**k``
    with ``d = x / 2**k - mean / 2**k``. Never overflows (±DBL_MAX included, where ``np.mean``
    warns and ``math.fsum`` raises), close to exact for well-conditioned data, fast for large
    arrays (the corrected two-pass variance). Integers are converted to float64 first (inexact
    above 2**53)."""
    a = np.asarray(values)
    x = a.astype(np.float64)[np.isfinite(a.astype(np.float64))]
    n = int(x.shape[0])
    if n == 0:
        return None
    largest = float(np.max(np.abs(x)))
    if largest == 0.0:
        return 0.0, 0.0
    k = math.frexp(largest)[1]  # largest / 2**k in [0.5, 1)
    scaled = np.ldexp(x, -k)
    mean_s = math.fsum(scaled.tolist()) / n
    d = scaled - mean_s
    # The corrected two-pass form: subtracting (sum(d) / n)**2 removes the rounding of the mean,
    # which alone would cost 6e-6 of the std of 1e15 + U(0, 4) (deviations of a few ulps).
    shift = math.fsum(d.tolist()) / n
    var_s = max(0.0, math.fsum((d * d).tolist()) / n - shift * shift)
    return math.ldexp(mean_s, k), math.ldexp(math.sqrt(var_s), k)


# ---------------------------------------------------------------------------------- histograms
def histogram_edges(
    lo: float, hi: float, nbins: int, *, half_scale: bool | None = None
) -> FloatArray:
    """The ``nbins + 1`` uniform edges over ``[lo, hi]``: NumPy's own
    (``np.histogram_bin_edges(range=(lo, hi), bins=nbins)``, ``lo == hi`` widened by 0.5 each
    way) where ``hi - lo`` is finite; where it overflows (both bounds beyond ±DBL_MAX/2), built
    at half scale and doubled, both ends pinned [TS5]. ``half_scale=True`` forces the half-scale
    construction, ``False`` NumPy's."""
    low, high = float(lo), float(hi)
    if not (math.isfinite(low) and math.isfinite(high)) or high < low or nbins < 1:
        raise ValueError(f"need finite lo <= hi and nbins >= 1, not {lo}, {hi}, {nbins}")
    if low == high:
        low, high = low - 0.5, high + 0.5
    if half_scale is None:
        half_scale = not math.isfinite(high - low)
    if not half_scale:
        empty = np.zeros(0, dtype=np.float64)
        return np.histogram_bin_edges(empty, bins=nbins, range=(low, high)).astype(np.float64)
    edges = np.linspace(low / 2, high / 2, nbins + 1) * 2
    edges[0], edges[-1] = low, high
    return edges


@dataclass(frozen=True, slots=True, eq=False)
class HistogramRef:
    """Counts of the values in each bin (the last bin closed), and of those outside."""

    edges: FloatArray
    counts: IntArray
    below: int  # finite values below lo, and -Inf
    above: int  # finite values above hi, and +Inf
    nan: int


def brute_histogram(
    values: Array, lo: float, hi: float, nbins: int, *, half_scale: bool | None = None
) -> HistogramRef:
    """``np.histogram`` of the values over :func:`histogram_edges` (explicit edges: a value
    ``v`` falls in bin ``i`` when ``edges[i] <= v < edges[i + 1]``, the last bin closed);
    ``-Inf`` counts below, ``+Inf`` above, NaN apart [DC16]."""
    edges = histogram_edges(lo, hi, nbins, half_scale=half_scale)
    a = np.asarray(values).astype(np.float64)
    nan = np.isnan(a)
    v = a[~nan]
    below = v < edges[0]
    above = v > edges[-1]
    counts, _ = np.histogram(v[~below & ~above], bins=edges)
    return HistogramRef(
        edges, counts.astype(np.int64), int(below.sum()), int(above.sum()), int(nan.sum())
    )


@dataclass(frozen=True, slots=True, eq=False)
class IntHistogramRef:
    """Exact integer bins: bin ``j`` counts the values in ``[lo + j*width, lo + (j+1)*width)``."""

    lo: int
    width: int  # k * w0, in units of the values
    w0: int  # the fine bin width of contract 4.1.2 IntHistogram
    k: int  # fine bins merged per display bin
    counts: IntArray
    below: int
    above: int


def int_histogram(
    values: Array, lo: int, hi: int, nbins: int, *, fine_bins: int = FINE_BINS, nat: bool = False
) -> IntHistogramRef:
    """Contract 4.1.2 ``IntHistogram.display(nbins)`` in Python ints: fine bins of width
    ``w0 = ceil((hi - lo + 1) / fine_bins)``, ``k = ceil((hi - lo + 1) / (nbins * w0))`` of them
    per display bin, so one bin per value when ``hi - lo + 1 <= nbins``; values outside
    ``[lo, hi]`` counted apart; NaT (``nat``) left out. Exact for uint64 and int64 timestamps,
    where float64 edges are not [R2-17]."""
    if hi < lo or nbins < 1:
        raise ValueError(f"need lo <= hi and nbins >= 1, not {lo}, {hi}, {nbins}")
    span = hi - lo + 1
    w0 = -(-span // fine_bins)
    k = -(-span // (nbins * w0))
    width = k * w0
    count = -(-span // width)
    a = np.asarray(values)
    counts = [0] * count
    below = above = 0
    for value in a[~nonfinite(a, nat=nat)].tolist():
        v = int(value)
        if v < lo:
            below += 1
        elif v > hi:
            above += 1
        else:
            counts[(v - lo) // width] += 1
    return IntHistogramRef(lo, width, w0, k, np.array(counts, dtype=np.int64), below, above)


def int_display_edges(ref: IntHistogramRef) -> FloatArray:
    """The display edges ``lo - 0.5 + j * width`` of :func:`int_histogram`'s bins, each
    rounded once to float64."""
    return np.array(
        [
            float(Fraction(2 * (ref.lo + j * ref.width) - 1, 2))
            for j in range(ref.counts.shape[0] + 1)
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True, eq=False)
class DensityRef:
    """A 2-D histogram, ``counts[iy, ix]`` (row-major for ``imageAxisOrder="row-major"``)."""

    counts: IntArray  # shape (ny, nx)
    n_in: int  # pairs inside both ranges
    n_dropped: int  # pairs with a non-finite coordinate, or outside a range
    n_nonpositive: int  # finite pairs left out by a log axis (a coordinate <= 0)


def brute_density(
    x: Array,
    y: Array,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    nx: int,
    ny: int,
    log_x: bool = False,
    log_y: bool = False,
) -> DensityRef:
    """``np.histogram2d`` of the pairs (contract 4.1.2 ``Density2D``): a pair with a non-finite
    coordinate is dropped; on a log axis a pair whose coordinate is <= 0 is counted in
    ``n_nonpositive`` and the others are binned by log10 (the ranges are in log10 units then);
    a pair outside a range is dropped; the last bin of each axis is closed [DC18]."""
    xf = np.asarray(x).astype(np.float64)
    yf = np.asarray(y).astype(np.float64)
    finite = np.isfinite(xf) & np.isfinite(yf)
    nonpositive = finite & (((xf <= 0) & log_x) | ((yf <= 0) & log_y))
    keep = finite & ~nonpositive
    xs = np.log10(xf[keep]) if log_x else xf[keep]
    ys = np.log10(yf[keep]) if log_y else yf[keep]
    inside = (xs >= x_range[0]) & (xs <= x_range[1]) & (ys >= y_range[0]) & (ys <= y_range[1])
    counts, _, _ = np.histogram2d(xs[inside], ys[inside], bins=(nx, ny), range=(x_range, y_range))
    n_in = int(inside.sum())
    return DensityRef(
        counts.T.astype(np.int64),
        n_in,
        int((~finite).sum()) + int((~inside).sum()),
        int(nonpositive.sum()),
    )


# ---------------------------------------------------------------------------------- raster
def raster_columns(
    x: Array,
    y: Array,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    width: int,
    height: int,
) -> tuple[IntArray, IntArray]:
    """The lit pixel rows ``[lo[c], hi[c]]`` of each of ``width`` columns of a 1 px wide,
    non-antialiased polyline (port of ``$M4/probe-decim/raster_check.py`` [DC2]): a column is
    lit from the lowest to the highest y of the points inside it and of the segments crossing
    its two edges. Points with a non-finite x or y break the line (no segment touches them, as
    ``connect="finite"``). x must be non-decreasing. An unlit column has ``lo > hi``."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    px = (xa - x0) * (width / (x1 - x0))
    py = (ya - y0) * (height / (y1 - y0))
    ok = np.isfinite(px) & np.isfinite(py)
    lo = np.full(width, np.inf)
    hi = np.full(width, -np.inf)
    # Clipped before the int64 cast: only columns 0 .. width - 1 and edges 0 .. width matter.
    clipped = np.clip(np.where(ok, px, -2.0), -2.0, width + 2.0)
    col = np.floor(clipped).astype(np.int64)
    inside = ok & (col >= 0) & (col < width)
    np.minimum.at(lo, col[inside], py[inside])
    np.maximum.at(hi, col[inside], py[inside])
    seg_ok = ok[:-1] & ok[1:]
    a, b = px[:-1][seg_ok], px[1:][seg_ok]
    ya_, yb_ = py[:-1][seg_ok], py[1:][seg_ok]
    e_lo = np.maximum(np.floor(clipped[:-1][seg_ok]).astype(np.int64) + 1, 0)
    e_hi = np.minimum(np.floor(clipped[1:][seg_ok]).astype(np.int64), width)
    cnt = np.maximum(0, e_hi - e_lo + 1)
    seg = np.flatnonzero(cnt)
    if seg.size:
        reps = cnt[seg]
        sid = np.repeat(seg, reps)
        start = np.repeat(e_lo[seg], reps)
        off = np.arange(int(reps.sum())) - np.repeat(np.cumsum(reps) - reps, reps)
        e = start + off
        t = (e - a[sid]) / (b[sid] - a[sid])
        ye = ya_[sid] + t * (yb_[sid] - ya_[sid])
        for c in (e - 1, e):
            in_plot = (c >= 0) & (c < width)
            np.minimum.at(lo, c[in_plot], ye[in_plot])
            np.maximum.at(hi, c[in_plot], ye[in_plot])
    empty = ~np.isfinite(lo)
    rlo = np.clip(np.floor(np.where(empty, 0.0, lo)), 0, height - 1).astype(np.int64)
    rhi = np.clip(np.floor(np.where(empty, 0.0, hi)), 0, height - 1).astype(np.int64)
    rlo[empty] = 1
    rhi[empty] = 0
    return rlo, rhi


def diff_pixels(a: tuple[IntArray, IntArray], b: tuple[IntArray, IntArray]) -> tuple[int, int, int]:
    """``(differing pixels, differing columns, lit pixels of a)`` between two
    :func:`raster_columns` results: the symmetric difference of the lit rows per column."""
    alo, ahi = a
    blo, bhi = b
    na = np.maximum(0, ahi - alo + 1)
    nb = np.maximum(0, bhi - blo + 1)
    inter = np.maximum(0, np.minimum(ahi, bhi) - np.maximum(alo, blo) + 1)
    sym = na + nb - 2 * inter
    return int(sym.sum()), int((sym > 0).sum()), int(na.sum())

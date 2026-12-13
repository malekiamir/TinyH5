"""Streaming column statistics, histograms, the 2-D density and the X monotonicity check
(Milestone 4 contract 4.1.2; pure: the standard library and NumPy only, rule R14).

Every accumulator takes a column's values in row order, in blocks with arbitrary boundaries,
plus *constant runs* (``update_constant``: a fill-value run of any length at O(1) cost), and
merges with another accumulator of the same column, so a scan can show its partial results and
a cached result can be combined with a new one.

* :class:`Moments` [DC14][TS4][TS5]: counts of finite values, NaN, +Inf and -Inf; the finite
  minimum and maximum exactly, in the source kind (Python ints for integer data, uint64 near
  2**64 included); the mean and the population standard deviation (ddof 0). Each block is
  reduced with a two-pass sum of ``(x - pivot) / scale`` (``sum``, then ``dot``) and merged with
  Chan et al.'s pairwise update. ``pivot`` is the first finite value (floats) or the middle of
  the first block's range (integers), so int64 nanosecond timestamps and 1e15 + U(0, 4) keep
  their digits; ``scale`` is a power of two, different from 1 only while the largest magnitude
  leaves [2**-480, 2**480], so 1e300 and ±DBL_MAX data never overflow and 1e-200 data never
  underflows. Integer deviations are formed in the column's own 64-bit kind (one modular
  uint64 subtraction viewed as int64, exact whenever the deviation fits int64), never through
  ``np.int64(pivot)`` or ``astype(int64)`` of uint64 data; wider spans go through float64 with
  an exact correction of the pivot's rounding.
* :class:`ColumnStats`: the immutable result (cache header, partial and final scan results).
* :class:`FixedHistogram` [DC16]: ``FINE_BINS`` (72,000) fine bins over a known range with
  NumPy's uniform edges and exact edge semantics (``edges[i] <= v < edges[i + 1]``, the last bin
  closed), so per-block accumulation equals ``np.histogram`` of the whole array, values on edges
  included; ``display(n)`` merges ``72,000 / n`` fine bins for every divisor ``n``
  (:data:`BIN_CHOICES`) without touching the data again.
* :class:`IntHistogram` [R2-17]: integer values in fine bins of width
  ``w0 = ceil((hi - lo + 1) / 72,000)``, binned in exact integer arithmetic and merged exactly by
  ``display``; display edges sit at ``lo - 0.5 + j * k * w0``.
* :class:`AdaptiveHistogram`: the progressive first-pass view while the range is unknown,
  power-of-two bins that merge in exact pairs when the range grows, re-binned approximately.
* :class:`Density2D` [DC18]: a 2-D histogram equal to ``np.histogram2d`` (``counts[iy, ix]``,
  row-major), on linear or log10 axes; one ``np.bincount`` per call.
* :class:`MonotonicCheck` [DC19]: whether the finite values are non-decreasing or
  non-increasing, carrying the last finite value across blocks, so NaN gaps, an inversion hidden
  behind a NaN and pairs across block boundaries are judged right.

Non-finite values: NaN and ±Inf for floats; for int64 data the NaT code ``-2**63``
(``decimate.NAT``) is non-finite and counted with NaN, as the M4 records count it (datetime64
and timedelta64 columns aggregate as int64 counts with NaT = ``-2**63``; contract 4.1.1). Only
int64 carries NaT; every other integer kind and uint64 are always finite. No ``np.nan*``
function is used (rule 30), so nothing here warns under ``-W error``.

Threads (rule 29): :class:`Moments` and :class:`MonotonicCheck` may run on the I/O thread (small
scans, coarse spans); they use only reductions, comparisons and BLAS ``dot``, which release the
GIL. The histograms and the density call ``np.bincount``, which holds it [DC8], so they run in
the worker process only.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final, Literal, SupportsIndex

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "BIN_CHOICES",
    "FINE_BINS",
    "AdaptiveHistogram",
    "ColumnStats",
    "Density2D",
    "FixedHistogram",
    "IntHistogram",
    "Moments",
    "MonotonicCheck",
    "snap_bins",
]

#: Fine bins of :class:`FixedHistogram`: ``2**6 * 3**2 * 5**3``, so every :data:`BIN_CHOICES`
#: entry divides it and a display histogram is an exact merge of fine bins [DC16].
FINE_BINS: Final = 72_000
#: Display bin counts offered by the plot (More/Fewer Bins step through them): divisors of
#: :data:`FINE_BINS` (product decision 7 #15).
BIN_CHOICES: Final = (
    10,
    20,
    25,
    40,
    50,
    100,
    120,
    200,
    250,
    360,
    400,
    500,
    600,
    720,
    800,
    900,
    1_000,
    1_200,
    1_440,
    1_600,
    1_800,
    2_000,
    2_400,
)

type Number = float | int
type Sortedness = Literal["increasing", "decreasing", "constant", "no"]

#: int64 code of NaT (``decimate.NAT``; this module may not import decimate, rule 43).
_NAT: Final = -(1 << 63)
_TWO63: Final = 1 << 63
_TWO64: Final = 1 << 64
#: Moments are scaled only while the largest magnitude leaves [2**-480, 2**480]: inside it the
#: squared deviations (up to 2**962) and their sums cannot overflow nor underflow [TS5].
_SCALE_LO: Final = 2.0**-480
_SCALE_HI: Final = 2.0**480
#: Scale exponents: both ``2**e`` and ``2**-e`` stay finite, normal floats.
_SCALE_EXP_MIN: Final = -1021
_SCALE_EXP_MAX: Final = 1023
_UINT32_MAX: Final = (1 << 32) - 1
#: Adaptive histogram bins are never narrower than 2**-40 of the largest magnitude seen: index
#: arithmetic then stays below 2**41 (exact in float64) and bins finer than that carry no
#: information a display could show.
_ADAPTIVE_RESOLUTION_BITS: Final = 40


# ---------------------------------------------------------------------------------- values
def _real(block: object) -> NDArray[Any]:
    """``block`` as a 1-D array of real numbers in native byte order: bool viewed as uint8,
    datetime64/timedelta64 viewed as their int64 counts (NaT = ``-2**63``), integers and floats
    as they are. Anything else (complex, text, objects) raises :class:`ValueError`."""
    a = np.asarray(block)
    if a.ndim != 1:
        a = a.reshape(-1)
    if not a.dtype.isnative:
        a = a.astype(a.dtype.newbyteorder("="))
    kind = a.dtype.kind
    if kind == "b":
        return a.view(np.uint8)
    if kind in "mM":
        return a.view(np.int64)
    if kind in "iuf":
        return a
    raise ValueError(f"no statistics for values of dtype {a.dtype}")


def _is_int64(a: NDArray[Any]) -> bool:
    return a.dtype.kind == "i" and a.dtype.itemsize == 8


type _Class = Literal["nan", "posinf", "neginf", "finite"]


def _classify(value: object) -> tuple[_Class, Number]:
    """A scalar as ``(class, Python number)``: NumPy scalars, Python numbers and bools; an int64
    or Python int equal to ``-2**63`` and a NaT datetime64/timedelta64 are ``"nan"`` (NaT)."""
    if isinstance(value, np.generic):
        kind = value.dtype.kind
        if kind == "b":
            return "finite", int(bool(value))
        if kind in "mM":
            value = int(value.view(np.int64))
        elif kind in "iu":
            value = int(value)
        elif kind == "f":
            value = float(value)
        else:
            raise ValueError(f"no statistics for a value of dtype {value.dtype}")
    if isinstance(value, bool):
        return "finite", int(value)
    if isinstance(value, int):
        return ("nan", 0) if value == _NAT else ("finite", value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan", 0
        if math.isinf(value):
            return ("posinf", 0) if value > 0 else ("neginf", 0)
        return "finite", value
    raise ValueError(f"no statistics for the value {value!r}")


def _count(count: SupportsIndex) -> int:
    n = operator.index(count)
    if n < 0:
        raise ValueError(f"a count cannot be negative, got {n}")
    return n


def _float_values(block: object) -> NDArray[np.float64]:
    """``block`` as float64 values; int64 NaT becomes NaN (integers convert, rounding above
    2**53)."""
    a = _real(block)
    if a.dtype.kind == "f":
        return a.astype(np.float64, copy=False)
    out = a.astype(np.float64)
    if _is_int64(a) and a.shape[0] and int(a.min()) == _NAT:
        out[a == _NAT] = np.nan
    return out


def _exponent(x: float) -> int:
    """``e`` with ``x = m * 2**e``, ``0.5 <= |m| < 1`` (``math.frexp``)."""
    return math.frexp(x)[1]


def _same_kind(value: float, pivot: Number | None) -> Number:
    """A float extreme kept as an int when the column's values so far are integers (its pivot
    is an int) and it is integral: ``vmin``/``vmax`` stay in the source kind."""
    if isinstance(pivot, int) and value.is_integer():
        return int(value)
    return value


# ---------------------------------------------------------------------------------- moments
@dataclass(frozen=True, slots=True)
class ColumnStats:
    """Statistics of one column: what a scan saw so far (``exact=False``) or of every row.

    ``n_nan`` counts NaN and, for int64 time data, NaT; ``min``/``max`` are the finite extremes
    in the source kind (Python ints for integer columns, exact above 2**53); ``mean`` and
    ``std`` (population, ddof 0) are of the finite values. These four are ``None`` without a
    finite value. Thread: any (an immutable, picklable payload)."""

    rows: int
    scanned_rows: int
    n_finite: int
    n_nan: int
    n_posinf: int
    n_neginf: int
    min: float | int | None
    max: float | int | None
    mean: float | None
    std: float | None
    exact: bool

    def as_json(self) -> dict[str, object]:
        """Plain JSON values for the cache header: ints stay ints (uint64 extremes included),
        floats stay floats, absent values are ``None``; strict JSON (no NaN or Inf)."""
        return {
            "rows": int(self.rows),
            "scanned_rows": int(self.scanned_rows),
            "n_finite": int(self.n_finite),
            "n_nan": int(self.n_nan),
            "n_posinf": int(self.n_posinf),
            "n_neginf": int(self.n_neginf),
            "min": _plain_number(self.min),
            "max": _plain_number(self.max),
            "mean": None if self.mean is None else float(self.mean),
            "std": None if self.std is None else float(self.std),
            "exact": bool(self.exact),
        }

    @staticmethod
    def from_json(d: Mapping[str, object]) -> ColumnStats:
        """The inverse of :meth:`as_json`. Raises :class:`ValueError` for a missing key, a value
        of the wrong type, a negative count or a non-finite number (a damaged cache header)."""
        if not isinstance(d, Mapping):
            raise ValueError(f"column statistics must be a mapping, not {type(d).__name__}")
        counts = {
            name: _json_count(d, name)
            for name in ("rows", "scanned_rows", "n_finite", "n_nan", "n_posinf", "n_neginf")
        }
        exact = _json_field(d, "exact")
        if not isinstance(exact, bool):
            raise ValueError(f"column statistics: 'exact' must be a bool, not {exact!r}")
        mean = _json_number(d, "mean", integer_ok=True)
        std = _json_number(d, "std", integer_ok=True)
        return ColumnStats(
            rows=counts["rows"],
            scanned_rows=counts["scanned_rows"],
            n_finite=counts["n_finite"],
            n_nan=counts["n_nan"],
            n_posinf=counts["n_posinf"],
            n_neginf=counts["n_neginf"],
            min=_json_number(d, "min", integer_ok=True, keep_int=True),
            max=_json_number(d, "max", integer_ok=True, keep_int=True),
            mean=None if mean is None else float(mean),
            std=None if std is None else float(std),
            exact=exact,
        )


def _plain_number(value: float | int | None) -> float | int | None:
    """A Python int or float (NumPy scalars converted, bools as ints), or ``None``."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_, int, np.integer)):
        return int(value)
    return float(value)


def _json_field(d: Mapping[str, object], name: str) -> object:
    if name not in d:
        raise ValueError(f"column statistics: missing {name!r}")
    return d[name]


def _json_count(d: Mapping[str, object], name: str) -> int:
    value = _json_field(d, name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"column statistics: {name!r} must be a count, not {value!r}")
    return value


def _json_number(
    d: Mapping[str, object], name: str, *, integer_ok: bool, keep_int: bool = False
) -> float | int | None:
    value = _json_field(d, name)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"column statistics: {name!r} must be a number, not {value!r}")
    if isinstance(value, int) and integer_ok:
        return value if keep_int else float(value)
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError(f"column statistics: {name!r} must be a finite number, not {value!r}")


@dataclass(slots=True)
class Moments:
    """Streaming count, NaN/±Inf counts, finite min/max, mean and population std (ddof=0).

    ``n`` counts the finite values (NaN and int64 NaT go to ``n_nan``). ``vmin``/``vmax`` are
    exact Python numbers of the source kind. The mean and the sum of squared deviations are kept
    as ``mean_s = (mean - pivot) / scale`` and ``m2_s = M2 / scale**2``.

    Thread: any one thread at a time (the I/O thread's small scans and coarse spans, or the
    worker): it makes no GIL-holding NumPy call (rule 29)."""

    n: int = 0
    n_nan: int = 0
    n_posinf: int = 0
    n_neginf: int = 0
    vmin: float | int | None = None
    vmax: float | int | None = None
    pivot: float | int | None = None
    scale: float = 1.0
    mean_s: float = 0.0
    m2_s: float = 0.0

    # ------------------------------------------------------------------ feeding
    def update(self, block: NDArray[Any]) -> None:
        """Add a block of values (any real dtype, bool and datetime64 included)."""
        x = _real(block)
        if x.shape[0] == 0:
            return
        if x.dtype.kind == "f":
            self._update_float(x)
        else:
            self._update_int(x)

    def update_constant(self, count: int, value: object) -> None:
        """Add ``count`` copies of ``value`` (a fill run) at O(1) cost."""
        n = _count(count)
        if n == 0:
            return
        cls, v = _classify(value)
        if cls == "nan":
            self.n_nan += n
            return
        if cls == "posinf":
            self.n_posinf += n
            return
        if cls == "neginf":
            self.n_neginf += n
            return
        if isinstance(v, int) and isinstance(self.pivot, float):
            v = float(v)  # an integer fill of a float column stays in the column's kind
        self._extend(v, v)
        if self.pivot is None:
            self.pivot = v
        self._rescale(self._target_scale())
        offset = float((Fraction(v) - Fraction(self.pivot)) / Fraction(self.scale))
        self._merge_parts(n, offset, 0.0)

    def merge(self, other: Moments) -> None:
        """Add another accumulator's values (Chan et al. pairwise update). ``other`` is not
        changed. Pivots may differ: the shift between them is computed exactly."""
        self.n_nan += other.n_nan
        self.n_posinf += other.n_posinf
        self.n_neginf += other.n_neginf
        if other.n == 0 or other.pivot is None or other.vmin is None or other.vmax is None:
            return
        if self.n == 0 or self.pivot is None:
            self.n = other.n
            self.vmin, self.vmax = other.vmin, other.vmax
            self.pivot, self.scale = other.pivot, other.scale
            self.mean_s, self.m2_s = other.mean_s, other.m2_s
            return
        self._extend(other.vmin, other.vmax)
        target = self._target_scale()
        self._rescale(target)
        shift = _exponent(other.scale) - _exponent(target)
        mean_b = math.ldexp(other.mean_s, shift)
        m2_b = math.ldexp(other.m2_s, 2 * shift)
        delta_pivot = float((Fraction(other.pivot) - Fraction(self.pivot)) / Fraction(target))
        self._merge_parts(other.n, mean_b + delta_pivot, m2_b)

    # ------------------------------------------------------------------ results
    @property
    def mean(self) -> float | None:
        """The mean of the finite values, rounded once from ``pivot + mean_s * scale`` and
        kept inside ``[vmin, vmax]``; ``None`` without a finite value."""
        if self.n == 0 or self.pivot is None or self.vmin is None or self.vmax is None:
            return None
        if not math.isfinite(self.mean_s):  # cannot happen; never let Fraction raise
            return float(self.pivot) + self.mean_s * self.scale
        exact = Fraction(self.pivot) + Fraction(self.mean_s) * Fraction(self.scale)
        exact = min(max(exact, Fraction(self.vmin)), Fraction(self.vmax))
        return float(exact)

    @property
    def var(self) -> float | None:
        """The population variance; it overflows to ``inf`` (or underflows to 0) where the
        standard deviation does not, e.g. for ±1e300 data."""
        if self.n == 0:
            return None
        return (self.m2_s / self.n) * self.scale * self.scale

    @property
    def std(self) -> float | None:
        """The population standard deviation (ddof 0), never above half the value range."""
        if self.n == 0 or self.vmin is None or self.vmax is None:
            return None
        std = math.sqrt(self.m2_s / self.n) * self.scale
        # Exact: float(vmax) / 2 - float(vmin) / 2 would round int64 timestamps (multiples of
        # 256 near 1.7e18) and cut a correct std.
        half_range = float((Fraction(self.vmax) - Fraction(self.vmin)) / 2)
        return min(std, half_range)

    def result(self, *, rows: int, exact: bool) -> ColumnStats:
        """The statistics so far, for a column of ``rows`` rows."""
        return ColumnStats(
            rows=_count(rows),
            scanned_rows=self.n + self.n_nan + self.n_posinf + self.n_neginf,
            n_finite=self.n,
            n_nan=self.n_nan,
            n_posinf=self.n_posinf,
            n_neginf=self.n_neginf,
            min=self.vmin,
            max=self.vmax,
            mean=self.mean,
            std=self.std,
            exact=bool(exact),
        )

    # ------------------------------------------------------------------ internals
    def _extend(self, lo: Number, hi: Number) -> None:
        if self.vmin is None or lo < self.vmin:
            self.vmin = lo
        if self.vmax is None or hi > self.vmax:
            self.vmax = hi

    def _target_scale(self) -> float:
        """The scale for the values seen so far: 1.0 while their largest magnitude lies in
        [2**-480, 2**480] (or is 0: then the scale is left as it is), else the power of two
        just above it (exponent clamped so that the scale and its inverse are normal)."""
        if self.vmin is None or self.vmax is None:
            return self.scale
        big = float(max(abs(self.vmin), abs(self.vmax)))
        if big == 0.0:
            return self.scale
        if _SCALE_LO <= big <= _SCALE_HI:
            return 1.0
        e = min(max(_exponent(big), _SCALE_EXP_MIN), _SCALE_EXP_MAX)
        return math.ldexp(1.0, e)

    def _rescale(self, new: float) -> None:
        if new == self.scale:
            return
        shift = _exponent(self.scale) - _exponent(new)
        # Upward moves (shift < 0) may underflow negligible terms to 0; a downward move only
        # happens while every value seen was 0, when both sums are 0.
        self.mean_s = math.ldexp(self.mean_s, shift) if self.mean_s else 0.0
        self.m2_s = math.ldexp(self.m2_s, 2 * shift) if self.m2_s else 0.0
        self.scale = new

    def _merge_parts(self, n_b: int, mean_b: float, m2_b: float) -> None:
        """Chan et al. (1979): add ``n_b`` values with mean ``mean_b`` and sum of squared
        deviations ``m2_b``, both in the current shifted, scaled frame."""
        if n_b == 0:
            return
        if self.n == 0:
            self.n, self.mean_s, self.m2_s = n_b, mean_b, m2_b
            return
        n = self.n + n_b
        delta = mean_b - self.mean_s
        weight = n_b / n
        self.mean_s += delta * weight
        self.m2_s += m2_b + delta * delta * (self.n * weight)
        self.n = n

    def _accumulate(self, d: NDArray[np.float64], correction: float) -> None:
        """Add the deviations ``d`` (a fresh float64 array, changed in place) of one block:
        two passes, ``sum`` then ``dot``; ``correction`` is added to the block mean (an exact
        pivot-rounding term)."""
        nb = int(d.shape[0])
        mean_b = float(d.sum()) / nb
        d -= mean_b
        m2_b = float(np.dot(d, d))
        self._merge_parts(nb, mean_b + correction, m2_b)

    def _update_float(self, x: NDArray[Any]) -> None:
        lo = x.min()
        hi = x.max()
        if not (math.isfinite(lo) and math.isfinite(hi)):  # NaN propagates through min/max
            nan = np.isnan(x)
            n_nan = int(np.count_nonzero(nan))
            if n_nan:
                self.n_nan += n_nan
                if n_nan == x.shape[0]:
                    return
                x = x[~nan]
                lo, hi = x.min(), x.max()
            if math.isinf(lo) or math.isinf(hi):
                n_neg = int(np.count_nonzero(x == -np.inf)) if math.isinf(lo) else 0
                n_pos = int(np.count_nonzero(x == np.inf)) if math.isinf(hi) else 0
                self.n_neginf += n_neg
                self.n_posinf += n_pos
                if n_neg + n_pos == x.shape[0]:
                    return
                x = x[np.isfinite(x)]
                lo, hi = x.min(), x.max()
        self._extend(_same_kind(float(lo), self.pivot), _same_kind(float(hi), self.pivot))
        if self.pivot is None:
            self.pivot = float(x[0])  # shifted data: the first finite value [TS4]
        self._rescale(self._target_scale())
        pivot = self.pivot
        pf = pivot if isinstance(pivot, float) else float(pivot)
        correction = 0.0 if isinstance(pivot, float) else float(Fraction(pf) - pivot)
        s = self.scale
        if s == 1.0:
            d = np.subtract(x, pf, dtype=np.float64)
        else:
            inv = 1.0 / s  # a power of two: exact, and so is every product below
            d = np.multiply(x, inv, dtype=np.float64)
            d -= pf * inv
            correction *= inv
        self._accumulate(d, correction)

    def _update_int(self, x: NDArray[Any]) -> None:
        lo = int(x.min())
        if _is_int64(x) and lo == _NAT:
            good = x != _NAT
            n_good = int(np.count_nonzero(good))
            self.n_nan += x.shape[0] - n_good
            if n_good == 0:
                return
            x = x[good]
            lo = int(x.min())
        hi = int(x.max())
        pivot = self.pivot
        if isinstance(pivot, float) or self.scale != 1.0:
            # Integer values after float ones (never within one column): the float frame.
            self._update_float(x.astype(np.float64))
            return
        self._extend(lo, hi)
        if pivot is None:
            pivot = self.pivot = lo + (hi - lo) // 2
        correction = 0.0
        if x.dtype.itemsize <= 4 and -(1 << 53) < pivot < (1 << 53):
            d = x.astype(np.float64)  # values and pivot below 2**53: exact differences
            d -= float(pivot)
        elif max(hi - pivot, pivot - lo) < _TWO63:
            # In the column's own 64-bit kind: x - pivot modulo 2**64 viewed as int64 is the
            # exact deviation whenever it fits int64 (uint64 near 2**64 included).
            wide = x.astype(np.uint64 if x.dtype.kind == "u" else np.int64, copy=False)
            unsigned = wide if wide.dtype.kind == "u" else wide.view(np.uint64)
            dev = (unsigned - np.uint64(pivot % _TWO64)).view(np.int64)
            d = dev.astype(np.float64)
        else:
            # A span of 2**63 or more around the pivot: float64 values, and the pivot's own
            # rounding corrected exactly (an integer below 2**11).
            pf = float(pivot)
            d = x.astype(np.float64)
            d -= pf
            correction = float(int(pf) - pivot)
        self._accumulate(d, correction)


# ---------------------------------------------------------------------------------- bins
def snap_bins(n: int) -> int:
    """The :data:`BIN_CHOICES` entry nearest to ``n`` (ties: the smaller one)."""
    target = operator.index(n)
    return min(BIN_CHOICES, key=lambda choice: (abs(choice - target), choice))


def _outer_edges(lo: float, hi: float) -> tuple[float, float]:
    """NumPy's ``_get_outer_edges`` for a given range: finite, ``lo <= hi``, an empty range
    widened by 0.5 on each side."""
    low, high = float(lo), float(hi)
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"a histogram range must be finite, not [{low}, {high}]")
    if low > high:
        raise ValueError(f"a histogram range needs lo <= hi, not [{low}, {high}]")
    if low == high:
        low, high = low - 0.5, high + 0.5
    return low, high


@dataclass(frozen=True, slots=True, eq=False)
class _Grid:
    """``nbins`` uniform bins over ``[lo, hi]`` with NumPy's edges (``np.linspace``, identical
    to ``np.histogram_bin_edges(range=(lo, hi))``), built at half scale and doubled where
    ``hi - lo`` overflows (beyond ±DBL_MAX/2) [TS5]."""

    lo: float
    hi: float
    nbins: int
    edges: NDArray[np.float64]
    half: bool
    upper: NDArray[np.float64]  # edges[1:] with the last one +Inf: the last bin is closed
    factor: float  # bins per unit of (v - lo), or of (v - lo) / 2 at half scale; 0: no width
    strict: bool  # edges strictly increasing (else bins narrower than the float spacing)

    @staticmethod
    def build(lo: float, hi: float, nbins: int) -> _Grid:
        if nbins < 1:
            raise ValueError(f"need at least one bin, not {nbins}")
        if math.isfinite(hi - lo):
            edges = np.linspace(lo, hi, nbins + 1)
            half = False
            width = hi - lo
        else:
            edges = np.linspace(lo / 2, hi / 2, nbins + 1) * 2
            edges[0], edges[-1] = lo, hi
            half = True
            width = hi / 2 - lo / 2
        upper = edges[1:].copy()
        upper[-1] = math.inf
        factor = nbins / width if width > 0.0 else 0.0
        if not math.isfinite(factor):  # a subnormal width
            factor = 0.0
        strict = bool(np.all(edges[1:] > edges[:-1]))
        return _Grid(lo, hi, nbins, edges, half, upper, factor, strict)

    def index(self, v: NDArray[np.float64]) -> NDArray[np.intp]:
        """The bin of each value of ``v`` (all finite, inside ``[lo, hi]``): the largest ``i``
        with ``edges[i] <= v``, at most ``nbins - 1`` (the last bin is closed), which is how
        ``np.histogram`` and ``np.histogram2d`` bin. A first guess from the uniform spacing,
        then walked down and up against the edges themselves until it holds (a step or two),
        so the result depends on the edges only. Repeated edges (a range narrower than the
        float spacing allows for ``nbins``, which NumPy refuses) are searched instead."""
        n = self.nbins
        if not self.strict:
            found = np.searchsorted(self.edges, v, side="right") - 1
            return np.minimum(found, n - 1).astype(np.intp, copy=False)
        if self.factor > 0.0:
            if self.half:
                num = v * 0.5
                num -= self.lo * 0.5
            else:
                num = v - self.lo
            num *= self.factor  # >= 0: v >= lo
            idx = num.astype(np.intp)
            np.minimum(idx, n - 1, out=idx)
        else:
            idx = np.full(v.shape[0], n - 1, dtype=np.intp)
        edges = self.edges
        upper = self.upper
        down = np.flatnonzero(v < edges[idx])
        while down.shape[0]:
            idx[down] -= 1
            down = down[v[down] < edges[idx[down]]]
        up = np.flatnonzero(v >= upper[idx])
        while up.shape[0]:
            idx[up] += 1
            up = up[v[up] >= upper[idx[up]]]
        return idx

    def index_of(self, value: float) -> int:
        return int(self.index(np.array([value], dtype=np.float64))[0])


class FixedHistogram:
    """Counts of the values in ``nbins`` uniform bins over ``[lo, hi]`` (worker only: it calls
    ``np.bincount``, rule 29).

    A value ``v`` falls in bin ``i`` when ``edges[i] <= v < edges[i + 1]``, the last bin closed,
    exactly as ``np.histogram(bins=nbins, range=(lo, hi))`` bins it, so per-block accumulation
    equals the whole-array histogram, values on edges included [DC16][TS6]. Values are compared
    as float64 (float32 and float16 widen exactly) with the float64 edges the display shows, so
    for those kinds the counts equal ``np.histogram`` of the widened values (NumPy 2 bins float32
    data against float32-rounded edges instead). ``below`` counts finite values below ``lo``
    and -Inf, ``above`` those above ``hi`` and +Inf, ``nan`` NaN (and int64 NaT). An empty
    range is widened by 0.5 each way as NumPy does; ``lo``/``hi`` are the effective ends."""

    counts: NDArray[np.int64]
    below: int
    above: int
    nan: int

    def __init__(self, lo: float, hi: float, nbins: int = FINE_BINS) -> None:
        low, high = _outer_edges(lo, hi)
        self._grid = _Grid.build(low, high, operator.index(nbins))
        self.lo = low
        self.hi = high
        self.nbins = self._grid.nbins
        self.counts = np.zeros(self.nbins, dtype=np.int64)
        self.below = 0
        self.above = 0
        self.nan = 0

    def update(self, block: NDArray[Any]) -> None:
        v = _float_values(block)
        if v.shape[0] == 0:
            return
        lo, hi = self.lo, self.hi
        bmin, bmax = v.min(), v.max()
        if not (bmin >= lo and bmax <= hi):  # NaN, or values outside the range
            nan = np.isnan(v)
            n_nan = int(np.count_nonzero(nan))
            if n_nan:
                self.nan += n_nan
                v = v[~nan]
            below = v < lo
            above = v > hi
            n_below = int(np.count_nonzero(below))
            n_above = int(np.count_nonzero(above))
            self.below += n_below
            self.above += n_above
            if n_below or n_above:
                v = v[~(below | above)]
            if v.shape[0] == 0:
                return
        idx = self._grid.index(v)
        self.counts += np.bincount(idx, minlength=self.nbins)

    def update_constant(self, count: int, value: float) -> None:
        n = _count(count)
        if n == 0:
            return
        cls, v = _classify(value)
        if cls == "nan":
            self.nan += n
        elif cls == "neginf" or (cls == "finite" and v < self.lo):
            self.below += n
        elif cls == "posinf" or v > self.hi:
            self.above += n
        else:
            self.counts[self._grid.index_of(float(v))] += n

    def merge(self, other: FixedHistogram) -> None:
        if (other.lo, other.hi, other.nbins) != (self.lo, self.hi, self.nbins):
            raise ValueError("only histograms over the same range and bins can be merged")
        self.counts += other.counts
        self.below += other.below
        self.above += other.above
        self.nan += other.nan

    def edges(self) -> NDArray[np.float64]:
        """The ``nbins + 1`` edges: ``np.histogram_bin_edges``-identical, or built at half
        scale where ``hi - lo`` overflows [TS5]."""
        return self._grid.edges.copy()

    def display(self, nbins: int) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """``(edges, counts)`` of ``nbins`` display bins, each the exact merge of
        ``self.nbins // nbins`` fine bins; ``nbins`` must divide ``self.nbins``.

        The edges are the fine edges at those positions, so the counts are exactly
        ``np.histogram(values, bins=edges)``. They equal ``np.histogram_bin_edges(bins=nbins)``
        or differ from it by a few ulps of the range (NumPy rounds ``linspace`` for ``nbins``
        and for 72,000 bins separately), which moves a value only when it lies in that gap."""
        n = operator.index(nbins)
        if n < 1 or self.nbins % n:
            raise ValueError(f"{n} display bins do not divide {self.nbins} fine bins")
        m = self.nbins // n
        counts = self.counts.reshape(n, m).sum(axis=1, dtype=np.int64)
        return self._grid.edges[::m].copy(), counts


def _lt(x: NDArray[Any], bound: int) -> NDArray[np.bool_]:
    """``x < bound`` for an int64 or uint64 array and any Python int, without converting the
    bound to a dtype it does not fit."""
    info = np.iinfo(x.dtype)
    if bound <= info.min:
        return np.zeros(x.shape, dtype=np.bool_)
    if bound > info.max:
        return np.ones(x.shape, dtype=np.bool_)
    below: NDArray[np.bool_] = x < x.dtype.type(bound)
    return below


def _gt(x: NDArray[Any], bound: int) -> NDArray[np.bool_]:
    """``x > bound``, as :func:`_lt`."""
    info = np.iinfo(x.dtype)
    if bound >= info.max:
        return np.zeros(x.shape, dtype=np.bool_)
    if bound < info.min:
        return np.ones(x.shape, dtype=np.bool_)
    above: NDArray[np.bool_] = x > x.dtype.type(bound)
    return above


class IntHistogram:
    """Integer values ``lo..hi`` (inclusive) in fine bins of width
    ``w0 = ceil((hi - lo + 1) / FINE_BINS)``, so ``w0 == 1`` whenever ``hi - lo + 1 <= 72,000``;
    fine bin ``k`` counts ``[lo + k*w0, lo + (k+1)*w0)`` (worker only: ``np.bincount``).

    Binning is exact integer arithmetic in the values' own 64-bit kind (the offset ``x - lo`` as
    one modular uint64 subtraction), so uint64 near 2**64 and int64 nanosecond timestamps bin
    exactly where float64 edges would not. ``below``/``above`` count values outside
    ``[lo, hi]``, ``nan`` int64 NaT. Bool, enum, bitfield and time columns pass their integer
    aggregation values."""

    counts: NDArray[np.int64]
    width: int

    def __init__(self, lo: int, hi: int) -> None:
        low, high = operator.index(lo), operator.index(hi)
        if high < low:
            raise ValueError(f"an integer histogram needs lo <= hi, not [{low}, {high}]")
        span = high - low + 1
        if span > _TWO64:
            raise ValueError(f"an integer histogram spans at most 2**64 values, not {span}")
        self.lo = low
        self.hi = high
        self.width = -(-span // FINE_BINS)
        self.nbins = -(-span // self.width)
        self.counts = np.zeros(self.nbins, dtype=np.int64)
        self.below = 0
        self.above = 0
        self.nan = 0

    def update(self, block: NDArray[Any]) -> None:
        x = _real(block)
        if x.dtype.kind == "f":
            raise ValueError("an integer histogram takes integer values, not floats")
        if x.shape[0] == 0:
            return
        if _is_int64(x) and int(x.min()) == _NAT:
            good = x != _NAT
            self.nan += x.shape[0] - int(np.count_nonzero(good))
            x = x[good]
            if x.shape[0] == 0:
                return
        wide = x.astype(np.uint64 if x.dtype.kind == "u" else np.int64, copy=False)
        if not (int(wide.min()) >= self.lo and int(wide.max()) <= self.hi):
            below = _lt(wide, self.lo)
            above = _gt(wide, self.hi)
            self.below += int(np.count_nonzero(below))
            self.above += int(np.count_nonzero(above))
            wide = wide[~(below | above)]
            if wide.shape[0] == 0:
                return
        unsigned = wide if wide.dtype.kind == "u" else wide.view(np.uint64)
        offset = unsigned - np.uint64(self.lo % _TWO64)  # exact: 0 <= x - lo < 2**64
        if self.width > 1:
            offset //= np.uint64(self.width)
        self.counts += np.bincount(offset.astype(np.intp), minlength=self.nbins)

    def update_constant(self, count: int, value: int) -> None:
        n = _count(count)
        if n == 0:
            return
        cls, v = _classify(value)
        if cls == "nan":
            self.nan += n
            return
        if cls != "finite" or (isinstance(v, float) and not v.is_integer()):
            raise ValueError(f"an integer histogram takes integer values, not {value!r}")
        iv = int(v)
        if iv < self.lo:
            self.below += n
        elif iv > self.hi:
            self.above += n
        else:
            self.counts[(iv - self.lo) // self.width] += n

    def merge(self, other: IntHistogram) -> None:
        if (other.lo, other.hi) != (self.lo, self.hi):
            raise ValueError("only integer histograms over the same range can be merged")
        self.counts += other.counts
        self.below += other.below
        self.above += other.above
        self.nan += other.nan

    def display(self, nbins: int) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """``(edges, counts)``: ``k = ceil((hi - lo + 1) / (nbins * w0))`` consecutive fine bins
        merged (exact); edges ``lo - 0.5 + j * k * w0``, each rounded once to float64; one bar
        per value when ``hi - lo + 1 <= nbins``."""
        n = operator.index(nbins)
        if n < 1:
            raise ValueError(f"need at least one display bin, not {n}")
        span = self.hi - self.lo + 1
        k = -(-span // (n * self.width))
        out = -(-self.nbins // k)
        pad = out * k - self.nbins
        fine = self.counts if pad == 0 else np.concatenate([self.counts, np.zeros(pad, np.int64)])
        counts = fine.reshape(out, k).sum(axis=1, dtype=np.int64)
        step = k * self.width
        first = 2 * self.lo - 1
        last = 2 * (self.lo + out * step) - 1
        if first > -_TWO63 and last < _TWO63:
            doubled = first + 2 * step * np.arange(out + 1, dtype=np.int64)
            edges = doubled.astype(np.float64) / 2.0  # int64 -> float64 rounds once; /2 exact
        else:
            edges = np.array(
                [float(2 * (self.lo + j * step) - 1) / 2.0 for j in range(out + 1)],
                dtype=np.float64,
            )
        return edges, counts


class AdaptiveHistogram:
    """The progressive first-pass histogram while the range is unknown (approximate; worker
    only: ``np.bincount``).

    ``nbins`` bins of width ``2**k`` at global positions ``(a0 + i) * 2**k``. When a block falls
    outside the window, ``k`` grows just enough for everything seen to fit (bins merge in exact
    groups of ``2**dk``) and the window is re-centred: no count is ever split. Non-finite values
    are ignored; ``n`` counts the values binned. :meth:`rebin` spreads each bin's count evenly
    over the part of its width the data can occupy (the bins holding the smallest and largest
    value end there) onto the display bins [DC16]."""

    counts: NDArray[np.int64]

    def __init__(self, nbins: int = 1 << 14) -> None:
        n = operator.index(nbins)
        if n < 2:
            raise ValueError(f"an adaptive histogram needs at least 2 bins, not {n}")
        self.nbins = n
        self.counts = np.zeros(n, dtype=np.int64)
        self.n = 0
        self._k: int | None = None
        self._a0 = 0
        self._max_abs = 0.0
        self._lo = math.inf  # the smallest and largest finite value binned
        self._hi = -math.inf

    def update(self, block: NDArray[Any]) -> None:
        v = _float_values(block)
        if v.shape[0] == 0:
            return
        lo, hi = v.min(), v.max()
        if not (math.isfinite(lo) and math.isfinite(hi)):
            v = v[np.isfinite(v)]
            if v.shape[0] == 0:
                return
            lo, hi = v.min(), v.max()
        self._lo = min(self._lo, float(lo))
        self._hi = max(self._hi, float(hi))
        k = self._fit(float(lo), float(hi))
        g = np.floor(np.ldexp(v, -k))
        g -= float(self._a0)
        idx = g.astype(np.intp)
        np.clip(idx, 0, self.nbins - 1, out=idx)
        self.counts += np.bincount(idx, minlength=self.nbins)
        self.n += int(v.shape[0])

    def rebin(
        self, lo: float, hi: float, n: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(edges, counts)`` of ``n`` uniform bins over ``[lo, hi]`` (NumPy's edges, half
        scale beyond ±DBL_MAX/2), each count the share of the fine counts its range overlaps.
        Values are assumed spread evenly over each fine bin, except that the bins holding the
        smallest and the largest value are spread only from or up to that value (a single
        value is a point, counted like ``np.histogram``: an interior edge's value goes right,
        the last bin is closed), so ``rebin(min, max, n)`` keeps every value."""
        low, high = _outer_edges(lo, hi)
        grid = _Grid.build(low, high, operator.index(n))
        edges = grid.edges.copy()
        if self._k is None or self.n == 0:
            return edges, np.zeros(grid.nbins, dtype=np.float64)
        t = self._position(grid.edges)
        t_lo, t_hi = (float(p) for p in self._position(np.array([self._lo, self._hi])))
        occupied = np.flatnonzero(self.counts)
        first, last = int(occupied[0]), int(occupied[-1])
        inner = self.counts.astype(np.float64)
        inner[first] = inner[last] = 0.0
        cum = np.zeros(self.nbins + 1, dtype=np.float64)
        cum[1:] = np.cumsum(inner)
        below = np.interp(t, np.arange(self.nbins + 1, dtype=np.float64), cum)
        if first == last:
            below += float(self.counts[first]) * _spread(t, t_lo, t_hi)
        else:
            below += float(self.counts[first]) * _spread(t, t_lo, float(first + 1))
            below += float(self.counts[last]) * _spread(t, float(last), t_hi)
        return edges, np.diff(below)

    def _position(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Positions in fine-bin units from bin 0 (``inf`` far outside the data's range)."""
        k = self._k if self._k is not None else 0
        with np.errstate(over="ignore", under="ignore"):
            t = np.ldexp(values, -k)
        t -= float(self._a0)
        return t

    def _fit(self, lo: float, hi: float) -> int:
        """Make ``[lo, hi]`` and every counted bin fit the window; returns ``k``."""
        self._max_abs = max(self._max_abs, abs(lo), abs(hi))
        floor_k = -1074
        if self._max_abs > 0.0:
            floor_k = max(floor_k, _exponent(self._max_abs) - _ADAPTIVE_RESOLUTION_BITS)
        old_k = self._k
        occupied = np.flatnonzero(self.counts)
        if old_k is not None and old_k >= floor_k:
            first = math.floor(math.ldexp(lo, -old_k))
            last = math.floor(math.ldexp(hi, -old_k))
            if first >= self._a0 and last < self._a0 + self.nbins:
                return old_k
        k = floor_k if old_k is None else max(old_k, floor_k)
        half_span = hi / 2 - lo / 2  # hi - lo overflows for ±DBL_MAX data
        if half_span > 0.0:
            # 2**k >= span / 2**(bits of nbins): within a step or two of the smallest fit.
            k = max(k, _exponent(half_span) + 1 - self.nbins.bit_length())
        keep = old_k is not None and occupied.shape[0] > 0
        g_lo = self._a0 + int(occupied[0]) if keep else 0
        g_hi = self._a0 + int(occupied[-1]) if keep else 0
        dk = 0
        while True:
            u_lo = math.floor(math.ldexp(lo, -k))
            u_hi = math.floor(math.ldexp(hi, -k))
            if keep and old_k is not None:
                dk = k - old_k
                u_lo = min(u_lo, g_lo >> dk)
                u_hi = max(u_hi, g_hi >> dk)
            if u_hi - u_lo < self.nbins:
                break
            k += 1
        a0 = u_lo - (self.nbins - 1 - (u_hi - u_lo)) // 2
        if keep:
            g = (occupied.astype(np.int64) + self._a0) >> dk
            moved = np.zeros(self.nbins, dtype=np.int64)
            np.add.at(moved, (g - a0).astype(np.intp), self.counts[occupied])
            self.counts = moved
        self._k = k
        self._a0 = a0
        return k


class Density2D:
    """A 2-D histogram of ``(x, y)`` pairs, ``counts[iy, ix]`` of shape ``(ny, nx)``
    (row-major, for ``imageAxisOrder="row-major"``), equal to ``np.histogram2d(x, y,
    bins=(nx, ny), range=(x_range, y_range)).T`` (worker only: ``np.bincount``) [DC18].

    A pair with a non-finite coordinate is dropped (``n_dropped``); under ``log_x``/``log_y``
    a finite pair whose coordinate on that axis is ``<= 0`` is left out and counted in
    ``n_nonpositive``, and log10 of the others is binned (the range is then in log10 units); a
    pair outside a range is dropped (``n_dropped``). ``n_in + n_dropped + n_nonpositive`` is
    every pair fed. Each :meth:`update` makes one ``np.bincount`` call, so callers pass at
    least 262,144 pairs where they can (``plot_scan.DENSITY_SLICE``)."""

    counts: NDArray[np.int64]
    n_in: int
    n_dropped: int
    n_nonpositive: int

    def __init__(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        nx: int,
        ny: int,
        *,
        log_x: bool = False,
        log_y: bool = False,
    ) -> None:
        self.nx = operator.index(nx)
        self.ny = operator.index(ny)
        if self.nx < 1 or self.ny < 1:
            raise ValueError(f"a density grid needs at least 1 x 1 bins, not {nx} x {ny}")
        self.x_range = _outer_edges(*x_range)
        self.y_range = _outer_edges(*y_range)
        self.log_x = bool(log_x)
        self.log_y = bool(log_y)
        self._gx = _Grid.build(*self.x_range, self.nx)
        self._gy = _Grid.build(*self.y_range, self.ny)
        self.counts = np.zeros((self.ny, self.nx), dtype=np.int64)
        self.n_in = 0
        self.n_dropped = 0
        self.n_nonpositive = 0

    def update(self, x: NDArray[Any], y: NDArray[Any]) -> None:
        xs = _float_values(x)
        ys = _float_values(y)
        if xs.shape != ys.shape:
            raise ValueError(f"x and y differ in length: {xs.shape[0]} and {ys.shape[0]}")
        total = int(xs.shape[0])
        if total == 0:
            return
        n_nonpositive = 0
        if self.log_x or self.log_y:
            ok = np.isfinite(xs)
            ok &= np.isfinite(ys)
            n_ok = int(np.count_nonzero(ok))
            nonpositive = np.zeros(total, dtype=np.bool_)
            if self.log_x:
                nonpositive |= xs <= 0.0
            if self.log_y:
                nonpositive |= ys <= 0.0
            nonpositive &= ok
            n_nonpositive = int(np.count_nonzero(nonpositive))
            ok &= ~nonpositive
            if n_ok - n_nonpositive < total:
                xs = xs[ok]
                ys = ys[ok]
            if self.log_x:
                xs = np.log10(xs)
            if self.log_y:
                ys = np.log10(ys)
        # On linear axes NaN and ±Inf fail these finite range comparisons, so they drop here.
        (xlo, xhi), (ylo, yhi) = self.x_range, self.y_range
        inside = xs >= xlo
        inside &= xs <= xhi
        inside &= ys >= ylo
        inside &= ys <= yhi
        n_in = int(np.count_nonzero(inside))
        if n_in < xs.shape[0]:
            xs = xs[inside]
            ys = ys[inside]
        self.n_in += n_in
        self.n_nonpositive += n_nonpositive
        self.n_dropped += total - n_in - n_nonpositive
        if n_in == 0:
            return
        flat = self._gy.index(ys)
        flat *= self.nx
        flat += self._gx.index(xs)
        self.counts += np.bincount(flat, minlength=self.nx * self.ny).reshape(self.ny, self.nx)

    def update_constant(self, count: int, x: float, y: float) -> None:
        """Add ``count`` copies of the pair ``(x, y)``."""
        n = _count(count)
        if n == 0:
            return
        x_cls, x_value = _classify(x)
        y_cls, y_value = _classify(y)
        if x_cls != "finite" or y_cls != "finite":  # NaN, ±Inf or NaT
            self.n_dropped += n
            return
        fx, fy = float(x_value), float(y_value)
        if (self.log_x and fx <= 0.0) or (self.log_y and fy <= 0.0):
            self.n_nonpositive += n
            return
        if self.log_x:
            fx = math.log10(fx)
        if self.log_y:
            fy = math.log10(fy)
        (xlo, xhi), (ylo, yhi) = self.x_range, self.y_range
        if not (xlo <= fx <= xhi and ylo <= fy <= yhi):
            self.n_dropped += n
            return
        self.counts[self._gy.index_of(fy), self._gx.index_of(fx)] += n
        self.n_in += n

    def update_rows(self, row0: int, count: int, y: float) -> None:
        """Add the pairs ``(row, y)`` for the ``count`` rows from ``row0``: a run of one value
        of a series plotted against the row index. Equal to :meth:`update` of
        ``np.arange(row0, row0 + count, dtype=np.float64)`` against ``y`` repeated, without
        materialising the rows: the rows are increasing, so the rows inside the X range and the
        first row of each X bin are found by a vectorised bisection (about 64 calls of the bin
        search over at most ``nx`` values)."""
        n = _count(count)
        r0 = operator.index(row0)
        if n == 0:
            return
        y_cls, y_value = _classify(y)
        if y_cls != "finite":  # NaN, ±Inf or NaT: never a finite pair
            self.n_dropped += n
            return
        fy = float(y_value)
        if self.log_y and fy <= 0.0:
            self.n_nonpositive += n
            return
        a, b = r0, r0 + n  # rows [a, b)
        if self.log_x and a <= 0:  # rows <= 0 have no log10
            k = min(b, 1) - a
            self.n_nonpositive += k
            a += k
        if a >= b:
            return
        if self.log_y:
            fy = math.log10(fy)
        (xlo, xhi), (ylo, yhi) = self.x_range, self.y_range
        if not ylo <= fy <= yhi:
            self.n_dropped += b - a
            return
        log_x = self.log_x

        def coords(rows: NDArray[np.int64]) -> NDArray[np.float64]:
            xs = rows.astype(np.float64)
            return np.log10(xs) if log_x else xs

        def first(
            lo: int, hi: int, test: Callable[[NDArray[np.float64]], NDArray[np.bool_]], m: int
        ) -> NDArray[np.int64]:
            """For each of ``m`` monotone tests (False then True along the rows), the first
            row of ``[lo, hi)`` passing it, else ``hi``."""
            low = np.full(m, lo, dtype=np.int64)
            high = np.full(m, hi, dtype=np.int64)
            open_ = low < high
            while bool(open_.any()):
                mid = np.minimum(low + (high - low) // 2, hi - 1)  # closed ones: a valid row
                ok = test(coords(mid))
                high = np.where(open_ & ok, mid, high)
                low = np.where(open_ & ~ok, mid + 1, low)
                open_ = low < high
            return high

        ra = int(first(a, b, lambda v: v >= xlo, 1)[0])
        rb = int(first(ra, b, lambda v: v > xhi, 1)[0])
        inside = rb - ra
        self.n_dropped += (b - a) - inside
        if inside == 0:
            return
        gx = self._gx
        k0 = gx.index_of(float(coords(np.array([ra], dtype=np.int64))[0]))
        k1 = gx.index_of(float(coords(np.array([rb - 1], dtype=np.int64))[0]))
        iy = self._gy.index_of(fy)
        if k1 > k0:
            ks = np.arange(k0 + 1, k1 + 1, dtype=np.intp)
            starts = first(ra, rb, lambda v: gx.index(v) >= ks, ks.shape[0])
            bounds = np.concatenate(([ra], starts, [rb])).astype(np.int64)
            self.counts[iy, k0 : k1 + 1] += np.diff(bounds)
        else:
            self.counts[iy, k0] += inside
        self.n_in += inside

    def merge(self, other: Density2D) -> None:
        same = (
            other.x_range == self.x_range
            and other.y_range == self.y_range
            and (other.nx, other.ny, other.log_x, other.log_y)
            == (self.nx, self.ny, self.log_x, self.log_y)
        )
        if not same:
            raise ValueError("only density grids of the same ranges, size and axes can be merged")
        self.counts += other.counts
        self.n_in += other.n_in
        self.n_dropped += other.n_dropped
        self.n_nonpositive += other.n_nonpositive

    def snapshot(self) -> NDArray[np.uint32]:
        """A copy of the counts as uint32, saturating at 2**32 - 1."""
        return np.minimum(self.counts, _UINT32_MAX).astype(np.uint32)


def _spread(t: NDArray[np.float64], a: float, b: float) -> NDArray[np.float64]:
    """The share of values spread evenly over ``[a, b]`` that lies below each position ``t``
    (all of them at ``t >= b``); for a point (``a == b``) none below ``a`` and, as a closed last
    display bin, all at the last position when it reaches ``a``."""
    if b > a:
        with np.errstate(over="ignore", invalid="ignore"):
            share = (t - a) / (b - a)
        return np.clip(share, 0.0, 1.0)
    share = (t > a).astype(np.float64)
    if t.shape[0] and t[-1] >= a:
        share[-1] = 1.0
    return share


# ---------------------------------------------------------------------------------- order
def _first_true(mask: NDArray[np.bool_]) -> int | None:
    if mask.shape[0] == 0:
        return None
    i = int(np.argmax(mask))
    return i if bool(mask[i]) else None


class MonotonicCheck:
    """Whether the finite values of a column, in row order, never decrease or never increase
    [DC19].

    Non-finite values (NaN, ±Inf, int64 NaT) are skipped and counted in ``n_nan``; every other
    value is compared with the previous finite one, carried across blocks and fill runs, so an
    inversion hidden behind a NaN or split by a block boundary counts. ``first_break_row`` is
    the first row whose value is smaller than the previous finite value, or larger when the
    first change was a decrease (``None`` while sorted). Values compare exactly in their own
    kind (uint64 and int64 included). Blocks come in increasing row order; ``row0`` is the row
    of a block's first value.

    Thread: any one thread at a time (the I/O thread or the worker): it makes no GIL-holding
    NumPy call (rule 29)."""

    non_decreasing: bool
    non_increasing: bool
    n_nan: int
    first_break_row: int | None

    def __init__(self) -> None:
        self.non_decreasing = True
        self.non_increasing = True
        self.n_nan = 0
        self.first_break_row = None
        self._last: Number | None = None
        self._direction = 0  # sign of the first change: +1 increase, -1 decrease, 0 none yet

    @property
    def sorted(self) -> Sortedness:
        if self.non_decreasing and self.non_increasing:
            return "constant"
        if self.non_decreasing:
            return "increasing"
        if self.non_increasing:
            return "decreasing"
        return "no"

    def update(self, x: NDArray[Any], row0: int) -> None:
        a = _real(x)
        if a.shape[0] == 0:
            return
        rows: NDArray[np.intp] | None = None
        if a.dtype.kind == "f":
            lo, hi = a.min(), a.max()
            if not (math.isfinite(lo) and math.isfinite(hi)):
                good = np.isfinite(a)
                rows = np.flatnonzero(good)
        elif _is_int64(a) and int(a.min()) == _NAT:
            rows = np.flatnonzero(a != _NAT)
        if rows is not None:
            self.n_nan += int(a.shape[0] - rows.shape[0])
            if rows.shape[0] == 0:
                return
            a = a[rows]
        if self.first_break_row is None:
            self._scan(a, rows, operator.index(row0))
        self._last = a[-1].item()

    def update_constant(self, count: int, value: object, row0: int) -> None:
        n = _count(count)
        if n == 0:
            return
        cls, v = _classify(value)
        if cls != "finite":
            self.n_nan += n
            return
        if self.first_break_row is None and self._last is not None:
            self._step(v > self._last, v < self._last, operator.index(row0))
        self._last = v

    def _row(self, rows: NDArray[np.intp] | None, row0: int, i: int) -> int:
        return row0 + (i if rows is None else int(rows[i]))

    def _scan(self, v: NDArray[Any], rows: NDArray[np.intp] | None, row0: int) -> None:
        """Find the first increase and the first decrease among the steps of this block (step
        0: from the carried value to ``v[0]``; step ``i``: ``v[i-1]`` to ``v[i]``) as far as
        they can still change the result."""
        need_inc = self._direction <= 0
        need_dec = self._direction >= 0
        first_inc: int | None = None
        first_dec: int | None = None
        if self._last is not None:
            v0 = v[0].item()
            if v0 > self._last:
                first_inc = 0
            elif v0 < self._last:
                first_dec = 0
        if need_inc and first_inc is None and v.shape[0] > 1:
            j = _first_true(v[1:] > v[:-1])
            first_inc = None if j is None else j + 1
        if need_dec and first_dec is None and v.shape[0] > 1:
            j = _first_true(v[1:] < v[:-1])
            first_dec = None if j is None else j + 1
        if first_inc is not None:
            self.non_increasing = False
        if first_dec is not None:
            self.non_decreasing = False
        if self._direction == 0:
            if first_inc is not None and (first_dec is None or first_inc < first_dec):
                self._direction = 1
            elif first_dec is not None:
                self._direction = -1
        if self._direction > 0 and first_dec is not None:
            self.first_break_row = self._row(rows, row0, first_dec)
        elif self._direction < 0 and first_inc is not None:
            self.first_break_row = self._row(rows, row0, first_inc)

    def _step(self, increase: bool, decrease: bool, row: int) -> None:
        """One step (from the carried value to a fill run's value at ``row``)."""
        if increase:
            self.non_increasing = False
        if decrease:
            self.non_decreasing = False
        if self._direction == 0:
            self._direction = 1 if increase else -1 if decrease else 0
        elif (self._direction > 0 and decrease) or (self._direction < 0 and increase):
            self.first_break_row = row

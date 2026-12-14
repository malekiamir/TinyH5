"""Image arithmetic: overview and detail factors, block means of residuals, contrast levels and
the mapping of values to colormap indices (Milestone 5a contract 4.1.1).

Pure module (rule R14): it imports the standard library and NumPy only. Every function runs on
any thread; a :class:`BlockAccumulator` is used by one thread at a time (the I/O thread or the
worker builds it, the UI thread never sees it).

**Factors.** An image of ``rows × cols`` pixels is reduced by a row factor ``fr`` and a column
factor ``fc`` (Python ints, so 10**10 rows are fine): one output pixel is the mean of a
``fr × fc`` block. :func:`overview_factors` picks powers of two that fit an overview into
``max_pixels``: equal factors with square pixels (images up to :data:`SQUARE_MAX_ASPECT` : 1),
otherwise the factor of the side whose reduced extent is larger is doubled until it fits, so a
10**10 × 10**6 grid gets about 1,200 × 980 overview pixels instead of a 76,294 × 8 sliver
(review M1). :func:`reduce_factors` gives the detail factors ``(kr, kc)`` of a visible region.

**Residuals (review M2).** Layers hold ``float32`` *residuals* ``mean - offset``. The offset is 0
for dtypes whose values float32 holds exactly (:func:`exact_in_float32`); otherwise it is the
first finite value a build meets, kept for the whole layer, so f8 ``1e9 + 0.5 k``, int64
nanosecond times and uint64 near 2**63 keep their variation where plain float32 keeps 9, 1 and 1
distinct values. Integer residuals are formed exactly in int64 (a modular subtraction in the
block's own 64-bit kind, read as int64) whenever they fit, and summed exactly in int64 when the
sums fit; other data goes through float64. Residuals beyond ±3.4 × 10**38 are clipped to
±:data:`FLOAT32_MAX` (they draw in the colormap's end colour), never to NaN.

**Mapping.** :func:`map_to_index` turns residuals into indices 1..255 of a 256-entry lookup
table (slot :data:`NAN_INDEX` 0 is transparent for NaN and ±Inf) over a slice of the flat array,
so the UI thread maps at most :data:`MAP_SLICE_PIXELS` per event-loop turn (rule 50).
:func:`percentile_levels` takes contrast levels from at most :data:`PERCENTILE_SAMPLES`
strided samples.

Measured costs [IM2]: mapping 3.7-4.2 ms per 2**20 float32 (worst slice 6.9 ms), percentiles of
2**18 samples 2.2-3.9 ms. No function here warns under ``-W error``: overflows of the float32
mapping clip to an end under ``np.errstate``.
"""

from __future__ import annotations

import math
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DETAIL_MAX_PIXELS",
    "DETAIL_MIN_PIXELS",
    "FLOAT32_MAX",
    "HIGH_PERCENT",
    "LOW_PERCENT",
    "MAP_SLICE_PIXELS",
    "NAN_INDEX",
    "OVERVIEW_MAX_PIXELS",
    "OVERVIEW_MIN_PIXELS",
    "PERCENTILE_SAMPLES",
    "SQUARE_MAX_ASPECT",
    "BlockAccumulator",
    "band_rows",
    "exact_in_float32",
    "map_to_index",
    "overview_factors",
    "percentile_levels",
    "reduce_factors",
    "reduced_shape",
    "rgb_block_means",
    "symmetric_levels",
]

OVERVIEW_MAX_PIXELS: Final = 1 << 21  #: overview cap (5 B/px in plot_buffers: 10 MiB) [IM2]
OVERVIEW_MIN_PIXELS: Final = 1 << 16  #: below this an open is refused (3.8)
#: Detail cap: the device pixels of a 1450 × 1450 logical view at DPR 2.
DETAIL_MAX_PIXELS: Final = 1 << 22
DETAIL_MIN_PIXELS: Final = 1 << 16
MAP_SLICE_PIXELS: Final = 1 << 20  #: one UI mapping slice: <= 6.9 ms [IM2]
PERCENTILE_SAMPLES: Final = 1 << 18  #: <= 7.2 ms of np.partition [IM2]
LOW_PERCENT: Final = 1.0
HIGH_PERCENT: Final = 99.0
#: LUT slot of NaN and ±Inf (transparent); finite values map to 1..255.
NAN_INDEX: Final = 0
#: Longer side / shorter side up to which pixels are square by default (7 #18).
SQUARE_MAX_ASPECT: Final = 16
#: Residuals are clipped to ±this (cut 1.3 #12): the largest finite float32.
FLOAT32_MAX: Final = 3.4028234663852886e38

#: Residuals are clipped to ±2**900 before they are summed: a block of up to 2**62 pixels then
#: sums to at most 2**962, so no float64 sum overflows (and no +Inf meets a -Inf to make NaN).
#: Everything beyond FLOAT32_MAX draws in the end colour anyway.
_SUM_CLIP: Final = 2.0**900
#: Elements per NumPy call when the caller gives no ``slice_elems``: bounds the float64
#: temporaries of one call to 8 MiB whatever the size of the block added.
_DEFAULT_SLICE: Final = 1 << 20
#: Output pixels one accumulator may hold (16 B each: 256 MiB). The scans keep theirs at 2**19
#: (IMAGE_ACC_MAX_PIXELS); this guards against an allocation nothing could hold.
_MAX_OUTPUT_PIXELS: Final = 1 << 24
#: Pixels of one block at most, so counts, int64 sums of uint8 channels and float64 counts
#: stay exact.
_MAX_BLOCK_PIXELS: Final = 1 << 53
_INT64_MIN: Final = -(1 << 63)
_INT64_END: Final = 1 << 63
_UINT64_MOD: Final = 1 << 64
_CHANNELS: Final = frozenset({0, 3, 4})
_LEVEL_STEPS: Final = 254.0  # finite values map to 1 + round(t), t in [0, 254]
_MID_INDEX: Final = 128  # every finite value when lo == hi
_FLOAT32_TINY: Final = 1.1754943508222875e-38  # the smallest normal float32


# ------------------------------------------------------------------------------- helpers
def _count(name: str, value: object, *, minimum: int = 0) -> int:
    """A Python int argument (NumPy integers accepted, bools refused) of at least
    ``minimum``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    count = int(value)
    if count < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {count}")
    return count


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _number(name: str, value: object) -> int | float | None:
    """``value`` as a Python int or float (bools and NumPy numbers converted), or ``None``."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    raise TypeError(f"{name} must be an int, a float or None, not {type(value).__name__}")


def _is_finite(value: int | float) -> bool:
    return isinstance(value, int) or math.isfinite(value)


def _wrap64(value: int) -> int:
    """``value`` modulo 2**64 as a signed 64-bit int (two's complement)."""
    return ((value - _INT64_MIN) % _UINT64_MOD) + _INT64_MIN


def _clipped(value: float, bound: float) -> float:
    return bound if value > bound else -bound if value < -bound else value


def _residual(value: int | float, offset: int | float) -> float:
    """``value - offset`` as a float64, exact for two ints, clipped to ±2**900."""
    if isinstance(value, int) and isinstance(offset, int):
        diff = value - offset
        if abs(diff) >= 1 << 900:
            return _SUM_CLIP if diff > 0 else -_SUM_CLIP
        return float(diff)
    try:
        delta = float(value) - float(offset)
    except OverflowError:  # an int beyond float range
        return _SUM_CLIP if value > offset else -_SUM_CLIP
    return _clipped(delta, _SUM_CLIP) if math.isfinite(delta) else math.copysign(_SUM_CLIP, delta)


def _int_offset(offset: int | float) -> int | None:
    """The offset as an exact int when it is one (a float with an integral value counts)."""
    if isinstance(offset, int):
        return offset
    if math.isfinite(offset) and offset.is_integer():
        return int(offset)
    return None


def _breaks(rel: int, n: int, k: int) -> tuple[NDArray[np.intp], NDArray[np.int64], int]:
    """For ``n`` consecutive positions starting ``rel`` positions after the origin of blocks of
    ``k``: the indices where a block starts (``np.add.reduceat`` indices, the first 0), the
    number of positions in each of those blocks, and the index of the first block."""
    first_block = rel // k
    first_len = k - rel % k
    if first_len >= n:
        idx = np.zeros(1, dtype=np.intp)
    else:
        idx = np.concatenate(
            (np.zeros(1, dtype=np.intp), np.arange(first_len, n, k, dtype=np.intp))
        )
    sizes = np.diff(np.append(idx, n)).astype(np.int64)
    return idx, sizes, first_block


def _reduce2(
    values: NDArray[Any],
    idx_r: NDArray[np.intp],
    idx_c: NDArray[np.intp],
    k: tuple[int, int],
    dtype: type[Any] | None = None,
) -> NDArray[Any]:
    """Sums of ``values`` (2-D, or 3-D with channels last) over the blocks of ``k = (kr, kc)``
    that the row and column break indices delimit (in ``dtype`` when given)."""
    return _sum_axis(_sum_axis(values, 0, idx_r, k[0], dtype), 1, idx_c, k[1], dtype)


def _sum_axis(
    values: NDArray[Any], axis: int, idx: NDArray[np.intp], k: int, dtype: type[Any] | None
) -> NDArray[Any]:
    """Sums along ``axis`` over blocks of ``k`` positions starting at the indices ``idx`` (the
    first block and the last may be partial). The full blocks between them are summed through
    one reshape (pairwise sums, no per-block loop); ``np.add.reduceat`` over many small
    segments took 18 ms per 2**20 uint8 elements at k = 2."""
    n = int(values.shape[axis])
    if len(idx) == n:  # one position per block: nothing to sum
        return values if dtype is None or values.dtype == dtype else values.astype(dtype)

    def take(a: int, b: int) -> NDArray[Any]:
        return values[(slice(None),) * axis + (slice(a, b),)]

    if len(idx) == 1:
        return values.sum(axis=axis, keepdims=True, dtype=dtype)
    head = int(idx[1])
    last = int(idx[-1])
    full_end = n if n - last == k else last
    pieces = [take(0, head).sum(axis=axis, keepdims=True, dtype=dtype)]
    count = (full_end - head) // k
    if count:
        middle = take(head, full_end)
        shape = (*middle.shape[:axis], count, k, *middle.shape[axis + 1 :])
        pieces.append(middle.reshape(shape).sum(axis=axis + 1, dtype=dtype))
    if full_end < n:
        pieces.append(take(full_end, n).sum(axis=axis, keepdims=True, dtype=dtype))
    return np.concatenate(pieces, axis=axis)


def _block_sizes(n: int, k: int, out: int) -> NDArray[np.int64]:
    """Positions in each of the ``out`` blocks of ``k`` covering ``n`` positions."""
    sizes = np.full(out, k, dtype=np.int64)
    if out:
        sizes[-1] = n - (out - 1) * k
    return sizes


# ------------------------------------------------------------------------------- factors
def overview_factors(
    rows: int, cols: int, max_pixels: int = OVERVIEW_MAX_PIXELS, *, square: bool
) -> tuple[int, int]:
    """``(fr, fc)``: powers of two (Python ints) with ``ceil(rows / fr) * ceil(cols / fc) <=
    max_pixels``. With ``square`` both are the same, the smallest such power; otherwise, from
    ``(1, 1)``, the factor of the side whose reduced extent is larger (ties: rows) is doubled
    until the overview fits, so neither side is reduced more than it must: 10**10 × 10**6
    gives (2**23, 2**10), 1,193 × 977 pixels; 10**8 × 128 gives (8192, 1)."""
    rows = _count("rows", rows)
    cols = _count("cols", cols)
    cap = _count("max_pixels", max_pixels, minimum=1)
    if square:
        f = 1
        while _ceil_div(rows, f) * _ceil_div(cols, f) > cap:
            f *= 2
        return f, f
    fr = fc = 1
    while True:
        r, c = _ceil_div(rows, fr), _ceil_div(cols, fc)
        if r * c <= cap:
            return fr, fc
        if r >= c:
            fr *= 2
        else:
            fc *= 2


def reduced_shape(rows: int, cols: int, kr: int, kc: int) -> tuple[int, int]:
    """``(ceil(rows / kr), ceil(cols / kc))``: the output pixels of ``kr × kc`` blocks."""
    rows = _count("rows", rows)
    cols = _count("cols", cols)
    kr = _count("kr", kr, minimum=1)
    kc = _count("kc", kc, minimum=1)
    return _ceil_div(rows, kr), _ceil_div(cols, kc)


def reduce_factors(
    rows: int, cols: int, target_rows: int, target_cols: int, *, square: bool
) -> tuple[int, int]:
    """``(kr, kc) = (max(1, ceil(rows / target_rows)), max(1, ceil(cols / target_cols)))``,
    both the larger of the two with ``square``: the smallest integer factors that reduce a
    ``rows × cols`` region to at most ``target_rows × target_cols`` output pixels."""
    rows = _count("rows", rows)
    cols = _count("cols", cols)
    th = _count("target_rows", target_rows, minimum=1)
    tw = _count("target_cols", target_cols, minimum=1)
    kr = max(1, _ceil_div(rows, th))
    kc = max(1, _ceil_div(cols, tw))
    if square:
        k = max(kr, kc)
        return k, k
    return kr, kc


def band_rows(fr: int, tile_rows: int, window_rows: int) -> int:
    """Data rows of one overview band, so a band finalizes whole overview rows: chunked data
    (``tile_rows > 0``) ``lcm(fr, tile_rows)``; unchunked ``fr * ceil(window_rows / fr)``."""
    fr = _count("fr", fr, minimum=1)
    tile_rows = _count("tile_rows", tile_rows)
    window_rows = _count("window_rows", window_rows, minimum=1)
    if tile_rows > 0:
        return math.lcm(fr, tile_rows)
    return fr * _ceil_div(window_rows, fr)


def exact_in_float32(dtype: np.dtype[Any]) -> bool:
    """Whether float32 holds every value of ``dtype`` exactly, so its layers need no offset:
    bool, (u)int8/16, float16/32 (enums and bitfields read as such integers too). Structured,
    complex, time, 32/64-bit integer and float64 dtypes need one."""
    dt = np.dtype(dtype)
    if dt.fields is not None or dt.subdtype is not None:
        return False
    kind = dt.kind
    return kind == "b" or (kind in "iu" and dt.itemsize <= 2) or (kind == "f" and dt.itemsize <= 4)


# --------------------------------------------------------------------- block accumulator
class BlockAccumulator:
    """Finite sums and counts of kr x kc blocks of residuals (value - offset) over data rows
    [row0, row0 + rows) and columns [0, cols), as if every pixel held `fill` (None or non-finite:
    as if empty) until a window replaces it. Windows never overlap. Thread: any (one owner).

    Blocks start at ``row0`` and column 0; the last block row and column may be partial (their
    means are over the pixels they hold). ``channels`` 3 or 4 accumulate per-channel ``uint8``
    means (RGB/RGBA, no offset), rounded half up by :meth:`finish`.

    Memory: :attr:`nbytes` (16 B per output pixel and channel; 24 B for a fill with a residual
    over blocks of 2**31 pixels or more) is held from construction on;
    each :meth:`add` call allocates at most about 9 bytes per element of one slice of the
    block (2**20 elements by default, ``slice_elems`` when given) for its float64 temporaries.
    """

    __slots__ = (
        "_channels",
        "_cols",
        "_count",
        "_fill",
        "_fill_resid",
        "_kc",
        "_kr",
        "_left",
        "_offset",
        "_out_cols",
        "_out_rows",
        "_row0",
        "_rows",
        "_sum",
    )

    def __init__(
        self,
        row0: int,
        rows: int,
        cols: int,
        kr: int,
        kc: int,
        *,
        fill: float | int | None,
        offset: int | float | None,
        channels: int = 0,
    ) -> None:
        self._row0 = _count("row0", row0)
        self._rows = _count("rows", rows)
        self._cols = _count("cols", cols)
        self._kr = _count("kr", kr, minimum=1)
        self._kc = _count("kc", kc, minimum=1)
        self._channels = _count("channels", channels)
        if self._channels not in _CHANNELS:
            raise ValueError(f"channels must be 0, 3 or 4, got {self._channels}")
        self._out_rows = _ceil_div(self._rows, self._kr)
        self._out_cols = _ceil_div(self._cols, self._kc)
        if self._out_rows * self._out_cols > _MAX_OUTPUT_PIXELS:
            raise ValueError(
                f"an accumulator of {self._out_rows:,} × {self._out_cols:,} output pixels is "
                f"larger than {_MAX_OUTPUT_PIXELS:,}: process the image in bands"
            )
        if min(self._kr, self._rows) * min(self._kc, self._cols) >= _MAX_BLOCK_PIXELS:
            raise ValueError(f"blocks of {self._kr:,} × {self._kc:,} pixels are too large")
        fill_value = _number("fill", fill)
        if fill_value is not None and not _is_finite(fill_value):
            fill_value = None  # a NaN or infinite fill counts as empty
        off = _number("offset", offset)
        if off is not None and not _is_finite(off):
            raise ValueError(f"the offset must be finite, got {off}")
        shape = (self._out_rows, self._out_cols)
        self._fill_resid = 0.0
        self._fill: int | float | None = fill_value
        self._left: NDArray[Any] | None = None
        if self._channels:
            if off not in (None, 0):
                raise ValueError("RGB and RGBA accumulators take no offset")
            if fill_value is not None:
                fill_int = _int_offset(fill_value)
                if fill_int is None or not 0 <= fill_int <= 255:
                    raise ValueError(f"an RGB fill must be an int in 0..255, got {fill_value}")
                fill_value = self._fill = fill_int
            self._offset: int | float | None = 0
            sums = np.zeros((*shape, self._channels), dtype=np.int64)
            if fill_value is None:
                self._count: NDArray[Any] = np.zeros(shape, dtype=np.int64)
            else:
                self._count = self._pixels()
                if fill_value:
                    sums += self._count[:, :, None] * fill_value
            self._sum: NDArray[Any] = sums
            return
        if off is None and fill_value is not None:
            off = fill_value  # fixed at once by a finite fill
        self._offset = off
        self._sum = np.zeros(shape, dtype=np.float64)  # finite window residuals only
        if fill_value is not None and off is not None:  # off is the fill when none was given
            self._fill_resid = _residual(fill_value, off)
        if fill_value is None:
            self._count = np.zeros(shape, dtype=np.int64)  # finite window pixels
        elif not self._fill_resid:
            self._count = self._pixels()  # finite window pixels + unreplaced fill (residual 0)
        else:
            # The fill's residual is kept out of the sums (a 9.97e36 NetCDF fill folded in
            # would swamp the data of fully written blocks): finite window pixels and the
            # pixels no window replaced yet are counted apart, in int32 while blocks allow.
            small = min(self._kr, self._rows) * min(self._kc, self._cols) < 1 << 31
            counts = np.int32 if small else np.int64
            self._count = np.zeros(shape, dtype=counts)
            self._left = self._pixels().astype(counts)

    def _pixels(self) -> NDArray[np.int64]:
        """The pixels of each block (int64): the last block row and column may be partial."""
        return np.outer(
            _block_sizes(self._rows, self._kr, self._out_rows),
            _block_sizes(self._cols, self._kc, self._out_cols),
        )

    # ------------------------------------------------------------------ properties
    @property
    def offset(self) -> int | float | None:
        """The offset residuals are taken from: the one given, else the finite fill, else the
        first finite value added (``None`` until one is met); 0 for RGB."""
        return self._offset

    @property
    def nbytes(self) -> int:
        """16 B per output pixel (times the channels): what the accumulator holds. A finite fill
        whose residual is not 0 counts its pixels apart: 16 B while blocks hold fewer than
        2**31 pixels (two int32 counts), 24 B beyond."""
        pixels = self._out_rows * self._out_cols
        if self._channels:
            return pixels * 16 * self._channels
        held = self._sum.itemsize + self._count.itemsize
        if self._left is not None:
            held += self._left.itemsize
        return pixels * held

    @property
    def shape(self) -> tuple[int, int]:
        """``(out_rows, out_cols)`` of :meth:`finish`."""
        return self._out_rows, self._out_cols

    # ------------------------------------------------------------------ adding windows
    def add(self, block: NDArray[Any], r0: int, c0: int, *, slice_elems: int | None = None) -> None:
        """Replace the pixels of the window ``block`` (``(h, w)``, or ``(h, w, channels)`` of
        ``uint8``) of data rows ``r0..`` and columns ``c0..`` (numeric values: bool, integer and
        float kinds; complex data is passed as one of its parts).

        Residuals: float kinds block.astype(float64) - offset; integer kinds exactly in int64
        ((block - offset) with wraparound, read as int64) when the block's min - offset and
        max - offset (Python ints) lie in [-2**63, 2**63), else in float64. Integer and bool
        blocks skip the finite mask; at most ``slice_elems`` elements per NumPy call when given
        (the I/O thread passes IMAGE_COMPUTE_SLICE)."""
        if not isinstance(block, np.ndarray):
            raise TypeError(f"block must be a NumPy array, not {type(block).__name__}")
        a: NDArray[Any] = block
        if self._channels:
            if a.ndim != 3 or a.shape[2] != self._channels:
                raise ValueError(
                    f"an RGB block must have shape (h, w, {self._channels}), not {a.shape}"
                )
            if a.dtype != np.uint8:
                raise TypeError(f"RGB blocks must hold uint8, not {a.dtype}")
        else:
            if a.ndim != 2:
                raise ValueError(f"a block must have 2 dimensions, not {a.ndim}")
            if a.dtype.kind not in "biuf":
                raise TypeError(
                    f"blocks must hold bool, integer or float values, not {a.dtype} "
                    "(complex data is added as one of its parts)"
                )
        r0 = _count("r0", r0)
        c0 = _count("c0", c0)
        step = (
            _DEFAULT_SLICE if slice_elems is None else _count("slice_elems", slice_elems, minimum=1)
        )
        h, w = int(a.shape[0]), int(a.shape[1])
        if r0 < self._row0 or r0 + h > self._row0 + self._rows or c0 + w > self._cols:
            raise ValueError(
                f"the window of rows [{r0}, {r0 + h}) and columns [{c0}, {c0 + w}) lies outside "
                f"rows [{self._row0}, {self._row0 + self._rows}) and columns [0, {self._cols})"
            )
        if h == 0 or w == 0:
            return
        if not self._channels and self._offset is None:
            self._offset = _first_finite(a, step)
        per_pixel = max(1, self._channels)
        row_elems = w * per_pixel
        if row_elems <= step:
            band = max(1, step // row_elems)
            for i in range(0, h, band):
                self._add_part(a[i : i + band], r0 + i, c0)
            return
        width = max(1, step // per_pixel)
        for i in range(h):
            for j in range(0, w, width):
                self._add_part(a[i : i + 1, j : j + width], r0 + i, c0 + j)

    def _add_part(self, part: NDArray[Any], r: int, c: int) -> None:
        """Accumulate one slice (at most the slice size of elements) at data row ``r``, column
        ``c``."""
        idx_r, rsz, br0 = _breaks(r - self._row0, int(part.shape[0]), self._kr)
        idx_c, csz, bc0 = _breaks(c, int(part.shape[1]), self._kc)
        target = (slice(br0, br0 + len(idx_r)), slice(bc0, bc0 + len(idx_c)))
        covered = np.outer(rsz, csz)
        if self._channels:
            self._sum[target] += _reduce2(part, idx_r, idx_c, (self._kr, self._kc), np.int64)
            if self._fill is None:
                self._count[target] += covered
            elif self._fill:
                self._sum[target] -= covered[:, :, None] * int(self._fill)
            return
        finite: NDArray[np.int64] | None = None  # None: every pixel of the part is finite
        if part.dtype.kind == "f":
            sums, finite = self._float_sums(part, idx_r, idx_c)
        else:
            sums = self._int_sums(part, idx_r, idx_c)
        self._sum[target] += sums
        if self._left is not None:  # a fill with a residual: counted apart
            self._count[target] += covered if finite is None else finite
            self._left[target] -= covered
        elif self._fill is None:
            self._count[target] += covered if finite is None else finite
        elif finite is not None:  # the fill counted every pixel: take the non-finite ones out
            self._count[target] += finite - covered

    def _float_sums(
        self, part: NDArray[Any], idx_r: NDArray[np.intp], idx_c: NDArray[np.intp]
    ) -> tuple[NDArray[np.float64], NDArray[np.int64] | None]:
        """Sums of the finite residuals per block and their counts (``None``: all finite)."""
        v = part.astype(np.float64)
        bad = ~np.isfinite(v)
        offset = self._offset
        if offset:
            with np.errstate(over="ignore", invalid="ignore"):
                np.subtract(v, float(offset), out=v)
        np.clip(v, -_SUM_CLIP, _SUM_CLIP, out=v)
        if not bad.any():
            return _reduce2(v, idx_r, idx_c, (self._kr, self._kc)), None
        np.copyto(v, 0.0, where=bad)
        sums = _reduce2(v, idx_r, idx_c, (self._kr, self._kc))
        np.logical_not(bad, out=bad)
        counts: NDArray[np.int64] = _reduce2(bad, idx_r, idx_c, (self._kr, self._kc), np.int64)
        return sums, counts

    def _int_sums(
        self, part: NDArray[Any], idx_r: NDArray[np.intp], idx_c: NDArray[np.intp]
    ) -> NDArray[np.float64]:
        # Integers are always finite: the first block fixed the offset if none was given.
        offset = 0 if self._offset is None else self._offset
        lo, hi = int(part.min()), int(part.max())
        exact = _int_offset(offset)
        k = (self._kr, self._kc)
        if exact is not None and lo - exact >= _INT64_MIN and hi - exact < _INT64_END:
            sums_fit = max(abs(lo - exact), abs(hi - exact)) * part.size < _INT64_END
            if sums_fit and exact == 0 and (part.dtype.kind != "u" or part.dtype.itemsize < 8):
                # The values are the residuals: summed in int64 without a residual array.
                direct: NDArray[Any] = _reduce2(part, idx_r, idx_c, k, np.int64)
                return direct.astype(np.float64)
            resid = _int_residuals(part, exact)
            if sums_fit:
                sums: NDArray[Any] = _reduce2(resid, idx_r, idx_c, k, np.int64)
                return sums.astype(np.float64)
            return _reduce2(resid.astype(np.float64), idx_r, idx_c, k)
        v = part.astype(np.float64)
        np.subtract(v, float(offset), out=v)
        return _reduce2(v, idx_r, idx_c, k)

    # ------------------------------------------------------------------ result
    def finish(self) -> NDArray[Any]:
        """float32 (out_rows, out_cols) residual means clipped to ±FLOAT32_MAX, NaN where a
        block has no finite pixel; uint8 rounded means (out_rows, out_cols, channels) for RGB
        (rounded half up; 0 where a block holds no pixel). A fresh array per call."""
        if self._channels:
            counts = self._count[:, :, None]
            has = counts > 0
            num = 2 * self._sum + counts
            den = np.where(has, 2 * counts, 1)
            means = np.where(has, num // den, 0)
            np.clip(means, 0, 255, out=means)
            return means.astype(np.uint8)
        mean = np.full((self._out_rows, self._out_cols), np.nan, dtype=np.float64)
        total, counts = self._sum, self._count
        if self._left is not None:
            total = total + self._left * self._fill_resid
            counts = counts.astype(np.int64) + self._left
        np.divide(total, counts, out=mean, where=counts > 0)
        np.clip(mean, -FLOAT32_MAX, FLOAT32_MAX, out=mean)
        return mean.astype(np.float32)


def _first_finite(a: NDArray[Any], step: int) -> int | float | None:
    """The first finite element of the 2-D ``a`` in C order (a Python int for integer and bool
    kinds, a float for floats); ``None`` when there is none. At most ``step`` elements per
    call."""
    if a.dtype.kind != "f":
        return int(a[0, 0])
    cols = int(a.shape[1])
    rows = max(1, step // cols)
    width = cols if cols <= step else step
    for i in range(0, int(a.shape[0]), rows):
        for j in range(0, cols, width):
            part = a[i : i + rows, j : j + width]
            found = np.isfinite(part)
            if found.any():
                at = np.unravel_index(int(found.argmax()), found.shape)
                return float(part[at])
    return None


def _int_residuals(part: NDArray[Any], offset: int) -> NDArray[np.int64]:
    """``part - offset`` in int64 by modular arithmetic: exact whenever the true residuals
    lie in [-2**63, 2**63) (the caller checks)."""
    if part.dtype.kind == "u" and part.dtype.itemsize == 8:
        u = part.astype(np.uint64)
        u -= np.uint64(offset % _UINT64_MOD)
        return u.view(np.int64)
    resid = part.astype(np.int64)
    if offset:
        resid -= np.int64(_wrap64(offset))
    return resid


# ------------------------------------------------------------------------------- levels
def percentile_levels(
    values: NDArray[Any],
    low: float = LOW_PERCENT,
    high: float = HIGH_PERCENT,
    *,
    samples: int = PERCENTILE_SAMPLES,
) -> tuple[float, float] | None:
    """The ``low`` and ``high`` percentiles of the residuals ``values``: of the finite values of
    a strided subsample of at most ``samples`` elements, by ``np.partition`` (the nearest
    rank; a value filling more than half the samples is counted, not partitioned, see
    :func:`_dominant_split`). ``None`` when no sampled value is finite; ``lo == hi`` is widened to
    ``(lo - 0.5, hi + 0.5)`` for display (by more when 0.5 is below the values' precision)."""
    if not isinstance(values, np.ndarray):
        raise TypeError(f"values must be a NumPy array, not {type(values).__name__}")
    lo_pct, hi_pct = float(low), float(high)
    if not 0.0 <= lo_pct <= hi_pct <= 100.0:
        raise ValueError(f"percentiles must satisfy 0 <= low <= high <= 100, got {low}, {high}")
    cap = _count("samples", samples, minimum=1)
    n = int(values.size)
    if n == 0:
        return None
    flat = values.reshape(-1) if values.flags.c_contiguous else np.ravel(values)
    sub = flat[:: _ceil_div(n, cap)]
    finite = sub[np.isfinite(sub)]
    m = int(finite.size)
    if m == 0:
        return None
    k_lo = math.floor(lo_pct / 100.0 * (m - 1) + 0.5)
    k_hi = math.floor(hi_pct / 100.0 * (m - 1) + 0.5)
    split = _dominant_split(finite)
    if split is not None:
        lo, hi = _split_rank(split, k_lo), _split_rank(split, k_hi)
    else:
        # One selection each: the high rank is selected among the values above the low one
        # (2.5 ms for 2**18 samples here, against 3.1 ms for np.partition with both ranks).
        finite.partition(k_lo)
        lo = float(finite[k_lo])
        if k_hi > k_lo:
            upper = finite[k_lo + 1 :]
            upper.partition(k_hi - k_lo - 1)
        hi = float(finite[k_hi])
    if lo == hi:
        width = 0.5
        if lo - width == lo or hi + width == hi:
            width = max(abs(lo), abs(hi)) * 2.0**-20
        return lo - width, hi + width
    return lo, hi


#: ``(values below, the value, its count, values above)`` of :func:`_dominant_split`.
_Split = tuple[NDArray[Any], float, int, NDArray[Any]]


def _dominant_split(finite: NDArray[Any]) -> _Split | None:
    """The samples split around a value that fills more than half of them, tried at the
    middle, first and last sample; None when none of the three does.

    Such a value is counted rather than partitioned: an overview of unwritten chunks is one
    fill value, and CI run 22's Linux runner spent 88-160 ms in ``np.partition`` on such
    samples (0.1-0.8 ms on the development machine, arm64 and x86-64 alike)."""
    m = int(finite.size)
    for index in (m // 2, 0, m - 1):
        value = finite[index]
        count = int(np.count_nonzero(finite == value))
        if 2 * count > m:
            return finite[finite < value], float(value), count, finite[finite > value]
    return None


def _split_rank(split: _Split, k: int) -> float:
    """The ``k``-th smallest sample (0-based) of a :func:`_dominant_split`: the same nearest
    rank ``np.partition`` selects over all of them."""
    below, value, count, above = split
    if k < below.size:
        below.partition(k)
        return float(below[k])
    k -= int(below.size) + count
    if k < 0:
        return value
    above.partition(k)
    return float(above[k])


def symmetric_levels(lo: float, hi: float) -> tuple[float, float]:
    """``(-m, m)`` with ``m = max(|lo|, |hi|)`` when ``lo < 0 < hi`` (a diverging map centred at
    0), else ``(lo, hi)``. The controller passes absolute values (``base + lo``)."""
    lo, hi = float(lo), float(hi)
    if lo < 0.0 < hi:
        m = max(-lo, hi)
        return -m, m
    return lo, hi


def map_to_index(  # noqa: PLR0917  (the signature of contract 4.1.1)
    values: NDArray[np.float32],
    lo: float,
    hi: float,
    out: NDArray[np.uint8],
    start: int,
    stop: int,
) -> None:
    """Map the flat elements ``[start, stop)`` of the residuals ``values`` to LUT indices in
    ``out`` (same size, ``uint8``, both C-contiguous). Levels are residuals of the same offset
    (Python floats): finite v -> 1 + round(clip((v - lo) * (254 / (hi - lo)), 0, 254)) with the
    scale computed in Python and the arithmetic in the values' own float type; ``lo == hi`` maps
    every finite value to 128; NaN and ±Inf to :data:`NAN_INDEX`. Runs under
    ``np.errstate(over="ignore", invalid="ignore")``: an overflow clips to an end, so nothing
    warns. Call it on at most :data:`MAP_SLICE_PIXELS` elements per UI turn (rule 50)."""
    given: tuple[object, object] = (values, out)
    if not all(isinstance(a, np.ndarray) for a in given):
        raise TypeError("values and out must be NumPy arrays")
    if values.dtype.kind != "f":
        raise TypeError(f"values must hold floats, not {values.dtype}")
    if out.dtype != np.uint8:
        raise TypeError(f"out must hold uint8, not {out.dtype}")
    if values.size != out.size:
        raise ValueError(f"values ({values.size}) and out ({out.size}) differ in size")
    if not (values.flags.c_contiguous and out.flags.c_contiguous):
        raise ValueError("values and out must be C-contiguous")
    if not out.flags.writeable:
        raise ValueError("out is read-only")
    start = _count("start", start)
    stop = _count("stop", stop)
    if not start <= stop <= values.size:
        raise ValueError(f"[{start}, {stop}) is not a slice of {values.size} elements")
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"levels must be finite, got {lo}, {hi}")
    if hi < lo:
        raise ValueError(f"the high level {hi} is below the low level {lo}")
    if start == stop:
        return
    v = values.reshape(-1)[start:stop]
    o = out.reshape(-1)[start:stop]
    scale = _map_scale(lo, hi)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        bad = ~np.isfinite(v)
        if scale is None:  # lo == hi (or too close for any scale): the middle colour
            o[...] = _MID_INDEX
            if bad.any():
                np.copyto(o, np.uint8(NAN_INDEX), where=bad)
            return
        if v.dtype.itemsize < 4 or (v.dtype.itemsize == 4 and not _float32_mapping(lo, hi, scale)):
            v = v.astype(np.float64)  # float16, or levels float32 cannot hold: no NaN from inf * 0
        t = v - lo
        t *= scale
        np.clip(t, 0.0, _LEVEL_STEPS, out=t)
        np.rint(t, out=t)
        t += 1.0
        np.copyto(t, 0.0, where=bad)
        o[...] = t


def _map_scale(lo: float, hi: float) -> float | None:
    """``254 / (hi - lo)`` (finite levels, ``lo <= hi``); ``None`` when ``lo == hi`` or the
    levels are too close for a finite scale. Levels near ±DBL_MAX halve both sides."""
    if hi == lo:
        return None
    span = hi - lo
    scale = _LEVEL_STEPS / (hi / 2.0 - lo / 2.0) / 2.0 if math.isinf(span) else _LEVEL_STEPS / span
    return scale if math.isfinite(scale) and scale > 0.0 else None


def _float32_mapping(lo: float, hi: float, scale: float) -> bool:
    """Whether float32 arithmetic maps with these levels without NaN: the levels and the
    scale are normal float32 values (else ``(v - lo) * scale`` could be ``inf * 0``)."""
    return max(abs(lo), abs(hi)) <= FLOAT32_MAX and _FLOAT32_TINY <= scale <= FLOAT32_MAX


def rgb_block_means(block: NDArray[np.uint8], kr: int, kc: int) -> NDArray[np.uint8]:
    """``uint8`` means (rounded half up) of the ``kr × kc`` blocks of an ``(h, w, channels)``
    ``uint8`` image, the last block row and column partial: ``(ceil(h / kr), ceil(w / kc),
    channels)``. ``kr = kc = 1`` copies. For tests and 1:1 copies."""
    if not isinstance(block, np.ndarray):
        raise TypeError(f"block must be a NumPy array, not {type(block).__name__}")
    if block.ndim != 3:
        raise ValueError(f"an RGB block must have shape (h, w, channels), not {block.shape}")
    if block.dtype != np.uint8:
        raise TypeError(f"RGB blocks must hold uint8, not {block.dtype}")
    kr = _count("kr", kr, minimum=1)
    kc = _count("kc", kc, minimum=1)
    if kr == 1 and kc == 1:
        return np.array(block, dtype=np.uint8, order="C", copy=True)
    h, w = int(block.shape[0]), int(block.shape[1])
    out_rows, out_cols = _ceil_div(h, kr), _ceil_div(w, kc)
    if h == 0 or w == 0:
        return np.zeros((out_rows, out_cols, int(block.shape[2])), dtype=np.uint8)
    idx_r = np.arange(0, h, kr, dtype=np.intp)
    idx_c = np.arange(0, w, kc, dtype=np.intp)
    sums = _reduce2(block, idx_r, idx_c, (kr, kc), np.int64)
    counts = np.outer(_block_sizes(h, kr, out_rows), _block_sizes(w, kc, out_cols))[:, :, None]
    return ((2 * sums + counts) // (2 * counts)).astype(np.uint8)

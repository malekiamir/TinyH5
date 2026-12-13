"""Image overviews and detail regions, built band by band on a ``Slicer`` (Qt-free; Milestone
5a contract 4.2.2, 3.3, 3.4).

Two kinds of resumable work, each a plain state object advanced one bounded step at a time by
its caller (rule 55, M4 rule 32): the I/O thread returns ``Continue`` between steps
(``image_jobs``), the worker interleaves the steps with its other jobs.

* **Overviews** (:func:`plan_overview`, :func:`overview_step`, :func:`overview_part`,
  :func:`overview_done`, :func:`close_overview`): the block means of one plane at the overview
  factors ``(fr, fc)``, with the plane's exact statistics.
* **Regions** (:func:`plan_region`, :func:`region_step`, :func:`region_part`,
  :func:`region_result`, :func:`close_region`): the block means (``kr = kc = 1``: the stored
  values) of a box of data rows and columns at the factors ``(kr, kc)``. The I/O route keeps
  every finished row in the result array (``keep_rows=True``); the worker route hands them out
  band by band through :func:`region_part` and never holds a whole region.

**Bands** (3.3). The box's data rows are cut into bands of ``imaging.band_rows(k, tile_rows,
window_rows)`` rows: the least common multiple of the row factor and the chunk extent along the
rows, so a band finalizes whole output rows and decodes each of its chunks once; unchunked data
in windows of :data:`IMAGE_STEP_BYTES` rounded up to the factor (and down to what the band
accumulator holds). One band accumulator holds at most :data:`IMAGE_ACC_MAX_PIXELS` output
pixels: a wider band is processed in column **groups** whose bounds are multiples of both the
column factor and the chunk extent along the columns (unchunked: of the factor), each group
finalizing its output pixels on its own. When even one such minimal group is larger than the cap
(odd chunk extents: a 999 × 1001 chunk with a power-of-two factor), the group bounds are
multiples of the factor only and a tile straddling a bound is read once per group it overlaps;
the same fallback cuts the rows when one output row of the minimal band is already too large.
Re-decodes are counted in the state's ``decode_bytes``. More than :data:`MAX_BANDS` bands are
merged (whole multiples of the band height), so planning and the spread order stay a few ms.

**Unwritten tiles are never read** (rule 51). With the plane's written tiles listed
(:class:`~tinyh5.core.slicer.PlaneTiles`), bands without a written tile are finished in the plan
by arithmetic (fill-value pixels, or NaN when the fill is not finite); within a band only the
written tiles are read, and the band accumulator counts every other pixel as the fill. Overview
bands are built in ``plot_scan.spread_order`` (0, last, 1/2, 1/4, 3/4, …), regions top to bottom.

**Steps.** One step reads one item: one tile, a run of adjacent written tiles under
:data:`IMAGE_SMALL_TILE` batched up to :data:`IMAGE_STEP_BYTES` decoded, or one window of at
most :data:`IMAGE_STEP_BYTES` of unchunked (or virtual) data. Larger chunks are read one per step
(``ReadRequest.target_block_bytes`` is ``max(chunk_bytes, IMAGE_STEP_BYTES)``). ``check()`` runs
before every read. Values go through ``plot_axes.numeric_block`` (bool, enum, bitfield as
numbers; complex by part) in slices of at most :data:`IMAGE_COMPUTE_SLICE` elements, which also
bounds every NumPy call on the I/O thread; RGB and RGBA pixels stay ``uint8`` per channel.

**Offsets** (3.3, review M2). Gray and stack layers hold ``float32`` residuals ``mean - offset``.
The offset is 0 when ``imaging.exact_in_float32`` holds for the aggregation dtype (and for RGB);
otherwise it is the fill value when the box holds fill pixels and the fill is finite, else the
first finite stored value read. It is kept for the whole build or region: parts are held back
until it is known (until then every finished row is NaN), and a box without any finite value
gets offset 0 when it finishes.

**Memory** (3.8). The plan reserves in ``read_scratch`` (borrowing) the largest band
accumulator (``BlockAccumulator.nbytes``; 4 B per pixel for the 1:1 copy), the output of a band
of several groups, and for the I/O route the region result; a refusal is a
:class:`~tinyh5.core.errors.BudgetExceededError` with ``required_raise`` (the raise that lets it
through). Finished rows waiting for their part are accounted as they are made and returned when
handed out. The Slicer reserves each read itself. A step that raises
``BudgetExceededError`` changed nothing it cannot repeat, so the worker may make room and call
it again.

States hold plain values, arrays and one lease only (M4 rule 42): no generator, h5py object or
reference cycle, so a dropped state is freed by reference counting and its lease returned.

Thread: the I/O thread and the worker, one thread per state.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from tinyh5.core import stats as st
from tinyh5.core.budget import READ_SCRATCH, BudgetLease, MemoryBudget
from tinyh5.core.decimate import Selector
from tinyh5.core.errors import BudgetExceededError, FileChangedError, SelectionError
from tinyh5.core.filehandle import FileHandle
from tinyh5.core.imaging import (
    FLOAT32_MAX,
    BlockAccumulator,
    band_rows,
    exact_in_float32,
    reduced_shape,
)
from tinyh5.core.nodeinfo import Layout, NodeInfo
from tinyh5.core.slicer import PlaneTiles, ReadRequest, Slicer
from tinyh5.core.util import MiB, ceil_div, fmt_bytes
from tinyh5.services.colspec import ColumnSpec
from tinyh5.services.image_types import (
    ImageShape,
    OverviewDone,
    OverviewPart,
    OverviewSpec,
    RegionPart,
    RegionRequest,
    RegionResult,
)
from tinyh5.services.plot_axes import agg_dtype_for, numeric_block
from tinyh5.services.plot_scan import spread_order

__all__ = [
    "IMAGE_ACC_MAX_PIXELS",
    "IMAGE_COMPUTE_SLICE",
    "IMAGE_SMALL_TILE",
    "IMAGE_STEP_BYTES",
    "MAX_BANDS",
    "PART_PENDING_BYTES",
    "OverviewState",
    "RegionState",
    "close_overview",
    "close_region",
    "decode_estimate",
    "overview_done",
    "overview_part",
    "overview_step",
    "plan_overview",
    "plan_region",
    "region_part",
    "region_result",
    "region_step",
]

#: Decoded bytes per step (one chunk when larger) [IM3].
IMAGE_STEP_BYTES: Final = 8 * MiB
#: Tiles below this are batched up to :data:`IMAGE_STEP_BYTES`.
IMAGE_SMALL_TILE: Final = 1 * MiB
#: Elements per NumPy reduction call.
IMAGE_COMPUTE_SLICE: Final = 1 << 20
#: Output pixels of one band accumulator (3.3).
IMAGE_ACC_MAX_PIXELS: Final = 1 << 19
#: Bands of one plan at most: more are merged, so ``spread_order`` takes about 3 ms.
MAX_BANDS: Final = 4096
#: Finished overview rows waiting for a part make the part due at this size whatever the
#: cadence, so the worker never holds much more than a band of them.
PART_PENDING_BYTES: Final = 2 * MiB

#: Accumulator bytes per output pixel: float64 sums and int64 counts (24 with a separate fill
#: count over blocks of 2**31 pixels or more, ``BlockAccumulator.nbytes``).
_ACC_PIXEL_BYTES: Final = 16
_ACC_PIXEL_BYTES_WIDE: Final = 24
_WIDE_BLOCK: Final = 1 << 31
_INT64_MIN: Final = -(1 << 63)
_INT64_END: Final = 1 << 63
_UINT64_MOD: Final = 1 << 64

type _Route = Literal["io", "worker"]
type Array = NDArray[Any]


# ------------------------------------------------------------------------------ budget
def _reserve(budget: MemoryBudget, nbytes: int, allowance: int, what: str) -> BudgetLease:
    """``nbytes`` in ``read_scratch``, borrowing; beyond the free budget only within an
    approved temporary raise. A refusal is a :class:`BudgetExceededError` whose
    ``required_raise`` is the raise that lets it through."""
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


def _grow(lease: BudgetLease, budget: MemoryBudget, nbytes: int, allowance: int, what: str) -> None:
    """Add ``nbytes`` to ``lease`` as :func:`_reserve` would reserve them; a refusal raises
    :class:`BudgetExceededError` (with ``required_raise``) and changes nothing."""
    if nbytes <= 0 or lease.grow(nbytes, borrow=True):
        return
    available = budget.available(READ_SCRATCH, borrow=True)
    if allowance > 0 and nbytes <= available + allowance and lease.grow(nbytes, force=True):
        return
    error = BudgetExceededError(nbytes, available, account=READ_SCRATCH)
    error.required_raise = max(1, nbytes - available)
    error.detail = f"{what}: {fmt_bytes(nbytes)}"
    raise error


def _drop(lease: BudgetLease, nbytes: int) -> None:
    """Return ``nbytes`` of ``lease`` to the budget."""
    if nbytes > 0:
        lease.shrink(max(0, lease.nbytes - nbytes))


# ------------------------------------------------------------------------------ geometry
@dataclass(frozen=True, slots=True)
class _Cut:
    """Cuts of the extent ``[lo, hi)`` at the positions ``p ≡ phase (mod size)``; ``size`` 0:
    one piece. Piece ``j`` is the ``j``-th interval between consecutive cuts, clipped."""

    lo: int
    hi: int
    size: int
    phase: int

    def _idx(self, p: int) -> int:
        return (p - self.phase) // self.size

    @property
    def count(self) -> int:
        if self.hi <= self.lo:
            return 0
        if self.size == 0:
            return 1
        return self._idx(self.hi - 1) - self._idx(self.lo) + 1

    def index(self, p: int) -> int:
        """The piece holding position ``p`` (``lo <= p < hi``)."""
        return 0 if self.size == 0 else self._idx(p) - self._idx(self.lo)

    def indices(self, p: NDArray[np.int64]) -> NDArray[np.int64]:
        if self.size == 0:
            return np.zeros(p.shape, dtype=np.int64)
        out: NDArray[np.int64] = (p - self.phase) // self.size - self._idx(self.lo)
        return out

    def piece(self, j: int) -> tuple[int, int]:
        if self.size == 0:
            return self.lo, self.hi
        base = self._idx(self.lo) + j
        return max(self.lo, self.phase + base * self.size), min(
            self.hi, self.phase + (base + 1) * self.size
        )

    def tile_overlaps(self, tile: int) -> int:
        """Σ over the pieces of the tiles of extent ``tile`` each one overlaps: the tiles of the
        extent plus one for every cut strictly inside it that is not a tile boundary."""
        if self.hi <= self.lo:
            return 0
        base = ceil_div(self.hi, tile) - self.lo // tile
        if self.size == 0:
            return base
        cuts = _count_in(self.lo, self.hi, self.phase % self.size, self.size)
        g = math.gcd(self.size, tile)
        on_tiles = 0
        if self.phase % g == 0:
            m = tile // g
            if m == 1:
                x0 = self.phase % self.size
            else:
                j0 = (-(self.phase // g) * pow((self.size // g) % m, -1, m)) % m
                x0 = self.phase + self.size * j0
            on_tiles = _count_in(self.lo, self.hi, x0, self.size * m)
        return base + cuts - on_tiles


def _count_in(lo: int, hi: int, x0: int, period: int) -> int:
    """Positions ``p`` with ``lo < p < hi`` and ``p ≡ x0 (mod period)``."""
    return max(0, (hi - 1 - x0) // period - (lo - x0) // period)


def _phase(lo: int, k: int, size: int, aligned: bool) -> int:
    """Cut positions: absolute multiples of ``size`` when the box starts on a block boundary of
    ``k`` and the tiles align (``aligned``), else measured from the box's start."""
    if size == 0:
        return 0
    if aligned and lo % k == 0:
        return 0
    return lo % size


@dataclass(frozen=True, slots=True, eq=False)
class _Plane:
    """One plane of a dataset as the reads see it: its dimensions, the index of every other
    dimension, the tile grid (``tile_rows`` 0: windows) and what unwritten tiles hold."""

    path: str
    ndim: int
    row_dim: int
    col_dim: int
    channel_dim: int | None
    index: tuple[int, ...]
    rows: int
    cols: int
    channels: int
    item_bytes: int  # decoded bytes of one pixel, all channels
    tile_rows: int  # 0: unchunked, virtual or unknown (windows)
    tile_cols: int
    chunk_bytes: int  # decoded bytes of one tile (every channel chunk)
    written: NDArray[np.int64] | None  # listed written tiles; None: every tile is written
    fill: object  # NumPy scalar of the read dtype, or None
    fill_only: bool  # unallocated storage: every pixel is the fill
    perm: tuple[int, ...]  # read output axes -> (row, col[, channel])

    def selection(self, r0: int, r1: int, c0: int, c1: int) -> tuple[int | slice, ...]:
        sel: list[int | slice] = []
        for d in range(self.ndim):
            if d == self.row_dim:
                sel.append(slice(r0, r1))
            elif d == self.col_dim:
                sel.append(slice(c0, c1))
            elif d == self.channel_dim:
                sel.append(slice(None))
            else:
                sel.append(self.index[d])
        return tuple(sel)

    def orient(self, values: Array) -> Array:
        """A read's output as ``(rows, cols[, channels])`` (a view)."""
        if self.perm == tuple(range(len(self.perm))):
            return values
        out: Array = np.transpose(values, self.perm)
        return out

    def written_in(self, r0: int, r1: int, c0: int, c1: int) -> NDArray[np.int64]:
        """The listed tiles overlapping the box, sorted by tile row then column."""
        written = self.written
        if written is None or r1 <= r0 or c1 <= c0:
            return np.zeros((0, 2), dtype=np.int64)
        tr0, tr1 = r0 // self.tile_rows, ceil_div(r1, self.tile_rows)
        tc0, tc1 = c0 // self.tile_cols, ceil_div(c1, self.tile_cols)
        i0 = int(np.searchsorted(written[:, 0], tr0, side="left"))
        i1 = int(np.searchsorted(written[:, 0], tr1, side="left"))
        rows = written[i0:i1]
        cols = rows[:, 1]
        inside: NDArray[np.int64] = rows[(cols >= tc0) & (cols < tc1)]
        return inside


def _norm_index(info: NodeInfo, shape: ImageShape, index: tuple[int, ...]) -> tuple[int, ...]:
    dims = info.shape
    if dims is None or len(dims) < 2:
        raise SelectionError(f"'{info.path}' has no plane of two dimensions")
    if len(index) != len(dims):
        raise SelectionError(
            f"'{info.path}' has {len(dims)} dimensions; the image gives an index of {len(index)}"
        )
    used = [shape.row_dim, shape.col_dim]
    if shape.channel_dim is not None:
        used.append(shape.channel_dim)
    if max(used + list(shape.slider_dims)) >= len(dims):
        raise SelectionError(f"the image's dimensions do not fit '{info.path}'")
    out: list[int] = []
    for d, (i, extent) in enumerate(zip(index, dims, strict=True)):
        if d in used:
            out.append(0)
            continue
        j = i + extent if i < 0 else i
        if not 0 <= j < extent:
            raise SelectionError(f"index {i:,} is beyond dimension {d} of '{info.path}'")
        out.append(j)
    return tuple(out)


def _plane_of(
    info: NodeInfo, shape: ImageShape, index: tuple[int, ...], tiles: PlaneTiles | None
) -> _Plane:
    full = _norm_index(info, shape, index)
    dims = info.shape
    if dims is None:  # _norm_index refused it; for the type checker
        raise SelectionError(f"'{info.path}' has a null dataspace")
    rd, cd, ch = shape.row_dim, shape.col_dim, shape.channel_dim
    rows, cols = int(dims[rd]), int(dims[cd])
    channels = int(dims[ch]) if ch is not None else 0
    item = max(1, info.itemsize) * max(1, channels)
    out_dims = sorted([rd, cd, *([] if ch is None else [ch])])
    perm = (out_dims.index(rd), out_dims.index(cd), *([] if ch is None else [out_dims.index(ch)]))
    tile_rows = tile_cols = chunk_bytes = 0
    written: NDArray[np.int64] | None = None
    fill: object = None
    fill_only = False
    if tiles is not None:
        if (tiles.rows, tiles.cols) != (rows, cols):
            raise ValueError(
                f"the plane tiles describe {tiles.rows:,} × {tiles.cols:,} pixels, the plane has "
                f"{rows:,} × {cols:,}"
            )
        fill = tiles.fill
        if tiles.tile_rows > 0:
            tile_rows, tile_cols, chunk_bytes = tiles.tile_rows, tiles.tile_cols, tiles.chunk_bytes
            written = tiles.written
        elif not tiles.allocated:
            fill_only = fill is not None
    elif info.layout is Layout.CHUNKED and info.chunks is not None and not info.is_virtual:
        chunks = info.chunks
        if len(chunks) == len(dims):
            tile_rows, tile_cols = int(chunks[rd]), int(chunks[cd])
            per_tile = ceil_div(channels, int(chunks[ch])) if ch is not None and channels else 1
            chunk_bytes = (info.chunk_bytes or 0) * per_tile
    return _Plane(
        info.path, len(dims), rd, cd, ch, full, rows, cols, channels, item, tile_rows, tile_cols,
        chunk_bytes, written, fill, fill_only, perm,
    )  # fmt: skip


def decode_estimate(  # noqa: PLR0917  (the signature of contract 4.2.2)
    tiles: PlaneTiles | None,
    info: NodeInfo,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    *,
    image: ImageShape | None = None,
) -> int:
    """Decoded bytes a read of the box ``[r0, r1) × [c0, c1)`` of a plane costs: the written
    tiles overlapping it × the chunk bytes (``PlaneTiles.decode_bytes``), or the box's bytes
    unchunked. Without a tile record every tile counts as written: the box's chunks × the chunk
    bytes when ``image`` names the plane's dimensions of chunked data, else the box's bytes.
    Re-decodes of the straddling fallback are counted by the plans (``decode_bytes`` of a
    state), not here. ``image`` is an addition to 4.2.2's signature."""
    if tiles is not None:
        return tiles.decode_bytes(r0, r1, c0, c1)
    dims = info.shape
    if not dims:
        return 0
    item = max(1, info.itemsize)
    if image is None or max(image.row_dim, image.col_dim) >= len(dims):
        rows_n, cols_n = (dims[0], dims[1]) if len(dims) >= 2 else (dims[0], 1)
        lo_r, hi_r = max(0, r0), min(r1, rows_n)
        lo_c, hi_c = max(0, c0), min(c1, cols_n)
        return max(0, hi_r - lo_r) * max(0, hi_c - lo_c) * item
    rd, cd, ch = image.row_dim, image.col_dim, image.channel_dim
    channels = int(dims[ch]) if ch is not None and ch < len(dims) else 0
    lo_r, hi_r = max(0, r0), min(r1, int(dims[rd]))
    lo_c, hi_c = max(0, c0), min(c1, int(dims[cd]))
    if hi_r <= lo_r or hi_c <= lo_c:
        return 0
    chunks = info.chunks
    if info.layout is Layout.CHUNKED and chunks is not None and len(chunks) == len(dims):
        tr, tc = int(chunks[rd]), int(chunks[cd])
        n = (ceil_div(hi_r, tr) - lo_r // tr) * (ceil_div(hi_c, tc) - lo_c // tc)
        per_tile = ceil_div(channels, int(chunks[ch])) if ch is not None and channels else 1
        return n * (info.chunk_bytes or 0) * per_tile
    return (hi_r - lo_r) * (hi_c - lo_c) * item * max(1, channels)


# ------------------------------------------------------------------------------ values
def _fill_agg(
    fill: object, column: ColumnSpec | None, part: Selector, rgb: bool
) -> np.generic | None:
    """What unwritten pixels hold, as an aggregation value (``numeric_block``; RGB: the uint8
    value of every channel); ``None`` when undefined or not convertible."""
    if fill is None:
        return None
    try:
        if rgb:
            value = int(np.asarray(fill).reshape(-1)[0])
            if not 0 <= value <= 255:
                return None
            return np.uint8(value)
        if column is None:
            return None
        agg = numeric_block(np.asarray(fill).reshape(1), column, part)
        out: np.generic = agg.reshape(-1)[0]
    except (ValueError, TypeError, IndexError, OverflowError, KeyError):
        return None
    return out


def _finite_number(value: int | float | None) -> bool:
    return value is not None and (isinstance(value, int) or math.isfinite(value))


def _residual_const(value: int | float | None, offset: int | float) -> float:
    """A constant's float32-ready residual: NaN for no value or a non-finite one, else
    ``value - offset`` (exact for two ints) clipped to ±FLOAT32_MAX."""
    if value is None or not _finite_number(value):
        return math.nan
    if isinstance(value, int) and isinstance(offset, int):
        diff: float = float(value - offset) if abs(value - offset) < 1 << 1000 else math.inf
    else:
        try:
            diff = float(value) - float(offset)
        except OverflowError:
            diff = math.inf if value > offset else -math.inf
    if not math.isfinite(diff):
        diff = math.copysign(FLOAT32_MAX, diff) if not math.isnan(diff) else 0.0
    return max(-FLOAT32_MAX, min(FLOAT32_MAX, diff))


def _first_finite(values: Array) -> int | float | None:
    """The first finite element of ``values`` (C order) as a Python number; ``None`` when there
    is none. Integer and bool kinds are always finite."""
    if values.size == 0:
        return None
    flat = values.reshape(-1)
    if values.dtype.kind != "f":
        first: int = int(flat[0])
        return first
    found = np.isfinite(flat)
    if not found.any():
        return None
    return float(flat[int(found.argmax())])


def _int_exact(offset: int | float) -> int | None:
    if isinstance(offset, int):
        return offset
    if math.isfinite(offset) and float(offset).is_integer():
        return int(offset)
    return None


def _wrap64(value: int) -> int:
    return ((value - _INT64_MIN) % _UINT64_MOD) + _INT64_MIN


def _residuals(values: Array, offset: int | float, *, keep_inf: bool) -> NDArray[np.float32]:
    """``values - offset`` as float32 residuals of a 1:1 copy: exact in int64 for integers whose
    residuals fit (modular arithmetic in the block's own 64-bit kind), else float64; finite
    residuals clipped to ±FLOAT32_MAX; NaN stays NaN, ±Inf stays ±Inf with ``keep_inf`` (the
    stored values) and becomes NaN otherwise (an overview's mean of no finite pixel)."""
    kind = values.dtype.kind
    if kind in "biu":
        if not offset and (kind == "b" or values.dtype.itemsize <= 2):
            return values.astype(np.float32)
        exact = _int_exact(offset)
        lo, hi = int(values.min()), int(values.max())
        if exact is not None and lo - exact >= _INT64_MIN and hi - exact < _INT64_END:
            if kind == "u" and values.dtype.itemsize == 8:
                u = values.astype(np.uint64)
                u -= np.uint64(exact % _UINT64_MOD)
                resid = u.view(np.int64)
            else:
                resid = values.astype(np.int64)
                if exact:
                    resid -= np.int64(_wrap64(exact))
            return resid.astype(np.float32)
        wide = values.astype(np.float64)
        wide -= float(offset)
        return wide.astype(np.float32)
    x = values.astype(np.float64)
    bad = ~np.isfinite(x)
    with np.errstate(over="ignore", invalid="ignore"):
        if offset:
            x -= float(offset)
        np.clip(x, -FLOAT32_MAX, FLOAT32_MAX, out=x, where=~bad)
    if bad.any() and not keep_inf:
        x[bad] = np.nan
    return x.astype(np.float32)


class _CopyAcc:
    """The 1:1 'accumulator' (``kr = kc = 1``): residuals copied into an output array (a view of
    a region's result, or its own), pixels without a window holding the fill's residual. The
    offset follows :class:`~tinyh5.core.imaging.BlockAccumulator`'s rule."""

    __slots__ = ("_channels", "_keep_inf", "_offset", "_out", "_row0")

    def __init__(
        self,
        row0: int,
        rows: int,
        cols: int,
        *,
        fill: int | float | None,
        offset: int | float | None,
        channels: int,
        keep_inf: bool,
        out: Array | None = None,
    ) -> None:
        self._row0 = row0
        self._channels = channels
        self._keep_inf = keep_inf
        if channels:
            self._offset: int | float | None = 0
            init: int | float = int(fill) if fill is not None else 0
            dtype: Any = np.uint8
            shape: tuple[int, ...] = (rows, cols, channels)
        else:
            if offset is None and _finite_number(fill):
                offset = fill
            self._offset = offset
            if fill is not None and isinstance(fill, float) and math.isinf(fill) and keep_inf:
                init = fill
            else:
                init = _residual_const(fill, 0 if offset is None else offset)
            dtype = np.float32
            shape = (rows, cols)
        if out is None:
            self._out: Array = np.full(shape, init, dtype=dtype)
        else:
            if out.shape != shape or out.dtype != dtype:
                raise ValueError(f"a 1:1 band of {shape} cannot use {out.shape} {out.dtype}")
            out[...] = init
            self._out = out

    @property
    def offset(self) -> int | float | None:
        return self._offset

    @property
    def nbytes(self) -> int:
        return int(self._out.nbytes)

    def add(self, block: Array, r0: int, c0: int, *, slice_elems: int | None = None) -> None:
        del slice_elems  # the caller already slices
        h, w = int(block.shape[0]), int(block.shape[1])
        if h == 0 or w == 0:
            return
        r = r0 - self._row0
        target = self._out[r : r + h, c0 : c0 + w]
        if self._channels:
            target[...] = block
            return
        if self._offset is None:
            self._offset = _first_finite(block)
        target[...] = _residuals(block, self._offset or 0, keep_inf=self._keep_inf)

    def finish(self) -> Array:
        return self._out


type _Acc = BlockAccumulator | _CopyAcc


# ------------------------------------------------------------------------------ pieces
@dataclass(slots=True, eq=False)
class _Piece:
    """Finished output rows not yet handed out: ``values``, or ``rows`` rows of ``const``."""

    row0: int
    rows: int
    values: Array | None
    const: float | int
    seq: int  # the order the pieces were finished in


@dataclass(slots=True, eq=False)
class _BandWork:
    """The band in progress: its rows, its output (several groups) and the current group."""

    j: int  # band piece index
    a: int
    b: int  # data rows [a, b)
    out_row0: int
    out_rows: int
    out: Array | None  # the band's output when it has several groups
    ng: int  # groups of the band
    g: int = 0  # current group
    acc: _Acc | None = None
    ga: int = 0
    gb: int = 0  # current group's data columns
    has_fill: bool = False  # the group holds fill pixels
    items: NDArray[np.int64] | None = None  # listed tiles: (n, 3) tile row, tile col range
    n_items: int = 0
    cursor: int = 0
    # unlisted tiles: tile rows [tra, trb), tile cols [tca, tcb), per tiles an item
    tra: int = 0
    tca: int = 0
    tcb: int = 0
    per: int = 1
    # windows: rows and columns per window
    wr: int = 1
    wc: int = 1
    ncw: int = 1


@dataclass(slots=True, eq=False)
class _Build:
    """One overview or region in progress (opaque): geometry, the work order, the band in
    progress, finished pieces, statistics and one lease (rule 42)."""

    plane: _Plane
    column: ColumnSpec | None
    part: Selector
    kr: int
    kc: int
    r0: int
    r1: int
    c0: int
    c1: int
    out_cols: int
    bands: _Cut
    groups: _Cut
    order: list[int]
    fill_value: int | float | None  # aggregation fill as a Python number (None: undefined)
    fill_np: np.generic | None
    offset: int | float | None
    copy: bool
    keep_inf: bool
    use_cache: bool
    allowance: int
    budget: MemoryBudget
    lease: BudgetLease
    acc_bytes: int  # one group's accumulator, reserved while one exists (and by the plan)
    band_bytes: int  # one band's output when it has several groups
    acc_held: bool  # acc_bytes are in the lease
    band_held: bool  # band_bytes are in the lease
    result: Array | None  # keep_rows: every output row
    moments: st.Moments | None
    rgb: bool
    decode_bytes: int
    started: float
    pos: int = 0  # next index into order
    band: _BandWork | None = None
    pieces: list[_Piece] = field(default_factory=list)
    pending_bytes: int = 0
    next_seq: int = 0  # the seq of the next piece
    rows_finished: int = 0  # data rows of finished bands (fill-only ones included)
    pixels_seen: int = 0  # RGB statistics: pixels read or filled
    pixels_total: int = 0
    reads: int = 0
    steps: int = 0
    read_decoded: int = 0  # estimated decode of the reads made
    max_read_decode: int = 0
    max_acc_pixels: int = 0
    finished: bool = False
    closed: bool = False


def _acc_pixel_bytes(build_rgb: bool, channels: int, copy: bool, wide_fill: bool) -> int:
    if copy:
        return max(1, channels) if build_rgb else 4
    if build_rgb:
        return _ACC_PIXEL_BYTES * channels
    return _ACC_PIXEL_BYTES_WIDE if wide_fill else _ACC_PIXEL_BYTES


def _plan(
    slicer: Slicer,
    handle: FileHandle,
    *,
    path: str,
    shape: ImageShape,
    index: tuple[int, ...],
    part: Selector,
    column: ColumnSpec | None,
    tiles: PlaneTiles | None,
    box: tuple[int, int, int, int],
    factors: tuple[int, int],
    offset: int | float | None,
    keep_inf: bool,
    use_cache: bool,
    allowance: int,
    keep_rows: bool,
    spread: bool,
    stats: bool,
) -> _Build:
    info = slicer.info(handle, path)
    if not info.is_dataset or info.dtype_info is None:
        raise SelectionError(f"'{info.path}' is not a dataset")
    plane = _plane_of(info, shape, index, tiles)
    rgb = plane.channels > 0
    if rgb and (plane.channels not in (3, 4) or info.itemsize != 1):
        raise SelectionError(f"'{info.path}' is not an RGB or RGBA image of uint8 pixels")
    if not rgb and column is None:
        raise ValueError("a gray or stack image needs its column spec")
    kr, kc = factors
    if kr < 1 or kc < 1:
        raise ValueError(f"factors must be at least 1, not {factors}")
    r0, r1, c0, c1 = box
    r1 = max(0, min(r1, plane.rows))
    c1 = max(0, min(c1, plane.cols))
    r0 = max(0, min(r0, r1))
    c0 = max(0, min(c0, c1))
    exact = rgb or (column is not None and exact_in_float32(agg_dtype_for(column, part)))
    fill_np = _fill_agg(plane.fill, column, part, rgb)
    raw_fill: object = None if fill_np is None else fill_np.item()
    fill_value: int | float | None = None
    if isinstance(raw_fill, (bool, int)):
        fill_value = int(raw_fill)
    elif isinstance(raw_fill, float):
        fill_value = raw_fill
    else:
        fill_np = None  # not a real number (cannot happen for numeric_block's values)
    written = plane.written
    if written is not None and fill_np is None:
        written = None  # unwritten tiles hold nothing usable: read every tile (HDF5's fill)
    fill_only = plane.fill_only and fill_np is not None
    tiled = plane.tile_rows > 0
    copy = kr == 1 and kc == 1
    out_rows_total, out_cols = reduced_shape(r1 - r0, c1 - c0, kr, kc)
    rows_n, cols_n = r1 - r0, c1 - c0

    # ---- the written tiles in the box, the fill pixels and the offset
    listed: NDArray[np.int64] | None = None
    if fill_only:
        fill_px = rows_n * cols_n
    elif tiled and written is not None and rows_n and cols_n:
        listed = plane.written_in(r0, r1, c0, c1)
        tr, tc = listed[:, 0], listed[:, 1]
        heights = np.minimum((tr + 1) * plane.tile_rows, r1) - np.maximum(tr * plane.tile_rows, r0)
        widths = np.minimum((tc + 1) * plane.tile_cols, c1) - np.maximum(tc * plane.tile_cols, c0)
        written_px = int(np.sum(heights * widths)) if listed.shape[0] else 0
        fill_px = rows_n * cols_n - written_px
    else:
        fill_px = 0
    if exact:
        offset = 0
    elif offset is None and fill_px > 0 and _finite_number(fill_value):
        offset = fill_value

    # ---- the accumulator's size: 8 MiB of BlockAccumulator (IMAGE_ACC_MAX_PIXELS gray pixels)
    wide_fill = (
        not rgb
        and _finite_number(fill_value)
        and offset is not None
        and _residual_const(fill_value, offset) != 0.0
        and min(kr, rows_n) * min(kc, cols_n) >= _WIDE_BLOCK
    )
    px_bytes = _acc_pixel_bytes(rgb, plane.channels, copy, wide_fill)
    if copy and keep_rows:
        cap = max(1, out_rows_total * out_cols)  # the 1:1 copy writes into the result itself
    else:
        cap = max(1, IMAGE_ACC_MAX_PIXELS * _ACC_PIXEL_BYTES // px_bytes)

    # ---- bands
    if tiled:
        base = band_rows(kr, plane.tile_rows, 1)
        if base // kr > cap:  # one output row of the band per column is already too many
            base, aligned_r = kr * cap, False
        else:
            aligned_r = True
        min_group_out = (
            math.lcm(kc, plane.tile_cols) // kc
            if c0 % kc == 0 and math.lcm(kc, plane.tile_cols) // kc * (base // kr) <= cap
            else 1
        )
    else:
        window_rows = max(1, IMAGE_STEP_BYTES // max(1, cols_n * plane.item_bytes))
        base = band_rows(kr, 0, window_rows)
        if ceil_div(base, kr) * max(1, out_cols) > cap:
            base = kr * max(1, cap // max(1, out_cols))
        aligned_r, min_group_out = False, 1
    size = base
    n_bands = _Cut(r0, r1, size, _phase(r0, kr, size, aligned_r)).count
    if n_bands > MAX_BANDS:
        m = ceil_div(n_bands, MAX_BANDS)
        base_out = max(1, base // kr)
        m = max(1, min(m, cap // max(1, base_out * min_group_out)))
        size = base * m
    bands = _Cut(r0, r1, size, _phase(r0, kr, size, aligned_r))
    band_out = ceil_div(min(size, max(1, rows_n)), kr)

    # ---- groups (one uniform width for every band)
    if band_out * out_cols <= cap or cols_n == 0:
        groups = _Cut(c0, c1, 0, 0)
        group_out = out_cols
    elif tiled:
        unit = math.lcm(kc, plane.tile_cols)
        unit_out = unit // kc
        if c0 % kc == 0 and band_out * unit_out <= cap:
            width = unit * max(1, cap // (band_out * unit_out))
            groups = _Cut(c0, c1, width, _phase(c0, kc, width, True))
        else:
            width = kc * max(1, cap // band_out)
            groups = _Cut(c0, c1, width, _phase(c0, kc, width, False))
        group_out = min(out_cols, ceil_div(min(width, cols_n), kc))
    else:
        width = kc * max(1, cap // band_out)
        groups = _Cut(c0, c1, width, _phase(c0, kc, width, False))
        group_out = min(out_cols, ceil_div(min(width, cols_n), kc))
    multi = groups.count > 1

    # ---- the bands to read, and the decode estimate (re-decodes of straddling tiles included)
    pieces: list[_Piece] = []
    work: NDArray[np.int64]
    if fill_only or rows_n == 0 or cols_n == 0:
        work = np.zeros(0, dtype=np.int64)
        decode = 0
    elif listed is not None:
        tr, tc = listed[:, 0], listed[:, 1]
        first = bands.indices(np.maximum(tr * plane.tile_rows, r0))
        last = bands.indices(np.minimum((tr + 1) * plane.tile_rows, r1) - 1)
        if listed.shape[0] and bool(np.any(last > first)):
            spans = last - first + 1
            starts = np.repeat(first, spans)
            steps = np.arange(int(spans.sum()), dtype=np.int64) - np.repeat(
                np.cumsum(spans) - spans, spans
            )
            work = np.unique(starts + steps)
        else:
            work = np.unique(first)
        g_first = groups.indices(np.maximum(tc * plane.tile_cols, c0))
        g_last = groups.indices(np.minimum((tc + 1) * plane.tile_cols, c1) - 1)
        overlaps = (last - first + 1) * (g_last - g_first + 1)
        decode = int(np.sum(overlaps)) * plane.chunk_bytes if listed.shape[0] else 0
    elif tiled:
        work = np.arange(bands.count, dtype=np.int64)
        decode = (
            bands.tile_overlaps(plane.tile_rows)
            * groups.tile_overlaps(plane.tile_cols)
            * plane.chunk_bytes
        )
    else:
        work = np.arange(bands.count, dtype=np.int64)
        decode = rows_n * cols_n * plane.item_bytes

    # ---- reservations: the largest accumulator, a band's output, the result
    out_px_bytes = plane.channels if rgb else 4
    acc_px = band_out * group_out if work.size else 0
    acc_bytes = 0 if copy and keep_rows else acc_px * px_bytes
    band_bytes = band_out * out_cols * out_px_bytes if multi and work.size and not keep_rows else 0
    result_bytes = out_rows_total * out_cols * out_px_bytes if keep_rows else 0
    reserved = acc_bytes + band_bytes + result_bytes
    what = "image region" if keep_rows or not spread else "image overview"
    lease = _reserve(slicer.budget, reserved, allowance, f"{what} accumulator")
    try:
        result: Array | None = None
        if keep_rows:
            if rgb:
                result = np.zeros((out_rows_total, out_cols, plane.channels), dtype=np.uint8)
            else:
                result = np.full((out_rows_total, out_cols), np.nan, dtype=np.float32)
        moments: st.Moments | None = None
        if stats and not rgb:
            moments = st.Moments()
            if fill_px and fill_np is not None:
                moments.update_constant(fill_px, fill_np)
        build = _Build(
            plane=plane,
            column=column,
            part=part,
            kr=kr,
            kc=kc,
            r0=r0,
            r1=r1,
            c0=c0,
            c1=c1,
            out_cols=out_cols,
            bands=bands,
            groups=groups,
            order=[],
            fill_value=fill_value,
            fill_np=fill_np,
            offset=offset,
            copy=copy,
            keep_inf=keep_inf,
            use_cache=use_cache,
            allowance=allowance,
            budget=slicer.budget,
            lease=lease,
            acc_bytes=acc_bytes,
            band_bytes=band_bytes,
            acc_held=acc_bytes > 0,
            band_held=band_bytes > 0,
            result=result,
            moments=moments,
            rgb=rgb,
            decode_bytes=decode,
            started=time.monotonic(),
            pieces=pieces,
            pixels_seen=fill_px if rgb else 0,
            pixels_total=rows_n * cols_n,
            max_acc_pixels=0,
        )
        _fill_bands(build, work)
        n = int(work.size)
        if spread and n:
            order = spread_order(n)
            build.order = [int(work[i]) for i in order]
        else:
            build.order = [int(j) for j in work]
        if not build.order:
            _finish(build)
    except BaseException:
        lease.release()
        raise
    return build


def _fill_bands(build: _Build, work: NDArray[np.int64]) -> None:
    """Finish every band outside ``work`` by arithmetic: runs of fill-only bands become constant
    pieces (or are written into the result)."""
    total = build.bands.count
    if total == 0:
        return
    bounds = np.concatenate(([-1], work, [total]))
    for k in range(len(bounds) - 1):
        j0, j1 = int(bounds[k]) + 1, int(bounds[k + 1])
        if j1 <= j0:
            continue
        a, _ = build.bands.piece(j0)
        _, b = build.bands.piece(j1 - 1)
        _const_rows(build, a, b)
        build.rows_finished += b - a


def _const_value(build: _Build) -> float | int:
    if build.rgb:
        return int(build.fill_value) if build.fill_value is not None else 0
    if not _finite_number(build.fill_value):
        return math.nan
    return _residual_const(build.fill_value, build.offset if build.offset is not None else 0)


def _const_rows(build: _Build, a: int, b: int) -> None:
    """Data rows ``[a, b)`` (whole bands) that hold the fill everywhere."""
    out0 = (a - build.r0) // build.kr
    out1 = ceil_div(b - build.r0, build.kr)
    const = _const_value(build)
    if build.result is not None:
        build.result[out0:out1] = const
        return
    _append(build, out0, out1 - out0, None, const)


# ------------------------------------------------------------------------------ stepping
def _start_band(build: _Build, j: int) -> _BandWork:
    a, b = build.bands.piece(j)
    out_row0 = (a - build.r0) // build.kr
    out_rows = ceil_div(b - a, build.kr)
    ng = build.groups.count
    out: Array | None = None
    if build.band_bytes and not build.band_held:
        _grow(build.lease, build.budget, build.band_bytes, build.allowance, "image band")
        build.band_held = True
    if ng > 1 and build.result is None:
        if build.rgb:
            out = np.zeros((out_rows, build.out_cols, build.plane.channels), dtype=np.uint8)
        else:
            out = np.full((out_rows, build.out_cols), np.nan, dtype=np.float32)
    return _BandWork(j, a, b, out_row0, out_rows, out, ng)


def _start_group(build: _Build, band: _BandWork) -> None:
    """Plan the current group's items and make its accumulator (nothing is committed before
    both exist, so a failure here can be repeated)."""
    plane = build.plane
    ga, gb = build.groups.piece(band.g)
    a, b = band.a, band.b
    items: NDArray[np.int64] | None = None
    n_items = 0
    has_fill = False
    tra = tca = tcb = 0
    per = 1
    wr = wc = ncw = 1
    if plane.fill_only:
        has_fill = True
    elif plane.tile_rows > 0:
        if plane.chunk_bytes < IMAGE_SMALL_TILE:
            per = max(1, IMAGE_STEP_BYTES // max(1, plane.chunk_bytes))
        if plane.written is not None and build.fill_np is not None:
            tiles = plane.written_in(a, b, ga, gb)
            items = _listed_items(tiles, per)
            n_items = int(items.shape[0])
            covered = int(
                np.sum(
                    (
                        np.minimum((tiles[:, 0] + 1) * plane.tile_rows, b)
                        - np.maximum(tiles[:, 0] * plane.tile_rows, a)
                    )
                    * (
                        np.minimum((tiles[:, 1] + 1) * plane.tile_cols, gb)
                        - np.maximum(tiles[:, 1] * plane.tile_cols, ga)
                    )
                )
            )
            has_fill = covered < (b - a) * (gb - ga)
        else:
            tra, trb = a // plane.tile_rows, ceil_div(b, plane.tile_rows)
            tca, tcb = ga // plane.tile_cols, ceil_div(gb, plane.tile_cols)
            n_items = (trb - tra) * ceil_div(tcb - tca, per)
    else:
        width = gb - ga
        wc = width if width * plane.item_bytes <= IMAGE_STEP_BYTES else 0
        if wc == 0:
            wc = max(1, IMAGE_STEP_BYTES // plane.item_bytes)
        wr = max(1, min(b - a, IMAGE_STEP_BYTES // (wc * plane.item_bytes)))
        ncw = ceil_div(width, wc)
        n_items = ceil_div(b - a, wr) * ncw
    rows = b - a
    cols = gb - ga
    fill = build.fill_value if has_fill else None
    if build.acc_bytes and not build.acc_held:
        _grow(build.lease, build.budget, build.acc_bytes, build.allowance, "image accumulator")
        build.acc_held = True
    acc: _Acc
    if build.copy:
        view: Array | None = None
        if build.result is not None:
            col0 = ga - build.c0
            view = build.result[band.out_row0 : band.out_row0 + rows, col0 : col0 + cols]
        acc = _CopyAcc(
            a, rows, cols, fill=fill, offset=build.offset, channels=build.plane.channels,
            keep_inf=build.keep_inf, out=view,
        )  # fmt: skip
    else:
        acc = BlockAccumulator(
            a, rows, cols, build.kr, build.kc, fill=fill, offset=build.offset,
            channels=build.plane.channels,
        )  # fmt: skip
    if build.offset is None and acc.offset is not None:
        build.offset = acc.offset
    out_px = ceil_div(rows, build.kr) * ceil_div(cols, build.kc)
    build.max_acc_pixels = max(build.max_acc_pixels, out_px)
    band.acc = acc
    band.ga, band.gb = ga, gb
    band.has_fill = has_fill
    band.items, band.n_items, band.cursor = items, n_items, 0
    band.tra, band.tca, band.tcb, band.per = tra, tca, tcb, per
    band.wr, band.wc, band.ncw = wr, wc, ncw


def _listed_items(tiles: NDArray[np.int64], per: int) -> NDArray[np.int64]:
    """Runs of adjacent written tiles of one tile row, at most ``per`` tiles each: ``(n, 3)``
    tile row, first tile column, end tile column."""
    k = int(tiles.shape[0])
    if k == 0:
        return np.zeros((0, 3), dtype=np.int64)
    tr, tc = tiles[:, 0], tiles[:, 1]
    new_run = np.ones(k, dtype=bool)
    new_run[1:] = (tr[1:] != tr[:-1]) | (tc[1:] != tc[:-1] + 1)
    run_id = np.cumsum(new_run) - 1
    run_start = np.flatnonzero(new_run)
    pos = np.arange(k, dtype=np.int64) - run_start[run_id]
    starts = np.flatnonzero(new_run | (pos % per == 0))
    ends = np.append(starts[1:], k)
    return np.stack((tr[starts], tc[starts], tc[ends - 1] + 1), axis=1).astype(np.int64)


def _item_box(build: _Build, band: _BandWork) -> tuple[int, int, int, int, int]:
    """The current item's data box ``(r0, r1, c0, c1)`` and its decoded bytes."""
    plane = build.plane
    i = band.cursor
    if plane.tile_rows > 0:
        if band.items is not None:
            tr, t0, t1 = (int(v) for v in band.items[i])
        else:
            ppr = ceil_div(band.tcb - band.tca, band.per)
            tr = band.tra + i // ppr
            t0 = band.tca + (i % ppr) * band.per
            t1 = min(band.tcb, t0 + band.per)
        r0 = max(band.a, tr * plane.tile_rows)
        r1 = min(band.b, (tr + 1) * plane.tile_rows)
        c0 = max(band.ga, t0 * plane.tile_cols)
        c1 = min(band.gb, t1 * plane.tile_cols)
        return r0, r1, c0, c1, (t1 - t0) * plane.chunk_bytes
    rb, cb = divmod(i, band.ncw)
    r0 = band.a + rb * band.wr
    c0 = band.ga + cb * band.wc
    r1 = min(band.b, r0 + band.wr)
    c1 = min(band.gb, c0 + band.wc)
    return r0, r1, c0, c1, (r1 - r0) * (c1 - c0) * plane.item_bytes


def _feed(build: _Build, band: _BandWork, block: Array, r0: int, c0: int) -> None:
    """Add a read block (``(h, w[, channels])`` of data rows ``r0..``, columns ``c0..``) to the
    group's accumulator and the statistics, in slices of at most IMAGE_COMPUTE_SLICE
    elements."""
    acc = band.acc
    if acc is None:
        raise ValueError("no group in progress")
    h, w = int(block.shape[0]), int(block.shape[1])
    per_px = max(1, build.plane.channels)
    if w * per_px <= IMAGE_COMPUTE_SLICE:
        rows_per, cols_per = max(1, IMAGE_COMPUTE_SLICE // (w * per_px)), w
    else:
        rows_per, cols_per = 1, max(1, IMAGE_COMPUTE_SLICE // per_px)
    gc0 = c0 - band.ga
    column = build.column
    for i in range(0, h, rows_per):
        for j in range(0, w, cols_per):
            raw = block[i : i + rows_per, j : j + cols_per]
            if build.rgb:
                acc.add(raw, r0 + i, gc0 + j, slice_elems=IMAGE_COMPUTE_SLICE)
                build.pixels_seen += int(raw.shape[0]) * int(raw.shape[1])
                continue
            if column is None:
                raise ValueError("a gray or stack image needs its column spec")
            agg = numeric_block(raw, column, build.part)
            acc.add(agg, r0 + i, gc0 + j, slice_elems=IMAGE_COMPUTE_SLICE)
            if build.moments is not None:
                build.moments.update(agg)
    if build.offset is None and acc.offset is not None:
        build.offset = acc.offset


def _finish_group(build: _Build, band: _BandWork) -> None:
    """Finalize the current group's output pixels (into the band's output, the region result
    or a piece) and move to the next group (or finish the band)."""
    acc = band.acc
    if acc is None:
        raise ValueError("no group in progress")
    values = acc.finish()
    col0 = (band.ga - build.c0) // build.kc
    if build.offset is None and acc.offset is not None:
        build.offset = acc.offset
    band.acc = None
    del acc
    if build.acc_held:  # the accumulator is gone; its finished rows are accounted below
        _drop(build.lease, build.acc_bytes)
        build.acc_held = False
    if build.result is not None:
        if not build.copy:  # the 1:1 copy wrote into the result already
            build.result[
                band.out_row0 : band.out_row0 + values.shape[0], col0 : col0 + values.shape[1]
            ] = values
    elif band.out is not None:
        band.out[:, col0 : col0 + values.shape[1]] = values
    else:
        _add_piece(build, band.out_row0, values)
    band.items = None
    band.g += 1
    if band.g >= band.ng:
        if band.out is not None:
            out, band.out = band.out, None
            if build.band_held:
                _drop(build.lease, build.band_bytes)
                build.band_held = False
            _add_piece(build, band.out_row0, out)
        build.rows_finished += band.b - band.a
        build.band = None


def _append(build: _Build, row0: int, rows: int, values: Array | None, const: float | int) -> None:
    build.pieces.append(_Piece(row0, rows, values, const, build.next_seq))
    build.next_seq += 1


def _all_nan(values: Array) -> bool:
    """Whether every value is NaN, in calls of at most IMAGE_COMPUTE_SLICE elements."""
    rows = int(values.shape[0])
    per = max(1, IMAGE_COMPUTE_SLICE // max(1, int(values.size) // max(1, rows)))
    return all(bool(np.isnan(values[i : i + per]).all()) for i in range(0, rows, per))


def _add_piece(build: _Build, row0: int, values: Array) -> None:
    if not build.rgb and build.offset is None and _all_nan(values):
        # No finite value met yet: every value is NaN whatever the offset turns out to be, so
        # the rows wait as a constant (a 1:1 region's ±Inf rows wait as they are).
        _append(build, row0, int(values.shape[0]), None, math.nan)
        return
    nbytes = int(values.nbytes)
    if nbytes and not build.lease.grow(nbytes, borrow=True):
        build.lease.grow(nbytes, borrow=True, force=True)  # the rows exist: account them
    build.pending_bytes += nbytes
    _append(build, row0, int(values.shape[0]), values, 0)


def _finish(build: _Build) -> None:
    build.finished = True
    if build.offset is None:
        build.offset = 0  # no finite value at all: every residual is NaN


def _step(build: _Build, slicer: Slicer, handle: FileHandle, check: Callable[[], None]) -> bool:
    """At most one read: finish groups and bands without items on the way. ``False`` when
    everything is done."""
    if build.closed:
        raise ValueError("the image build was closed")
    if build.finished:
        return False
    build.steps += 1
    while True:
        band = build.band
        if band is None:
            if build.pos >= len(build.order):
                _finish(build)
                return False
            band = _start_band(build, build.order[build.pos])
            build.band = band
            build.pos += 1
            continue
        if band.acc is None:
            _start_group(build, band)
        if band.cursor >= band.n_items:
            _finish_group(build, band)
            continue
        _read_item(build, band, slicer, handle, check)
        if band.cursor >= band.n_items:
            _finish_group(build, band)
        if build.band is None and build.pos >= len(build.order):
            _finish(build)
            return False
        return True


def _read_item(
    build: _Build,
    band: _BandWork,
    slicer: Slicer,
    handle: FileHandle,
    check: Callable[[], None],
) -> None:
    r0, r1, c0, c1, decoded = _item_box(build, band)
    if r1 > r0 and c1 > c0:
        plane = build.plane
        check()
        request = ReadRequest(
            plane.path,
            plane.selection(r0, r1, c0, c1),
            use_cache=build.use_cache,
            target_block_bytes=max(plane.chunk_bytes, IMAGE_STEP_BYTES),
            allow_temporary_budget=build.allowance,
        )
        result = slicer.read(handle, request)
        try:
            block = plane.orient(result.array)
            if block.shape[:2] != (r1 - r0, c1 - c0):
                raise FileChangedError(
                    handle.path,
                    where=plane.path,
                    detail=f"a read of {r1 - r0} × {c1 - c0} pixels gave {block.shape}",
                )
            _feed(build, band, block, r0, c0)
        finally:
            result.release()
        build.reads += 1
        build.read_decoded += decoded
        build.max_read_decode = max(build.max_read_decode, decoded)
    band.cursor += 1


# ------------------------------------------------------------------------------ handing out
def _take_run(build: _Build, *, before: int | None = None) -> tuple[int, Array]:
    """A run of adjacent pending pieces, materialised (and its bytes returned): the one holding
    the oldest piece finished before ``before`` (a seq), else the first by row."""
    pieces = build.pieces
    pieces.sort(key=lambda p: p.row0)
    start = 0
    if before is not None:
        old = [i for i, p in enumerate(pieces) if p.seq < before]
        if old:
            start = min(old, key=lambda i: pieces[i].seq)
    lo = hi = start
    while lo > 0 and pieces[lo - 1].row0 + pieces[lo - 1].rows == pieces[lo].row0:
        lo -= 1
    while hi + 1 < len(pieces) and pieces[hi].row0 + pieces[hi].rows == pieces[hi + 1].row0:
        hi += 1
    run = pieces[lo : hi + 1]
    del pieces[lo : hi + 1]
    arrays = [_materialise(build, p) for p in run]
    values = arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=0)
    held = sum(int(p.values.nbytes) for p in run if p.values is not None)
    if held:
        build.pending_bytes -= held
        _drop(build.lease, held)
    return run[0].row0, values


def _materialise(build: _Build, piece: _Piece) -> Array:
    if piece.values is not None:
        return piece.values
    if build.rgb:
        return np.full(
            (piece.rows, build.out_cols, build.plane.channels), piece.const, dtype=np.uint8
        )
    return np.full((piece.rows, build.out_cols), piece.const, dtype=np.float32)


def _empty_rows(build: _Build) -> Array:
    if build.rgb:
        return np.zeros((0, build.out_cols, build.plane.channels), dtype=np.uint8)
    return np.zeros((0, build.out_cols), dtype=np.float32)


def _progress_rows(build: _Build) -> int:
    """Data rows done: finished bands, and the share of the band in progress."""
    band = build.band
    done = build.rows_finished
    if band is not None and band.ng:
        frac = band.g + (band.cursor / band.n_items if band.n_items else 0.0)
        done += int((band.b - band.a) * min(1.0, frac / band.ng))
    return done


def _stats(build: _Build, *, exact: bool) -> st.ColumnStats:
    total = build.pixels_total
    if build.moments is not None:
        return build.moments.result(rows=total, exact=exact)
    seen = build.pixels_seen
    return st.ColumnStats(total, seen, seen, 0, 0, 0, None, None, None, None, exact)


def _close(build: _Build) -> None:
    build.closed = True
    build.lease.release()
    build.band = None
    build.pieces = []
    build.pending_bytes = 0
    build.result = None


# ------------------------------------------------------------------------------ overviews
@dataclass(eq=False)
class OverviewState:
    """One overview build in progress (opaque to callers): plain values, arrays and one lease
    (M4 rule 42). Created by :func:`plan_overview`; one thread at a time."""

    spec: OverviewSpec
    build: _Build
    last_partial: float
    reported_rows: int = -1
    drain_before: int = 0  # pieces finished before this seq go out without waiting

    @property
    def draining(self) -> bool:
        """Rows that were waiting when the last part became due are still waiting."""
        return any(p.seq < self.drain_before for p in self.build.pieces)

    @property
    def offset(self) -> int | float | None:
        """The build's offset, ``None`` until it is known."""
        return self.build.offset

    @property
    def decode_bytes(self) -> int:
        """Decoded bytes the plan reads (re-decodes of straddling tiles included)."""
        return self.build.decode_bytes

    @property
    def finished(self) -> bool:
        return self.build.finished

    @property
    def reads(self) -> int:
        return self.build.reads

    @property
    def bands(self) -> tuple[int, ...]:
        """Indices of the bands that are read, in build order (for tests and measurements)."""
        return tuple(self.build.order)

    @property
    def max_acc_pixels(self) -> int:
        """The largest band accumulator made so far, in output pixels."""
        return self.build.max_acc_pixels


def plan_overview(
    slicer: Slicer,
    handle: FileHandle,
    spec: OverviewSpec,
    *,
    column: ColumnSpec,
    tiles: PlaneTiles | None,
) -> OverviewState:
    """Plan the overview of ``spec``'s plane at ``spec.factors``: its bands, the fill-only
    bands finished by arithmetic, the build order (``plot_scan.spread_order``), the fill's
    statistics, and the reservation of its largest band accumulator. ``tiles`` is
    ``Slicer.plane_tiles`` of the plane (``channel_dim`` passed for RGB), ``None`` when there is
    none (every tile is read); ``column`` the dataset's column spec (its aggregation values).

    Raises :class:`BudgetExceededError` (with ``required_raise``) when the accumulator does not
    fit, :class:`FileChangedError` when the plane no longer has ``spec``'s extents, and the
    Slicer's errors for the file."""
    info = slicer.info(handle, spec.path)
    dims = info.shape
    shape = spec.shape
    if dims is not None and max(shape.row_dim, shape.col_dim) < len(dims):
        channels = int(dims[shape.channel_dim]) if shape.channel_dim is not None else 0
        actual = (int(dims[shape.row_dim]), int(dims[shape.col_dim]), channels)
        if actual != (spec.rows, spec.cols, spec.channels):
            raise FileChangedError(
                handle.path,
                where=info.path,
                detail=f"the image has {actual[0]:,} × {actual[1]:,} pixels, not "
                f"{spec.rows:,} × {spec.cols:,}",
            )
    build = _plan(
        slicer,
        handle,
        path=spec.path,
        shape=shape,
        index=spec.index,
        part=spec.part,
        column=column,
        tiles=tiles,
        box=(0, spec.rows, 0, spec.cols),
        factors=spec.factors,
        offset=None,
        keep_inf=False,
        use_cache=False,
        allowance=spec.allow_temporary_budget,
        keep_rows=False,
        spread=True,
        stats=True,
    )
    return OverviewState(spec, build, build.started)


def overview_step(
    state: OverviewState, slicer: Slicer, handle: FileHandle, *, check: Callable[[], None]
) -> bool:
    """One step of the build (rule 55): at most one read of one tile, batch or window, with the
    groups and bands it completes. ``False`` when the build is finished (then
    :func:`overview_done`). A ``BudgetExceededError`` leaves the state as it was."""
    return _step(state.build, slicer, handle, check)


def overview_part(state: OverviewState, *, now: float, force: bool = False) -> OverviewPart | None:
    """Finished overview rows not handed out yet, with the statistics so far and the rows done,
    when due (``now``: ``time.monotonic()``): every ``spec.partial_ms`` (``force``: at once; the
    I/O thread forces one per slice), whenever :data:`PART_PENDING_BYTES` of rows wait, and at
    the first call when the plan finished fill-only bands (they are drawn at once).
    One part holds one run of adjacent rows; while more runs that waited at that moment remain
    (:attr:`OverviewState.draining`), the next calls hand them out without waiting, rows
    finished later wait for the cadence. A part with no rows reports progress only. ``None``
    when nothing is due or new, and while the build's offset is not known yet (every row
    finished until then is NaN; they are handed out with the offset)."""
    build = state.build
    if build.closed:
        return None
    if build.offset is None:
        return None
    rows_done = _progress_rows(build)
    if not build.pieces and rows_done == state.reported_rows:
        return None
    due = (
        force
        or (now - state.last_partial) * 1000.0 >= state.spec.partial_ms
        or build.pending_bytes >= PART_PENDING_BYTES
        or (state.reported_rows < 0 and bool(build.pieces))  # the plan's fill rows at once
    )
    draining = state.draining
    if not (due or draining):
        return None
    if due:
        state.last_partial = now
        state.drain_before = build.next_seq
    state.reported_rows = rows_done
    if build.pieces:
        row0, values = _take_run(build, before=state.drain_before)
    else:
        row0, values = 0, _empty_rows(build)
    spec = state.spec
    return OverviewPart(
        view=spec.view,
        gen=spec.gen,
        build_id=spec.build_id,
        row0=row0,
        values=values,
        offset=build.offset,
        rows_done=rows_done,
        rows_total=spec.rows,
        stats=_stats(build, exact=False),
        pid=os.getpid(),
    )


def overview_done(state: OverviewState) -> OverviewDone:
    """The end of a finished build: every row not handed out yet (one part per run of adjacent
    rows) and the exact statistics of the plane."""
    build = state.build
    if not build.finished:
        raise ValueError("the overview has not finished")
    if build.closed:
        raise ValueError("the overview was closed")
    spec = state.spec
    stats = _stats(build, exact=True)
    offset = build.offset if build.offset is not None else 0
    parts: list[OverviewPart] = []
    while build.pieces:
        row0, values = _take_run(build)
        parts.append(
            OverviewPart(
                view=spec.view,
                gen=spec.gen,
                build_id=spec.build_id,
                row0=row0,
                values=values,
                offset=offset,
                rows_done=spec.rows,
                rows_total=spec.rows,
                stats=stats,
                pid=os.getpid(),
            )
        )
    return OverviewDone(
        view=spec.view,
        gen=spec.gen,
        build_id=spec.build_id,
        parts=tuple(parts),
        stats=stats,
        rows_total=spec.rows,
        elapsed_ms=(time.monotonic() - build.started) * 1000.0,
    )


def close_overview(state: OverviewState) -> None:
    """Release the build's reservations and arrays. Idempotent; any thread that owns it."""
    _close(state.build)


# ------------------------------------------------------------------------------ regions
@dataclass(eq=False)
class RegionState:
    """One region in progress (opaque to callers): plain values, arrays and one lease (M4 rule
    42). Created by :func:`plan_region`; one thread at a time."""

    request: RegionRequest
    build: _Build

    @property
    def offset(self) -> int | float | None:
        return self.build.offset

    @property
    def decode_bytes(self) -> int:
        return self.build.decode_bytes

    @property
    def finished(self) -> bool:
        return self.build.finished

    @property
    def reads(self) -> int:
        return self.build.reads

    @property
    def max_acc_pixels(self) -> int:
        return self.build.max_acc_pixels

    @property
    def pending_rows(self) -> int:
        """Output rows finished and not handed out yet (worker route)."""
        return sum(p.rows for p in self.build.pieces)


def plan_region(
    slicer: Slicer,
    handle: FileHandle,
    request: RegionRequest,
    *,
    column: ColumnSpec,
    tiles: PlaneTiles | None,
    keep_rows: bool = False,
) -> RegionState:
    """Plan the region of ``request`` (its box clipped to the plane) at ``(kr, kc)``, banded as
    an overview is, top to bottom. ``keep_rows`` (the I/O route) keeps every finished row in the
    result array, reserved here in ``read_scratch`` (borrowing), and reads 1:1 regions through
    the BlockCache; otherwise (the worker route) finished rows go out through
    :func:`region_part` and nothing but one band is held. The offset is ``request.offset`` when
    given. ``keep_rows`` is keyword-only with a default (4.2.2 names it). Raises as
    :func:`plan_overview` does."""
    shape = request.shape
    copy = request.kr == 1 and request.kc == 1
    build = _plan(
        slicer,
        handle,
        path=request.path,
        shape=shape,
        index=request.index,
        part=request.part,
        column=column,
        tiles=tiles,
        box=(request.r0, request.r1, request.c0, request.c1),
        factors=(request.kr, request.kc),
        offset=request.offset,
        keep_inf=True,
        use_cache=copy and keep_rows,
        allowance=request.allow_temporary_budget,
        keep_rows=keep_rows,
        spread=False,
        stats=False,
    )
    return RegionState(request, build)


def region_step(
    state: RegionState, slicer: Slicer, handle: FileHandle, *, check: Callable[[], None]
) -> bool:
    """One step of the region (at most one read). ``False`` when every row is finished. On the
    worker route, call :func:`region_part` after every step."""
    return _step(state.build, slicer, handle, check)


def region_part(state: RegionState) -> RegionPart | None:
    """Rows finished since the last call (the worker route; never throttled): at most one band
    (3.4 #4: the child never holds more than one band). A finished band holding values goes
    first (its bytes are returned at once); otherwise at most one band's output rows of the
    first constant run (fill-only bands finished by the plan), the rest waiting for the next
    call. ``row0`` is within the region. Once the region is finished, call it until it returns
    ``None`` before :func:`region_result`. ``None`` when nothing waits, and while the region's
    offset is not known yet (the rows finished until then are NaN)."""
    build = state.build
    if build.closed or not build.pieces or build.offset is None:
        return None
    row0, values = _take_band(build)
    req = state.request
    return RegionPart(req.view, req.gen, req.seq, row0, values, build.offset)


def _band_out_rows(build: _Build) -> int:
    """Output rows of one band (every row when the box is one band)."""
    rows = max(1, build.r1 - build.r0)
    size = build.bands.size
    return max(1, ceil_div(rows if size <= 0 else min(size, rows), build.kr))


def _take_band(build: _Build) -> tuple[int, Array]:
    """One part of the worker route: the first finished band holding values by row (its bytes
    returned), else at most one band's output rows of the first constant piece by row (the
    piece shrinks; nothing larger than a band is ever materialised)."""
    pieces = build.pieces
    held = [p for p in pieces if p.values is not None]
    if held:
        piece = min(held, key=lambda p: p.row0)
        pieces.remove(piece)
        values = _materialise(build, piece)
        nbytes = int(values.nbytes)
        build.pending_bytes -= nbytes
        _drop(build.lease, nbytes)
        return piece.row0, values
    piece = min(pieces, key=lambda p: p.row0)
    rows = min(piece.rows, _band_out_rows(build))
    row0 = piece.row0
    if rows >= piece.rows:
        pieces.remove(piece)
    else:
        piece.row0 += rows
        piece.rows -= rows
    return row0, _materialise(build, _Piece(row0, rows, None, piece.const, piece.seq))


def region_result(state: RegionState, *, route: _Route) -> RegionResult:
    """The finished region: ``"io"``: values = every row (``plan_region(..., keep_rows=True)``);
    ``"worker"``: values ``None`` (its :class:`RegionPart`\\ s carried the rows). The box is the
    request's clipped to the plane."""
    build = state.build
    if not build.finished:
        raise ValueError("the region has not finished")
    if build.closed:
        raise ValueError("the region was closed")
    values: Array | None
    if route == "io":
        if build.result is None:
            raise ValueError("an I/O region is planned with keep_rows=True")
        values = build.result
    else:
        if build.pieces:
            raise ValueError("rows are still waiting: call region_part until it returns None")
        values = None
    req = state.request
    return RegionResult(
        view=req.view,
        gen=req.gen,
        seq=req.seq,
        r0=build.r0,
        r1=build.r1,
        c0=build.c0,
        c1=build.c1,
        kr=build.kr,
        kc=build.kc,
        values=values,
        offset=build.offset if build.offset is not None else 0,
        route=route,
        decode_bytes=build.decode_bytes,
    )


def close_region(state: RegionState) -> None:
    """Release the region's reservations and arrays. Idempotent."""
    _close(state.build)

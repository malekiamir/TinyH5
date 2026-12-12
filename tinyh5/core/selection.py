"""Pure integer geometry for bounded reads: selections, block plans and block intersections.

Every coordinate, count and size is a Python int, so 10**10-row and terabyte shapes stay exact,
and nothing here calls h5py. A :class:`BlockPlan` never materialises per-axis lists: its counts
come from closed formulas and its blocks are generated lazily, so planning a read that touches
10**7 chunks costs microseconds.

Chunked plans follow the dataset's chunk grid (a block never crosses a chunk boundary) and cut a
chunk that is too big for one block into equal parts along the block axis. Slab plans (contiguous,
compact and virtual layouts) use an absolute grid of rows along the block axis. In both, block
boundaries along the axis do not depend on where the selection starts, so blocks repeat while the
user scrolls and block-cache keys stay stable. Clipped slab plans (virtual datasets) trade that
for reading no row the selection does not need: every row read may open another source file.

Every slice this module returns has explicit int ``start``, ``stop`` and ``step``.
"""

from __future__ import annotations

import operator
import reprlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final, Literal, SupportsIndex, TypeAlias

import numpy as np

from tinyh5.core.errors import SelectionError
from tinyh5.core.util import KiB, MiB, ceil_div, clamp, iprod

#: Default bytes per block (PROMPT.md section 4.4 asks for blocks of about 1-4 MB).
#: Measured on the ci fixtures (macOS arm64, 1 GiB budget): streaming all of big_table took
#: 117 ms with 1, 2 or 4 MiB blocks (142 ms at 64 KiB), four huge_sparse chunks 18 ms (25 ms).
#: A 50-row big_table viewport on first visit took 7.3, 10.4 and 16.6 ms with 1, 2 and 4 MiB
#: blocks (14.9, 17.6 and 23.7 ms at a 256 MB budget), since a block's vlen field is converted
#: whole; huge_sparse viewports took 9 ms at every size (the 8 MiB chunk decode dominates), and
#: scrolling within cached blocks 0.1 ms. Interactive requests may pass 1 MiB.
BLOCK_TARGET_BYTES: Final = 2 * MiB
#: Floor the Slicer stops at when it halves ``target_bytes`` to fit a read into the budget;
#: streaming at this size was 21-40 % slower than at 1-2 MiB (same measurements).
MIN_BLOCK_BYTES: Final = 64 * KiB

SelItem: TypeAlias = int | slice  # noqa: UP040 (a runtime union: isinstance() must accept it)
Selection: TypeAlias = tuple[SelItem, ...]  # noqa: UP040

#: One interval of a per-axis block sequence: ``(start, stop, chunk index)``; the chunk index is
#: -1 on slab plans.
type _Cell = tuple[int, int, int]
type _CellFactory = Callable[[], Iterator[_Cell]]


# --------------------------------------------------------------------------- selections
@dataclass(frozen=True, slots=True)
class NormSel:
    """A validated selection: on axis ``d`` the indices ``starts[d] + i * steps[d]`` for
    ``0 <= i < counts[d]``. ``squeeze[d]`` marks an axis indexed by an int (dropped from the
    output). Build it with :func:`normalize_selection`."""

    shape: tuple[int, ...]
    starts: tuple[int, ...]
    steps: tuple[int, ...]
    counts: tuple[int, ...]
    squeeze: tuple[bool, ...]

    def __post_init__(self) -> None:
        ndim = len(self.shape)
        lengths = {len(self.starts), len(self.steps), len(self.counts), len(self.squeeze)}
        if lengths != {ndim}:
            raise SelectionError(
                "a normalized selection needs one start, step, count and squeeze flag per axis"
            )
        for axis, (size, start, step, count, squeezed) in enumerate(
            zip(self.shape, self.starts, self.steps, self.counts, self.squeeze, strict=True)
        ):
            if size < 0 or step < 1 or count < 0 or not 0 <= start <= size:
                raise SelectionError(
                    f"invalid normalized selection on axis {axis}: start {start}, step {step}, "
                    f"count {count}, size {size}"
                )
            if count and start + (count - 1) * step >= size:
                raise SelectionError(
                    f"normalized selection runs past the end of axis {axis} (size {size})"
                )
            if squeezed and (count != 1 or step != 1):
                raise SelectionError(f"a squeezed axis selects exactly one index (axis {axis})")

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Shape of the selected values (squeezed axes dropped), as numpy would return it."""
        return tuple(
            count for count, squeezed in zip(self.counts, self.squeeze, strict=True) if not squeezed
        )

    @property
    def is_empty(self) -> bool:
        """True when no element is selected (a scalar selection is never empty)."""
        return 0 in self.counts

    @property
    def nelems(self) -> int:
        """Number of selected elements (1 for a scalar dataset)."""
        return iprod(self.counts)

    @property
    def lasts(self) -> tuple[int, ...]:
        """Last selected index per axis; ``starts[d] - 1`` on an axis that selects nothing."""
        return tuple(
            start + (count - 1) * step if count else start - 1
            for start, step, count in zip(self.starts, self.steps, self.counts, strict=True)
        )

    @property
    def bbox_stop(self) -> tuple[int, ...]:
        """Exclusive end of the bounding box (``lasts + 1``; equals ``starts`` when empty)."""
        return tuple(last + 1 for last in self.lasts)

    def to_selection(self) -> Selection:
        """Ints where squeezed, tight ``slice(start, last + 1, step)`` otherwise."""
        items: list[SelItem] = []
        for start, step, count, squeezed in zip(
            self.starts, self.steps, self.counts, self.squeeze, strict=True
        ):
            if squeezed:
                items.append(start)
            else:
                items.append(slice(start, start + (count - 1) * step + 1 if count else start, step))
        return tuple(items)


def _as_int(value: object) -> int | None:
    """``operator.index(value)`` (ints, numpy ints), or None when ``value`` is not int-like."""
    if isinstance(value, SupportsIndex):
        try:
            return operator.index(value)
        except TypeError:  # e.g. a numpy array with more than one element
            return None
    return None


def _reject_unsupported(item: object, axis: int) -> None:
    """Raise :class:`SelectionError` unless ``item`` is an int-like or a slice."""
    if item is Ellipsis:
        raise SelectionError(
            "Ellipsis (...) is not supported in a selection; give an int or a slice per axis"
        )
    if item is None:
        raise SelectionError("None (numpy.newaxis) is not supported in a selection")
    if isinstance(item, (bool, np.bool_)):
        raise SelectionError(
            f"boolean index on axis {axis} is not supported; use an int or a slice"
        )
    if isinstance(item, slice):
        return
    # numpy scalars also have __array__, so they are told apart from arrays first
    is_array = isinstance(item, (np.ndarray, list, tuple, range)) or hasattr(item, "__array__")
    if is_array and not isinstance(item, np.generic):
        raise SelectionError(f"array index on axis {axis} is not supported; use an int or a slice")
    if _as_int(item) is None:
        raise SelectionError(
            f"unsupported index {reprlib.repr(item)} ({type(item).__name__}) on axis {axis}; "
            "use an int or a slice"
        )


def _slice_bound(value: object, axis: int, what: str) -> int | None:
    if value is None:
        return None
    index = _as_int(value)
    if index is None:
        raise SelectionError(
            f"slice {what} must be an int or None, got {reprlib.repr(value)} on axis {axis}"
        )
    return index


def _normalize_item(item: object, axis: int, size: int) -> tuple[int, int, int, bool]:
    """``(start, step, count, squeeze)`` for one already type-checked item."""
    if isinstance(item, slice):
        step = _slice_bound(item.step, axis, "step")
        step = 1 if step is None else step
        if step < 1:
            raise SelectionError(f"slice step must be 1 or more, got {step} on axis {axis}")
        lower = _slice_bound(item.start, axis, "start")
        upper = _slice_bound(item.stop, axis, "stop")
        start, stop, _ = slice(lower, upper, step).indices(size)
        # ceil((stop - start) / step) without float or range(): exact for any int size.
        return start, step, max(0, -((start - stop) // step)), False
    index = _as_int(item)
    if index is None:  # _reject_unsupported() already refused it; keeps the type narrow
        raise SelectionError(f"unsupported index on axis {axis}; use an int or a slice")
    wrapped = index + size if index < 0 else index
    if not 0 <= wrapped < size:
        raise SelectionError(f"index {index} is out of range for axis {axis} with size {size}")
    return wrapped, 1, 1, True


def _as_extents(values: Sequence[int], what: str, *, minimum: int) -> tuple[int, ...]:
    try:
        extents = tuple(operator.index(v) for v in values)
    except TypeError:
        raise SelectionError(
            f"{what} must be a sequence of ints, got {reprlib.repr(values)}"
        ) from None
    if any(v < minimum for v in extents):
        raise SelectionError(f"{what} extents must be >= {minimum}, got {extents}")
    return extents


def normalize_selection(sel: SelItem | Selection | None, shape: tuple[int, ...]) -> NormSel:
    """Validate ``sel`` against ``shape`` and normalise it (numpy basic-indexing semantics).

    ``None`` selects everything; a tuple shorter than the rank is padded with full slices.
    Ints may be negative (wrapped once); slices follow :meth:`slice.indices` and need a step of
    at least 1. Ellipsis, ``None`` entries, bools, arrays and other objects raise
    :class:`SelectionError`, as do out-of-range ints and too many indices. A scalar dataset
    (``shape == ()``) accepts only ``None`` and ``()``. Exact for any Python-int shape.
    """
    dims = _as_extents(shape, "shape", minimum=0)
    items: tuple[object, ...] = () if sel is None else sel if isinstance(sel, tuple) else (sel,)
    ndim = len(dims)
    if ndim == 0:
        if items:
            raise SelectionError("a scalar dataset accepts only None or () as its selection")
        return NormSel((), (), (), (), ())
    for axis, item in enumerate(items):
        _reject_unsupported(item, axis)
    if len(items) > ndim:
        raise SelectionError(
            f"too many indices: {len(items)} given for a {ndim}-dimensional dataset"
        )
    starts: list[int] = []
    steps: list[int] = []
    counts: list[int] = []
    squeeze: list[bool] = []
    for axis, size in enumerate(dims):
        item = items[axis] if axis < len(items) else slice(None)
        start, step, count, squeezed = _normalize_item(item, axis, size)
        starts.append(start)
        steps.append(step)
        counts.append(count)
        squeeze.append(squeezed)
    return NormSel(dims, tuple(starts), tuple(steps), tuple(counts), tuple(squeeze))


# --------------------------------------------------------------------------- blocks
@dataclass(frozen=True, slots=True)
class Block:
    """A box of the dataset read as one unit, in absolute dataset coordinates."""

    start: tuple[int, ...]  # inclusive
    stop: tuple[int, ...]  # exclusive
    chunk: tuple[int, ...] | None  # chunk-grid index of the one chunk holding it; None on slabs

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(b - a for a, b in zip(self.start, self.stop, strict=True))

    @property
    def nelems(self) -> int:
        return iprod(self.shape)

    def slices(self) -> tuple[slice, ...]:
        """The block as a selection on the dataset."""
        return tuple(slice(a, b, 1) for a, b in zip(self.start, self.stop, strict=True))


@dataclass(frozen=True, slots=True)
class BlockPlan:
    """A lazy sequence of :class:`Block` objects covering a selection.

    Iteration yields, in C order of the block grid, only blocks holding at least one selected
    point; it may be repeated. ``n_blocks``, ``max_block_nelems`` and ``total_nelems`` are exact
    for slab plans and for chunked plans whose step along ``axis`` is 1 (or more generally
    whenever every part between the first and last selected index is touched); for other stepped
    selections they are upper bounds (``max_block_nelems`` of a clipped slab plan whose step
    along ``axis`` is between 2 and the slab height included). ``n_chunks`` is always exact.
    """

    kind: Literal["chunked", "slab"]
    axis: int
    n_blocks: int  # blocks iteration yields (an upper bound for some stepped chunked plans)
    n_chunks: int  # distinct chunks touched (exact); equals n_blocks for slab plans
    max_block_nelems: int  # elements in the largest block
    rows_per_block: int  # block extent along `axis`: sub-chunk part length or slab rows
    total_nelems: int  # elements summed over every block (what a full read processes)
    parts_per_chunk: int  # equal parts each chunk is cut into along `axis` (1 for slabs)
    sel: NormSel
    chunks: tuple[int, ...] | None  # chunk shape; None for slab plans
    bytes_per_element: int
    target_bytes: int
    clipped: bool = False  # slab blocks cut to the selected indices along `axis`

    def __iter__(self) -> Iterator[Block]:
        if self.n_blocks == 0:
            return iter(())
        return _iter_blocks(self)


def _int_arg(value: object, name: str) -> int:
    number = _as_int(value)
    if number is None:
        raise SelectionError(f"{name} must be an int, got {reprlib.repr(value)}")
    return number


def _norm_axis(axis: int, ndim: int) -> int:
    ax = _int_arg(axis, "block axis")
    if ndim == 0:
        if ax not in (0, -1):
            raise SelectionError(f"block axis {ax} is out of range for a scalar dataset")
        return 0
    if not -ndim <= ax < ndim:
        raise SelectionError(f"block axis {ax} is out of range for a {ndim}-dimensional dataset")
    return ax % ndim


def _check_sizes(bytes_per_element: int, target_bytes: int) -> tuple[int, int]:
    bpe = _int_arg(bytes_per_element, "bytes_per_element")
    target = _int_arg(target_bytes, "target_bytes")
    if bpe < 0:
        raise SelectionError(f"bytes_per_element must be >= 0, got {bpe}")
    if target < 1:
        raise SelectionError(f"target_bytes must be >= 1, got {target}")
    return bpe, target


def _row_bytes(bpe: int, widths: Sequence[int], axis: int) -> int:
    """Bytes of one row along ``axis`` (never 0, so divisions by it are safe)."""
    return max(1, bpe * iprod(w for d, w in enumerate(widths) if d != axis))


def _scalar_plan(
    kind: Literal["chunked", "slab"],
    sel: NormSel,
    chunks: tuple[int, ...] | None,
    bpe: int,
    target: int,
) -> BlockPlan:
    return BlockPlan(
        kind=kind,
        axis=0,
        n_blocks=1,
        n_chunks=1,
        max_block_nelems=1,
        rows_per_block=1,
        total_nelems=1,
        parts_per_chunk=1,
        sel=sel,
        chunks=chunks,
        bytes_per_element=bpe,
        target_bytes=target,
    )


# Per-axis statistics. On every axis the selected indices are s, s + t, ..., last (n >= 1).


def _chunks_touched(s: int, t: int, n: int, last: int, c: int) -> int:
    """Distinct chunks of extent ``c`` holding a selected index (exact)."""
    if t <= c:  # consecutive indices are at most one chunk apart: every chunk between is hit
        return last // c - s // c + 1
    return n  # each index lies in its own chunk


def _clipped_chunk_stats(s: int, t: int, n: int, last: int, c: int) -> tuple[int, int]:
    """(longest, total) extent of the touched chunks clipped to the bounding box (exact)."""
    k0, k1 = s // c, last // c
    if k0 == k1:
        return last + 1 - s, last + 1 - s
    first = (k0 + 1) * c - s
    final = last + 1 - k1 * c
    if t <= c:  # touched chunks tile the bounding box
        return (c if k1 - k0 >= 2 else max(first, final)), last + 1 - s
    # One chunk per index; the ones strictly between the first and last are whole chunks.
    return (c if n >= 3 else max(first, final)), first + final + (n - 2) * c


def _part_stats(
    s: int, t: int, n: int, last: int, *, c: int, r: int, size: int
) -> tuple[int, int, int]:
    """(count, longest, total) of the touched sub-chunk parts along the block axis.

    Parts of length ``r`` start at ``chunk_start + j * r``; the last part of a chunk is
    ``tail = c - (p - 1) * r`` long and the dataset end clips the final part. Exact when
    ``t <= tail`` (every part between the first and last index is touched; covers ``t == 1``)
    and in most other cases; otherwise each value is an upper bound.
    """
    p = ceil_div(c, r)
    tail = c - (p - 1) * r
    k_s, off_s = divmod(s, c)
    a_s = k_s * c + off_s - off_s % r
    b_s = min(a_s + r, k_s * c + c, size)
    k_l, off_l = divmod(last, c)
    a_l = k_l * c + off_l - off_l % r
    b_l = min(a_l + r, k_l * c + c, size)
    g_l = k_l * p + off_l // r
    span = g_l - (k_s * p + off_s // r) + 1  # parts from the first touched to the last
    len_s, len_l = b_s - a_s, b_l - a_l
    if span == 1:
        return 1, len_s, len_s
    if t <= tail:
        # Among 3+ consecutive parts one is a full, unclipped part of length r.
        return span, (r if span >= 3 else max(len_s, len_l)), b_l - a_s
    if r in (len_s, len_l):
        longest = r
    elif t < r:
        # The first part is a short tail; s + t falls in the next chunk's first part, which is
        # a full part unless it is also the last touched one.
        k_1, off_1 = divmod(s + t, c)
        longest = r if k_1 * p + off_1 // r != g_l else max(len_s, len_l)
    else:
        longest = r if n >= 3 else max(len_s, len_l)  # upper bound when n >= 3
    if t >= r:  # each index lies in its own part
        total = (n - 1) * r + len_l
        return n, longest, total if tail == r else min(total, b_l - a_s)
    count = min(n, span)  # tail < t < r: neighbouring indices may share a part
    return count, longest, min(count * r, b_l - a_s)


def plan_chunk_blocks(
    sel: NormSel,
    chunks: tuple[int, ...],
    bytes_per_element: int,
    *,
    axis: int = 0,
    target_bytes: int = BLOCK_TARGET_BYTES,
) -> BlockPlan:
    """Blocks aligned to the chunk grid of a chunked dataset.

    Off the block axis a block is the chunk's extent clipped to the selection's bounding box.
    Along ``axis`` it spans the chunk clipped to the dataset, cut into ``P`` equal parts when a
    whole-chunk block would exceed ``target_bytes``: ``row_bytes = bytes_per_element ×
    Π_{d≠axis} min(chunks[d], bbox[d])``, ``R_target = max(1, target_bytes // row_bytes)``,
    ``P = ceil(chunks[axis] / R_target)``, part length ``R = ceil(chunks[axis] / P)``. A block
    exceeds ``target_bytes`` only when a single row already does.
    """
    grid = _as_extents(chunks, "chunk shape", minimum=1)
    if len(grid) != sel.ndim:
        raise SelectionError(
            f"chunk shape {grid} has {len(grid)} axes but the selection has {sel.ndim}"
        )
    bpe, target = _check_sizes(bytes_per_element, target_bytes)
    ax = _norm_axis(axis, sel.ndim)
    if sel.ndim == 0:
        return _scalar_plan("chunked", sel, grid, bpe, target)
    widths = [
        min(c, stop - start) for c, start, stop in zip(grid, sel.starts, sel.bbox_stop, strict=True)
    ]
    c_ax = grid[ax]
    parts = ceil_div(c_ax, max(1, target // _row_bytes(bpe, widths, ax)))
    rows = ceil_div(c_ax, parts)  # by construction ceil(c_ax / rows) == parts
    n_chunks = n_other = longest_other = total_other = 1
    if not sel.is_empty:
        for d, (start, step, count, c) in enumerate(
            zip(sel.starts, sel.steps, sel.counts, grid, strict=True)
        ):
            last = start + (count - 1) * step
            touched = _chunks_touched(start, step, count, last, c)
            n_chunks *= touched
            if d != ax:
                longest, total = _clipped_chunk_stats(start, step, count, last, c)
                n_other *= touched
                longest_other *= longest
                total_other *= total
        start, step, count = sel.starts[ax], sel.steps[ax], sel.counts[ax]
        n_parts, longest_part, total_part = _part_stats(
            start, step, count, start + (count - 1) * step, c=c_ax, r=rows, size=sel.shape[ax]
        )
    else:
        n_chunks = n_parts = longest_part = total_part = 0
    return BlockPlan(
        kind="chunked",
        axis=ax,
        n_blocks=n_parts * n_other,
        n_chunks=n_chunks,
        max_block_nelems=longest_part * longest_other,
        rows_per_block=rows,
        total_nelems=total_part * total_other,
        parts_per_chunk=parts,
        sel=sel,
        chunks=grid,
        bytes_per_element=bpe,
        target_bytes=target,
    )


def plan_slab_blocks(
    sel: NormSel,
    bytes_per_element: int,
    *,
    axis: int = 0,
    target_bytes: int = BLOCK_TARGET_BYTES,
    clip: bool = False,
    max_span_bytes: int | None = None,
) -> BlockPlan:
    """Slabs for contiguous, compact and virtual layouts.

    Along ``axis`` an absolute grid of ``R = clamp(target_bytes // row_bytes, 1, shape[axis])``
    rows clipped to the dataset (``row_bytes`` uses the bounding-box extents of the other axes);
    off the axis each block is the selection's bounding box. Counts are exact (see
    :class:`BlockPlan` for the one upper bound of clipped plans).

    ``clip`` cuts every block along ``axis`` down to the selected indices it holds, from the
    first to the last: a one-row selection reads one row, and a step of ``R`` or more reads only
    the selected rows. Block boundaries then depend on the selection. The Slicer clips virtual
    datasets, where each row read may open another source file.

    ``max_span_bytes`` caps the bytes of the file one block spans, for row-major contiguous
    data where a block of a few requested columns still covers every byte between its first and
    last element (a 40 × 15 window of a 2,048 × 32,768 float64 dataset read 2,048 rows of
    256 KiB each: 9.92 ms, 262 ms cold, against 0.45 ms for the window itself). The span of
    ``R`` rows is ``(R - 1) × stride[axis] + other + bytes_per_element`` with the C-order
    strides ``stride[d] = bytes_per_element × Π_{e > d} shape[e]`` and
    ``other = Σ_{d ≠ axis} (w_d - 1) × stride[d]`` over the bounding-box extents ``w_d``; ``R``
    shrinks until the span fits, unless ``other + bytes_per_element`` alone exceeds the cap (no
    row count can help: ``R`` stays). ``None`` keeps the uncapped rows.
    """
    bpe, target = _check_sizes(bytes_per_element, target_bytes)
    ax = _norm_axis(axis, sel.ndim)
    if max_span_bytes is not None:
        max_span_bytes = _int_arg(max_span_bytes, "max_span_bytes")
        if max_span_bytes < 1:
            raise SelectionError(f"max_span_bytes must be >= 1, got {max_span_bytes}")
    if sel.ndim == 0:
        return _scalar_plan("slab", sel, None, bpe, target)
    widths = [stop - start for start, stop in zip(sel.starts, sel.bbox_stop, strict=True)]
    size = sel.shape[ax]
    rows = clamp(target // _row_bytes(bpe, widths, ax), 1, max(1, size))
    if max_span_bytes is not None:
        rows = _span_capped_rows(rows, sel.shape, widths, bpe=bpe, axis=ax, cap=max_span_bytes)
    count = longest = total = 0
    if not sel.is_empty:
        start, step, n = sel.starts[ax], sel.steps[ax], sel.counts[ax]
        last = start + (n - 1) * step
        k0, k1 = start // rows, last // rows
        count = k1 - k0 + 1 if step <= rows else n
        if clip:
            longest, total = _clipped_slab_stats(start, step, n, last, r=rows, count=count)
        else:
            longest = rows if count >= 2 else min(k0 * rows + rows, size) - k0 * rows
            final = (size - 1) // rows  # the only slab the dataset end can clip
            total = count * rows - ((final + 1) * rows - size if k1 == final else 0)
    other = iprod(w for d, w in enumerate(widths) if d != ax)
    return BlockPlan(
        kind="slab",
        axis=ax,
        n_blocks=count,
        n_chunks=count,
        max_block_nelems=longest * other,
        rows_per_block=rows,
        total_nelems=total * other,
        parts_per_chunk=1,
        sel=sel,
        chunks=None,
        bytes_per_element=bpe,
        target_bytes=target,
        clipped=clip,
    )


def _span_capped_rows(
    rows: int, shape: tuple[int, ...], widths: Sequence[int], *, bpe: int, axis: int, cap: int
) -> int:
    """``rows`` lowered so that a block of that many rows along ``axis`` spans at most ``cap``
    bytes of a row-major file (see :func:`plan_slab_blocks`); never below 1."""
    strides = [bpe * iprod(shape[d + 1 :]) for d in range(len(shape))]
    step = strides[axis]
    if step <= 0:  # zero-byte elements or an empty trailing axis: nothing to cap
        return rows
    other = sum(max(0, w - 1) * strides[d] for d, w in enumerate(widths) if d != axis)
    if other + bpe >= cap:
        return rows
    return max(1, min(rows, (cap - other - bpe) // step + 1))


def _clipped_slab_stats(
    s: int, t: int, n: int, last: int, *, r: int, count: int
) -> tuple[int, int]:
    """(longest, total) extent along the axis of slabs cut to their selected indices; ``count``
    slabs are touched. A slab holding ``m`` selected indices spans ``(m - 1) * t + 1`` rows, so
    the total is exact; the longest is exact except for ``1 < t < r`` over several slabs,
    where ``m <= ceil(r / t)`` bounds it."""
    if count == 1:
        return last + 1 - s, last + 1 - s
    total = (n - count) * t + count
    if t >= r:  # one selected index per slab
        return 1, total
    if t == 1:
        first = (s // r + 1) * r - s
        final = last + 1 - (last // r) * r
        return (r if count >= 3 else max(first, final)), total
    return (min(ceil_div(r, t), n) - 1) * t + 1, total


# Lazy per-axis cell generators: each yields the cells holding a selected index, jumping straight
# to the next selected index after a cell, so the cost is O(1) per yielded cell.


def _chunk_cells(s: int, t: int, last: int, c: int) -> Iterator[_Cell]:
    end = last + 1
    x = s
    while x <= last:
        k = x // c
        a = k * c
        b = min(a + c, end)
        yield max(a, s), b, k
        x = s - ((s - b) // t) * t  # first selected index >= b


def _part_cells(s: int, t: int, last: int, *, c: int, r: int, size: int) -> Iterator[_Cell]:
    x = s
    while x <= last:
        k, off = divmod(x, c)
        base = k * c
        a = base + off - off % r
        b = min(a + r, base + c, size)
        yield a, b, k
        x = s - ((s - b) // t) * t


def _slab_cells(s: int, t: int, last: int, *, r: int, size: int, clip: bool) -> Iterator[_Cell]:
    x = s
    while x <= last:
        a = x - x % r
        b = min(a + r, size)
        if clip:  # from x, the first selected index in the slab, to the last one in it
            yield x, s + ((min(b, last + 1) - 1 - s) // t) * t + 1, -1
        else:
            yield a, b, -1
        x = s - ((s - b) // t) * t


def _bbox_cells(s: int, last: int) -> Iterator[_Cell]:
    yield s, last + 1, -1


def _odometer(factories: Sequence[_CellFactory]) -> Iterator[tuple[_Cell, ...]]:
    """C-order product of lazily generated, non-empty per-axis sequences (no materialising)."""
    iters = [factory() for factory in factories]
    current = [next(it) for it in iters]
    while True:
        yield tuple(current)
        d = len(iters) - 1
        while d >= 0:
            cell = next(iters[d], None)
            if cell is not None:
                current[d] = cell
                break
            iters[d] = factories[d]()
            current[d] = next(iters[d])
            d -= 1
        if d < 0:
            return


def _iter_blocks(plan: BlockPlan) -> Iterator[Block]:
    sel = plan.sel
    factories: list[_CellFactory] = []
    for d, (s, t, n) in enumerate(zip(sel.starts, sel.steps, sel.counts, strict=True)):
        last = s + (n - 1) * t
        if plan.chunks is not None:
            c = plan.chunks[d]
            if d == plan.axis:
                factories.append(
                    partial(_part_cells, s, t, last, c=c, r=plan.rows_per_block, size=sel.shape[d])
                )
            else:
                factories.append(partial(_chunk_cells, s, t, last, c))
        elif d == plan.axis:
            factories.append(
                partial(
                    _slab_cells,
                    s,
                    t,
                    last,
                    r=plan.rows_per_block,
                    size=sel.shape[d],
                    clip=plan.clipped,
                )
            )
        else:
            factories.append(partial(_bbox_cells, s, last))
    chunked = plan.chunks is not None
    for cells in _odometer(factories):
        yield Block(
            tuple(cell[0] for cell in cells),
            tuple(cell[1] for cell in cells),
            tuple(cell[2] for cell in cells) if chunked else None,
        )


def intersect(sel: NormSel, block: Block) -> tuple[tuple[SelItem, ...], tuple[SelItem, ...]] | None:
    """Where ``block``'s selected points go: ``(dest, src)`` so that
    ``out[dest] = block_values[src]``, or ``None`` if the block holds no selected point.

    ``dest`` indexes the output array (squeezed axes omitted); ``src`` indexes the block-local
    array (an int on squeezed axes, a slice with the selection's step otherwise).
    """
    if len(block.start) != sel.ndim or len(block.stop) != sel.ndim:
        raise SelectionError(
            f"block of rank {len(block.start)} does not match a {sel.ndim}-dimensional selection"
        )
    dest: list[SelItem] = []
    src: list[SelItem] = []
    for s, t, n, squeezed, a, b in zip(
        sel.starts, sel.steps, sel.counts, sel.squeeze, block.start, block.stop, strict=True
    ):
        if n == 0:
            return None
        lo = s if a <= s else s - ((s - a) // t) * t  # first selected index >= a
        hi = min(b - 1, s + (n - 1) * t)
        if lo > hi:
            return None
        hi = s + ((hi - s) // t) * t  # last selected index < b
        if squeezed:
            src.append(lo - a)
        else:
            dest.append(slice((lo - s) // t, (hi - s) // t + 1, 1))
            src.append(slice(lo - a, hi - a + 1, t))
    return tuple(dest), tuple(src)

"""Tests for tinyh5.core.selection: normalisation, block plans and block intersections.

The property tests draw hundreds of seeded ``random.Random`` cases (no hypothesis): every plan
is assembled block by block through ``intersect`` and compared with numpy basic indexing of
``np.arange(prod(shape)).reshape(shape)``.
"""

from __future__ import annotations

import math
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pytest

from tinyh5.core.errors import SelectionError, TinyH5Error
from tinyh5.core.selection import (
    BLOCK_TARGET_BYTES,
    MIN_BLOCK_BYTES,
    Block,
    BlockPlan,
    NormSel,
    Selection,
    SelItem,
    intersect,
    normalize_selection,
    plan_chunk_blocks,
    plan_slab_blocks,
)
from tinyh5.core.util import KiB, MiB, ceil_div

TEN_BILLION = 10**10

# --------------------------------------------------------------------------- helpers


@dataclass(frozen=True)
class Case:
    shape: tuple[int, ...]
    sel: SelItem | Selection | None
    chunks: tuple[int, ...]
    axis: int
    bpe: int
    target: int


def random_case(seed: int) -> Case:
    """1-4 dims, random shapes (some zero-size), chunk shapes (some larger than the dataset),
    ints, negative ints, slices with steps 1..7, empty slices, short tuples and None."""
    rng = random.Random(seed)
    ndim = rng.randint(1, 4)
    max_extent = {1: 60, 2: 16, 3: 9, 4: 6}[ndim]
    shape = tuple(0 if rng.random() < 0.02 else rng.randint(1, max_extent) for _ in range(ndim))
    n_items = ndim if rng.random() < 0.8 else rng.randint(0, ndim)
    items: list[SelItem] = []
    for size in shape[:n_items]:
        kind = rng.random()
        if size and kind < 0.15:
            items.append(rng.randrange(-size, size))
        elif kind < 0.27:
            items.append(slice(None))
        elif kind < 0.30:  # empty: stop at or before start
            start = rng.randint(-size - 2, size + 2)
            items.append(slice(start, start - rng.randint(0, 3), rng.choice([None, 1, 2, 3])))
        else:  # ordered bounds, then rewritten as equivalent negative / None / out-of-range forms
            lo, hi = sorted(rng.randint(0, size) for _ in range(2))
            if lo == hi < size:
                hi += 1
            first: int | None = lo
            stop: int | None = hi
            if lo < size and rng.random() < 0.25:
                first = lo - size
            elif lo == 0 and rng.random() < 0.4:
                first = rng.choice([None, -size - rng.randint(0, 3)])
            if hi < size and rng.random() < 0.25:
                stop = hi - size
            elif hi == size and rng.random() < 0.5:
                stop = rng.choice([None, size + rng.randint(0, 3)])
            items.append(slice(first, stop, rng.choice([None, *range(1, 8)])))
    sel: SelItem | Selection | None = tuple(items)
    roll = rng.random()
    if roll < 0.05:
        sel = None
    elif roll < 0.15 and len(items) == 1:
        sel = items[0]
    chunks = tuple(rng.randint(1, max(1, size // rng.choice([1, 2, 4])) + 2) for size in shape)
    return Case(
        shape=shape,
        sel=sel,
        chunks=chunks,
        axis=rng.randrange(ndim),
        bpe=rng.choice([1, 2, 4, 8, 16]),
        target=rng.choice([1, 7, 16, 24, 50, 64, 128, 400, 1000, 5000, BLOCK_TARGET_BYTES]),
    )


def reference(shape: tuple[int, ...]) -> npt.NDArray[np.int64]:
    return np.arange(math.prod(shape), dtype=np.int64).reshape(shape)


def numpy_select(
    arr: npt.NDArray[np.int64], sel: SelItem | Selection | None
) -> npt.NDArray[np.int64]:
    return np.asarray(arr[() if sel is None else sel])


def assemble(
    plan: BlockPlan, norm: NormSel, arr: npt.NDArray[np.int64]
) -> tuple[list[Block], npt.NDArray[np.int64]]:
    """Read every block through ``intersect`` and check (a) one write per output element and
    (c) pairwise-disjoint blocks; return the blocks and the assembled output."""
    out = np.full(norm.out_shape, -1, dtype=np.int64)
    writes = np.zeros(norm.out_shape, dtype=np.int64)
    cover = np.zeros(norm.shape, dtype=np.int64)
    blocks = []
    for block in plan:
        blocks.append(block)
        cover[block.slices()] += 1
        placed = intersect(norm, block)
        assert placed is not None, f"plan yielded {block} without a selected point"
        dest, src = placed
        out[dest] = arr[block.slices()][src]
        writes[dest] += 1
    assert (writes == 1).all(), "every output element is written exactly once"
    assert (cover <= 1).all(), "blocks are pairwise disjoint"
    return blocks, out


def axis_stats(norm: NormSel, axis: int) -> tuple[int, int, int]:
    """(start, step, last) of the selection on ``axis``."""
    return norm.starts[axis], norm.steps[axis], norm.lasts[axis]


def best_of(fn: Callable[[], object], repeat: int = 5) -> float:
    best = math.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


# --------------------------------------------------------------------------- normalize_selection


def test_constants() -> None:
    assert (2 * MiB, 64 * KiB) == (BLOCK_TARGET_BYTES, MIN_BLOCK_BYTES)


def test_none_selects_everything() -> None:
    norm = normalize_selection(None, (4, 5))
    assert norm == NormSel((4, 5), (0, 0), (1, 1), (4, 5), (False, False))
    assert (norm.ndim, norm.out_shape, norm.nelems, norm.is_empty) == (2, (4, 5), 20, False)
    assert norm.lasts == (3, 4)
    assert norm.bbox_stop == (4, 5)
    assert norm.to_selection() == (slice(0, 4, 1), slice(0, 5, 1))
    assert normalize_selection((), (4, 5)) == norm


@pytest.mark.parametrize(
    ("sel", "starts", "steps", "counts", "squeeze"),
    [
        (3, (3, 0), (1, 1), (1, 6), (True, False)),
        (-1, (9, 0), (1, 1), (1, 6), (True, False)),
        ((slice(2, 8, 3), -6), (2, 0), (3, 1), (2, 1), (False, True)),
        ((slice(None, None, 4),), (0, 0), (4, 1), (3, 6), (False, False)),
        (slice(-3, None), (7, 0), (1, 1), (3, 6), (False, False)),
        (slice(9, None, 7), (9, 0), (7, 1), (1, 6), (False, False)),
        ((slice(-100, 100), slice(4, 2)), (0, 4), (1, 1), (10, 0), (False, False)),
        ((slice(20, 30), 5), (10, 5), (1, 1), (0, 1), (False, True)),
        (
            (np.int64(2), slice(np.int32(1), np.uint8(5), np.int16(2))),
            (2, 1),
            (1, 2),
            (1, 2),
            (True, False),
        ),
    ],
)
def test_normalize_items(
    sel: SelItem | Selection,
    starts: tuple[int, ...],
    steps: tuple[int, ...],
    counts: tuple[int, ...],
    squeeze: tuple[bool, ...],
) -> None:
    shape = (10, 6)
    norm = normalize_selection(sel, shape)
    assert norm == NormSel(shape, starts, steps, counts, squeeze)
    assert all(type(v) is int for v in (*norm.starts, *norm.steps, *norm.counts))
    expected = numpy_select(reference(shape), sel)
    assert norm.out_shape == expected.shape
    assert norm.nelems == expected.size
    assert norm.is_empty == (expected.size == 0)


def test_empty_axis_bounding_box() -> None:
    norm = normalize_selection((slice(4, 2), 1), (10, 6))
    assert norm.is_empty
    assert norm.nelems == 0
    assert norm.lasts == (3, 1)
    assert norm.bbox_stop == (4, 2)
    assert norm.to_selection() == (slice(4, 4, 1), 1)


@pytest.mark.parametrize("seed", range(150))
def test_to_selection_round_trips(seed: int) -> None:
    case = random_case(seed)
    norm = normalize_selection(case.sel, case.shape)
    again = norm.to_selection()
    assert normalize_selection(again, case.shape) == norm
    arr = reference(case.shape)
    np.testing.assert_array_equal(numpy_select(arr, again), numpy_select(arr, case.sel))


@pytest.mark.parametrize(
    ("sel", "shape", "message"),
    [
        (12, (10,), "index 12 is out of range for axis 0 with size 10"),
        (-11, (10,), "index -11 is out of range for axis 0 with size 10"),
        ((0, 7), (10, 7), "index 7 is out of range for axis 1 with size 7"),
        (0, (0,), "index 0 is out of range for axis 0 with size 0"),
        (
            TEN_BILLION,
            (TEN_BILLION,),
            f"index {TEN_BILLION} is out of range for axis 0 with size {TEN_BILLION}",
        ),
        (slice(None, None, -1), (10,), "slice step must be 1 or more, got -1 on axis 0"),
        ((slice(None), slice(0, 5, 0)), (10, 7), "slice step must be 1 or more, got 0 on axis 1"),
        ((0, 0, 0), (10, 7), "too many indices: 3 given for a 2-dimensional dataset"),
        (
            Ellipsis,
            (10,),
            "Ellipsis (...) is not supported in a selection; give an int or a slice per axis",
        ),
        (
            (0, Ellipsis),
            (10, 7),
            "Ellipsis (...) is not supported in a selection; give an int or a slice per axis",
        ),
        ((None, 0), (10, 7), "None (numpy.newaxis) is not supported in a selection"),
        (True, (10,), "boolean index on axis 0 is not supported; use an int or a slice"),
        ((0, np.True_), (10, 7), "boolean index on axis 1 is not supported; use an int or a slice"),
        ([1, 2], (10,), "array index on axis 0 is not supported; use an int or a slice"),
        (np.array([1, 2]), (10,), "array index on axis 0 is not supported; use an int or a slice"),
        (
            (0, np.array(3)),
            (10, 7),
            "array index on axis 1 is not supported; use an int or a slice",
        ),
        ((0, (1, 2)), (10, 7), "array index on axis 1 is not supported; use an int or a slice"),
        (range(3), (10,), "array index on axis 0 is not supported; use an int or a slice"),
        (1.5, (10,), "unsupported index 1.5 (float) on axis 0; use an int or a slice"),
        (
            np.float64(2.0),
            (10,),
            "unsupported index np.float64(2.0) (float64) on axis 0; use an int or a slice",
        ),
        ("a", (10,), "unsupported index 'a' (str) on axis 0; use an int or a slice"),
        (slice(0.5, 3), (10,), "slice start must be an int or None, got 0.5 on axis 0"),
        (slice(0, "x"), (10,), "slice stop must be an int or None, got 'x' on axis 0"),
        (slice(0, 3, 1.0), (10,), "slice step must be an int or None, got 1.0 on axis 0"),
    ],
)
def test_selection_errors(sel: object, shape: tuple[int, ...], message: str) -> None:
    with pytest.raises(SelectionError) as info:
        normalize_selection(sel, shape)  # type: ignore[arg-type]
    assert str(info.value) == message
    assert isinstance(info.value, ValueError)
    assert isinstance(info.value, TinyH5Error)


def test_scalar_dataset_accepts_only_none_and_empty_tuple() -> None:
    for sel in (None, ()):
        norm = normalize_selection(sel, ())
        assert norm == NormSel((), (), (), (), ())
        assert (norm.ndim, norm.out_shape, norm.nelems, norm.is_empty) == (0, (), 1, False)
        assert norm.to_selection() == ()
    message = "a scalar dataset accepts only None or () as its selection"
    rejected: list[object] = [0, -1, slice(None), (0,), (slice(None),), Ellipsis, (None,)]
    for bad in rejected:
        with pytest.raises(SelectionError, match=re.escape(message)):
            normalize_selection(bad, ())  # type: ignore[arg-type]


def test_normsel_rejects_inconsistent_fields() -> None:
    bad_fields: list[tuple[tuple[int, ...], ...]] = [
        ((10, 4), (0,), (1,), (2,)),  # one entry per axis
        ((10,), (0,), (0,), (1,)),  # step 0
        ((10,), (11,), (1,), (0,)),  # start beyond the axis
        ((10,), (5,), (3,), (3,)),  # 5, 8, 11 runs past the end
        ((-1,), (0,), (1,), (0,)),  # negative size
    ]
    for shape, starts, steps, counts in bad_fields:
        with pytest.raises(SelectionError):
            NormSel(shape, starts, steps, counts, (False,))
    with pytest.raises(SelectionError, match="squeezed axis"):
        NormSel((10,), (0,), (1,), (2,), (True,))


def test_huge_shapes_stay_exact() -> None:
    shape = (2**70, 3)
    norm = normalize_selection((slice(None, None, 3), -1), shape)
    assert norm.counts == (ceil_div(2**70, 3), 1)
    assert norm.lasts == (2**70 - 1 - (2**70 - 1) % 3, 2)
    assert norm.nelems == ceil_div(2**70, 3)
    plan = plan_chunk_blocks(norm, (1024, 3), 8)
    assert plan.n_chunks == ceil_div(2**70, 1024)
    assert plan.n_blocks == plan.n_chunks
    assert next(iter(plan)) == Block((0, 2), (1024, 3), (0, 0))
    slab = plan_slab_blocks(norm, 8)
    assert slab.rows_per_block == BLOCK_TARGET_BYTES // 8
    assert slab.n_blocks == ceil_div(2**70, BLOCK_TARGET_BYTES // 8)


# --------------------------------------------------------------------------- Block and intersect


def test_block_shape_nelems_and_slices() -> None:
    block = Block((TEN_BILLION - 5, 0), (TEN_BILLION, 3), (9_765_624, 0))
    assert block.shape == (5, 3)
    assert block.nelems == 15
    assert block.slices() == (slice(TEN_BILLION - 5, TEN_BILLION, 1), slice(0, 3, 1))


def test_intersect_places_points_and_rejects_blocks_without_any() -> None:
    norm = normalize_selection((slice(0, 10, 4), 2), (10, 5))  # rows 0, 4, 8 of column 2
    assert intersect(norm, Block((0, 0), (10, 5), None)) == ((slice(0, 3, 1),), (slice(0, 9, 4), 2))
    assert intersect(norm, Block((3, 2), (9, 4), None)) == ((slice(1, 3, 1),), (slice(1, 6, 4), 0))
    assert intersect(norm, Block((1, 0), (4, 5), None)) is None  # rows 1..3: no multiple of 4
    assert intersect(norm, Block((0, 3), (10, 5), None)) is None  # column 2 is outside
    empty = normalize_selection(slice(3, 3), (10,))
    assert intersect(empty, Block((0,), (10,), None)) is None
    with pytest.raises(SelectionError, match="does not match"):
        intersect(norm, Block((0,), (10,), None))


# --------------------------------------------------------------------------- property tests


@pytest.mark.parametrize("seed", range(400))
def test_chunk_plan_properties(seed: int) -> None:
    case = random_case(seed)
    norm = normalize_selection(case.sel, case.shape)
    plan = plan_chunk_blocks(norm, case.chunks, case.bpe, axis=case.axis, target_bytes=case.target)
    arr = reference(case.shape)
    blocks, out = assemble(plan, norm, arr)
    # (a) assembling every block reproduces numpy indexing exactly
    np.testing.assert_array_equal(out, numpy_select(arr, case.sel))

    axis, chunks = case.axis, case.chunks
    c_ax = chunks[axis]
    bbox_stop = norm.bbox_stop
    widths = [min(c, e - s) for c, s, e in zip(chunks, norm.starts, bbox_stop, strict=True)]
    row_bytes = max(1, case.bpe * math.prod(w for d, w in enumerate(widths) if d != axis))
    parts = ceil_div(c_ax, max(1, case.target // row_bytes))
    rows = ceil_div(c_ax, parts)
    assert (plan.kind, plan.axis, plan.chunks) == ("chunked", axis, chunks)
    assert (plan.parts_per_chunk, plan.rows_per_block) == (parts, rows)
    assert ceil_div(c_ax, rows) == parts

    seen_chunks = set()
    for block in blocks:
        assert block.chunk is not None
        seen_chunks.add(block.chunk)
        for d, (a, b, k, c) in enumerate(
            zip(block.start, block.stop, block.chunk, chunks, strict=True)
        ):
            # (b) a block never crosses a chunk boundary
            assert a // c == k == (b - 1) // c
            if d == axis:  # the part grid: chunk start + j * R, clipped to the chunk and dataset
                assert (a - k * c) % rows == 0
                assert b == min(a + rows, (k + 1) * c, norm.shape[d])
            else:  # the chunk's extent clipped to the selection's bounding box
                assert a == max(k * c, norm.starts[d])
                assert b == min((k + 1) * c, bbox_stop[d])
        # (f) blocks exceed the target only when a single row already does
        assert block.nelems * case.bpe <= case.target or rows == 1
        assert block.shape[axis] <= rows

    # (e) n_chunks counts the distinct chunks yielded
    assert plan.n_chunks == len(seen_chunks)
    # (d) iteration count <= n_blocks, equal when the axis step is 1; the same for the sums
    assert len(blocks) <= plan.n_blocks
    assert max((b.nelems for b in blocks), default=0) <= plan.max_block_nelems
    assert sum(b.nelems for b in blocks) <= plan.total_nelems
    step = norm.steps[axis]
    tail = c_ax - (parts - 1) * rows  # length of a chunk's last part
    if step <= tail or tail == rows:  # includes step 1: every part in range is touched
        assert len(blocks) == plan.n_blocks
        assert max((b.nelems for b in blocks), default=0) == plan.max_block_nelems
        assert sum(b.nelems for b in blocks) == plan.total_nelems
    # C order of the block grid
    assert [b.start for b in blocks] == sorted(b.start for b in blocks)


@pytest.mark.parametrize("seed", range(300))
def test_slab_plan_properties(seed: int) -> None:
    case = random_case(10_000 + seed)
    norm = normalize_selection(case.sel, case.shape)
    plan = plan_slab_blocks(norm, case.bpe, axis=case.axis, target_bytes=case.target)
    arr = reference(case.shape)
    blocks, out = assemble(plan, norm, arr)
    np.testing.assert_array_equal(out, numpy_select(arr, case.sel))  # (a)

    axis = case.axis
    bbox_stop = norm.bbox_stop
    widths = [e - s for s, e in zip(norm.starts, bbox_stop, strict=True)]
    row_bytes = max(1, case.bpe * math.prod(w for d, w in enumerate(widths) if d != axis))
    rows = min(max(case.target // row_bytes, 1), max(1, norm.shape[axis]))
    assert (plan.kind, plan.axis, plan.chunks, plan.parts_per_chunk) == ("slab", axis, None, 1)
    assert plan.rows_per_block == rows
    for block in blocks:
        assert block.chunk is None
        for d, (a, b) in enumerate(zip(block.start, block.stop, strict=True)):
            if d == axis:  # (b) an absolute grid of R rows clipped to the dataset
                assert a % rows == 0
                assert b == min(a + rows, norm.shape[d])
            else:  # the selection's bounding box
                assert (a, b) == (norm.starts[d], bbox_stop[d])
        assert block.nelems * case.bpe <= case.target or rows == 1  # (f)
    # slab counts are exact for every step
    assert len(blocks) == plan.n_blocks == plan.n_chunks  # (d), (e)
    assert max((b.nelems for b in blocks), default=0) == plan.max_block_nelems
    assert sum(b.nelems for b in blocks) == plan.total_nelems
    assert [b.start for b in blocks] == sorted(b.start for b in blocks)


@pytest.mark.parametrize("seed", range(300))
def test_clipped_slab_plan_properties(seed: int) -> None:
    """Clipped slabs (virtual datasets): the unclipped grid cut down to the selected indices
    each slab holds along the axis, so no block reads a row before its first or after its last
    selected index."""
    case = random_case(20_000 + seed)
    norm = normalize_selection(case.sel, case.shape)
    plan = plan_slab_blocks(norm, case.bpe, axis=case.axis, target_bytes=case.target, clip=True)
    grid = plan_slab_blocks(norm, case.bpe, axis=case.axis, target_bytes=case.target)
    arr = reference(case.shape)
    blocks, out = assemble(plan, norm, arr)
    np.testing.assert_array_equal(out, numpy_select(arr, case.sel))
    axis = case.axis
    start, step, last = axis_stats(norm, axis)
    assert plan.clipped
    assert not grid.clipped
    assert plan.rows_per_block == grid.rows_per_block
    assert len(blocks) == plan.n_blocks == grid.n_blocks
    for block, cell in zip(blocks, grid, strict=True):
        a, b = block.start[axis], block.stop[axis]
        assert cell.start[axis] <= a < b <= cell.stop[axis]
        assert (a - start) % step == 0
        assert (b - 1 - start) % step == 0
        assert a == start or a - step < cell.start[axis]  # the first selected index in the cell
        assert b - 1 == last or b - 1 + step >= cell.stop[axis]  # and the last one
        for d in range(norm.ndim):
            if d != axis:
                assert (block.start[d], block.stop[d]) == (cell.start[d], cell.stop[d])
    assert sum(b.nelems for b in blocks) == plan.total_nelems
    longest = max((b.nelems for b in blocks), default=0)
    assert longest <= plan.max_block_nelems <= grid.max_block_nelems
    if step == 1 or step >= plan.rows_per_block or plan.n_blocks <= 1:
        assert longest == plan.max_block_nelems


def test_clipped_slab_plan_reads_only_the_selected_rows() -> None:
    shape = (400, 64)  # 400 rows of 512 bytes: one unclipped slab holds every row
    one_row = plan_slab_blocks(normalize_selection(300, shape), 8, clip=True)
    assert one_row.rows_per_block == 400
    assert list(one_row) == [Block((300, 0), (301, 64), None)]
    assert (one_row.n_blocks, one_row.max_block_nelems, one_row.total_nelems) == (1, 64, 64)
    window = plan_slab_blocks(normalize_selection(slice(10, 60), shape), 8, clip=True)
    assert list(window) == [Block((10, 0), (60, 64), None)]
    # 100 rows per slab, every 150th row: one row per block, never the rows in between
    stepped = plan_slab_blocks(
        normalize_selection(slice(5, None, 150), (1000, 4)), 4, target_bytes=1600, clip=True
    )
    assert [(b.start[0], b.stop[0]) for b in stepped] == [(r, r + 1) for r in range(5, 1000, 150)]
    assert (stepped.n_blocks, stepped.max_block_nelems, stepped.total_nelems) == (7, 4, 28)
    # step 3 inside 100-row slabs: rows 2..998, each slab from its first to its last selected row
    inside = plan_slab_blocks(
        normalize_selection(slice(2, None, 3), (1000, 4)), 4, target_bytes=1600, clip=True
    )
    first = next(iter(inside))
    assert (first.start[0], first.stop[0]) == (2, 99)
    assert inside.max_block_nelems == ((34 - 1) * 3 + 1) * 4  # (ceil(100 / 3) - 1) * 3 + 1 rows


@pytest.mark.parametrize("seed", range(60))
def test_block_boundaries_do_not_depend_on_where_the_selection_starts(seed: int) -> None:
    rng = random.Random(seed)
    shape = (rng.randint(20, 400), rng.randint(1, 6))
    stop = rng.randint(10, shape[0])
    first, second = rng.randint(0, stop - 1), rng.randint(0, stop - 1)
    chunks = (rng.randint(1, 50), rng.randint(1, 6))
    target = rng.choice([8, 40, 200, 1000])

    def grid(start: int, *, chunked: bool) -> set[tuple[int, int]]:
        norm = normalize_selection(slice(start, stop), shape)
        if chunked:
            plan = plan_chunk_blocks(norm, chunks, 4, target_bytes=target)
        else:
            plan = plan_slab_blocks(norm, 4, target_bytes=target)
        return {(b.start[0], b.stop[0]) for b in plan}

    for chunked in (True, False):
        lo, hi = sorted((first, second))
        later, earlier = grid(hi, chunked=chunked), grid(lo, chunked=chunked)
        assert later <= earlier  # every block of the later window is a block of the earlier one


def test_sub_chunk_parts_sweep_1d() -> None:
    """Every start and step 1..12 over chunk/target pairs whose last part is short, so all
    branches of the part arithmetic run, including the stepped ones that give upper bounds."""
    size = 23
    arr = reference((size,))
    inexact = {"count": 0, "max": 0, "total": 0}
    for c, target in [(5, 2), (7, 2), (7, 3), (10, 3), (10, 4), (11, 4), (11, 3), (9, 4), (8, 3)]:
        for start in range(size):
            for step in range(1, 13):
                norm = normalize_selection(slice(start, None, step), (size,))
                plan = plan_chunk_blocks(norm, (c,), 1, target_bytes=target)
                blocks, out = assemble(plan, norm, arr)
                np.testing.assert_array_equal(out, arr[start::step])
                rows, parts = plan.rows_per_block, plan.parts_per_chunk
                assert ceil_div(c, rows) == parts
                tail = c - (parts - 1) * rows
                count = len(blocks)
                longest = max(b.nelems for b in blocks)
                total = sum(b.nelems for b in blocks)
                assert count <= plan.n_blocks
                assert longest <= plan.max_block_nelems
                assert total <= plan.total_nelems
                assert plan.n_blocks <= norm.counts[0]  # never more blocks than selected rows
                if step <= tail or step >= rows:
                    assert count == plan.n_blocks
                if step <= tail or tail == rows or step < rows:
                    assert longest == plan.max_block_nelems
                if step <= tail or tail == rows:
                    assert total == plan.total_nelems
                inexact["count"] += count != plan.n_blocks
                inexact["max"] += longest != plan.max_block_nelems
                inexact["total"] += total != plan.total_nelems
    # the upper-bound branches were exercised (the bounds above held for them too)
    assert min(inexact.values()) > 0


# --------------------------------------------------------------------------- hand-checked plans


def test_chunk_is_cut_into_equal_parts_along_the_axis() -> None:
    norm = normalize_selection(slice(100, 2600), (10_000,))
    plan = plan_chunk_blocks(norm, (1000,), 8, target_bytes=2400)
    # row_bytes 8 -> R_target 300 -> P = ceil(1000 / 300) = 4 parts of R = ceil(1000 / 4) = 250
    assert (plan.parts_per_chunk, plan.rows_per_block) == (4, 250)
    assert [(b.start[0], b.stop[0], b.chunk) for b in plan] == [
        (a, a + 250, (a // 1000,)) for a in range(0, 2750, 250)
    ]
    # G(x) = (x // 1000) * 4 + (x % 1000) // 250: G(2599) - G(100) + 1 = 10 - 0 + 1
    assert (plan.n_blocks, plan.n_chunks) == (11, 3)
    assert (plan.max_block_nelems, plan.total_nelems) == (250, 2750)


def test_chunked_blocks_clip_to_bbox_off_axis_and_to_dataset_on_axis() -> None:
    norm = normalize_selection((slice(3, 9), slice(3, 100, 25)), (10, 100))
    plan = plan_chunk_blocks(norm, (4, 10), 4)
    # rows 3..8 touch row chunks [0,4) [4,8) [8,12)->[8,10) (clipped to the dataset, not to 9);
    # columns 3, 28, 53, 78 touch chunks 0, 2, 5, 7, clipped to the bounding box [3, 79)
    row_blocks = [(0, 4, 0), (4, 8, 1), (8, 10, 2)]
    col_blocks = [(3, 10, 0), (20, 30, 2), (50, 60, 5), (70, 79, 7)]
    assert [(b.start, b.stop, b.chunk) for b in plan] == [
        ((r0, c0), (r1, c1), (rk, ck)) for r0, r1, rk in row_blocks for c0, c1, ck in col_blocks
    ]
    assert (plan.n_blocks, plan.n_chunks, plan.rows_per_block) == (12, 12, 4)
    assert (plan.max_block_nelems, plan.total_nelems) == (40, 10 * 36)


def test_chunk_smaller_dataset_block_is_clipped() -> None:
    norm = normalize_selection(None, (10, 3))
    plan = plan_chunk_blocks(norm, (1024, 4), 8)
    assert [(b.start, b.stop, b.chunk) for b in plan] == [((0, 0), (10, 3), (0, 0))]
    assert (plan.n_blocks, plan.max_block_nelems, plan.rows_per_block) == (1, 30, 1024)


def test_stepped_axis_skips_untouched_chunks() -> None:
    norm = normalize_selection(slice(5, None, 3000), (10_000, 2))
    plan = plan_chunk_blocks(norm, (1000, 2), 8)
    assert [b.chunk for b in plan] == [(0, 0), (3, 0), (6, 0), (9, 0)]
    assert (plan.n_blocks, plan.n_chunks) == (4, 4)


def test_slab_grid_is_absolute() -> None:
    shape = (1000, 3)
    # row_bytes = 4 bytes x 3 columns = 12 -> 1200 // 12 = 100 rows per slab
    at_5 = plan_slab_blocks(normalize_selection(slice(5, 250), shape), 4, target_bytes=1200)
    at_7 = plan_slab_blocks(normalize_selection(slice(7, 250), shape), 4, target_bytes=1200)
    assert at_5.rows_per_block == at_7.rows_per_block == 100
    boundaries = [((0, 0), (100, 3)), ((100, 0), (200, 3)), ((200, 0), (300, 3))]
    assert [(b.start, b.stop) for b in at_5] == boundaries
    assert [(b.start, b.stop) for b in at_7] == boundaries
    chunk_5 = plan_chunk_blocks(normalize_selection(slice(5, 250), shape), (64, 3), 4)
    chunk_7 = plan_chunk_blocks(normalize_selection(slice(7, 250), shape), (64, 3), 4)
    assert list(chunk_5) == list(chunk_7)


def test_slab_rows_clamp_to_the_axis_and_follow_the_block_axis() -> None:
    small = plan_slab_blocks(normalize_selection(None, (10, 3)), 8)
    assert small.rows_per_block == 10
    assert [(b.start, b.stop) for b in small] == [((0, 0), (10, 3))]
    wide = plan_slab_blocks(
        normalize_selection((1, slice(None)), (3, 1000)), 8, axis=-1, target_bytes=800
    )
    assert (wide.axis, wide.rows_per_block, wide.n_blocks) == (1, 100, 10)
    assert next(iter(wide)) == Block((1, 0), (2, 100), None)
    # a single row larger than the target still makes a 1-row slab
    huge_row = plan_slab_blocks(normalize_selection(None, (5, 1000)), 8, target_bytes=100)
    assert (huge_row.rows_per_block, huge_row.max_block_nelems) == (1, 1000)


def test_stepped_slab_counts_and_clipped_final_slab() -> None:
    norm = normalize_selection(slice(150, None, 700), (10_000, 4))  # rows 150, 850, ..., 9950
    plan = plan_slab_blocks(norm, 4, target_bytes=4800)  # 4800 // 16 = 300 rows per slab
    assert plan.rows_per_block == 300
    assert norm.counts == (15, 4)
    assert (plan.n_blocks, plan.max_block_nelems) == (15, 1200)
    # 14 full slabs of 300 rows plus the final slab [9900, 10000) clipped to 100 rows
    assert plan.total_nelems == (14 * 300 + 100) * 4
    assert sum(b.nelems for b in plan) == plan.total_nelems


def test_empty_selection_plans_nothing() -> None:
    norm = normalize_selection((slice(5, 5), slice(None)), (10, 4))
    for plan in (plan_chunk_blocks(norm, (3, 2), 8), plan_slab_blocks(norm, 8)):
        assert list(plan) == []
        assert (plan.n_blocks, plan.n_chunks, plan.max_block_nelems, plan.total_nelems) == (
            0,
            0,
            0,
            0,
        )
    zero = normalize_selection(None, (0, 4))
    assert list(plan_slab_blocks(zero, 8)) == []
    assert plan_chunk_blocks(zero, (16, 4), 8).n_blocks == 0


def test_scalar_plans_yield_one_block() -> None:
    norm = normalize_selection(None, ())
    chunked, slab = plan_chunk_blocks(norm, (), 8), plan_slab_blocks(norm, 8)
    assert list(chunked) == [Block((), (), ())]
    assert list(slab) == [Block((), (), None)]
    for plan in (chunked, slab):
        assert (plan.n_blocks, plan.n_chunks, plan.max_block_nelems, plan.total_nelems) == (
            1,
            1,
            1,
            1,
        )
        placed = intersect(norm, next(iter(plan)))
        assert placed == ((), ())
        out = np.zeros((), dtype=np.float64)
        out[placed[0]] = np.array(42.0)[placed[1]]
        assert float(out) == 42.0


def test_plan_argument_errors() -> None:
    norm = normalize_selection(None, (10, 10))
    with pytest.raises(SelectionError, match="block axis 2 is out of range for a 2-dimensional"):
        plan_chunk_blocks(norm, (5, 5), 8, axis=2)
    with pytest.raises(SelectionError, match="block axis -3 is out of range"):
        plan_slab_blocks(norm, 8, axis=-3)
    with pytest.raises(SelectionError, match="block axis 1 is out of range for a scalar"):
        plan_slab_blocks(normalize_selection(None, ()), 8, axis=1)
    with pytest.raises(SelectionError, match=re.escape("chunk shape (5,) has 1 axes")):
        plan_chunk_blocks(norm, (5,), 8)
    with pytest.raises(SelectionError, match="extents must be >= 1"):
        plan_chunk_blocks(norm, (5, 0), 8)
    with pytest.raises(SelectionError, match="bytes_per_element must be >= 0"):
        plan_slab_blocks(norm, -1)
    with pytest.raises(SelectionError, match="target_bytes must be >= 1"):
        plan_chunk_blocks(norm, (5, 5), 8, target_bytes=0)
    with pytest.raises(SelectionError, match=re.escape("block axis must be an int, got 0.5")):
        plan_slab_blocks(norm, 8, axis=0.5)  # type: ignore[arg-type]
    with pytest.raises(SelectionError, match="target_bytes must be an int"):
        plan_slab_blocks(norm, 8, target_bytes=2.0)  # type: ignore[arg-type]
    with pytest.raises(SelectionError, match="chunk shape must be a sequence of ints, got None"):
        plan_chunk_blocks(norm, None, 8)  # type: ignore[arg-type]
    with pytest.raises(SelectionError, match="shape must be a sequence of ints"):
        normalize_selection(None, 10)  # type: ignore[arg-type]
    assert plan_slab_blocks(norm, 8, axis=-1).axis == 1
    # h5py can hand back numpy ints; they are accepted and converted to Python ints
    numpy_chunks = (np.int64(5), np.uint32(5))
    numpy_ints = plan_chunk_blocks(
        norm,
        numpy_chunks,  # type: ignore[arg-type]
        np.int64(8),  # type: ignore[arg-type]
        axis=np.int8(1),  # type: ignore[arg-type]
    )
    assert numpy_ints == plan_chunk_blocks(norm, (5, 5), 8, axis=1)
    assert numpy_ints.chunks is not None
    assert all(type(v) is int for v in (*numpy_ints.chunks, numpy_ints.bytes_per_element))
    # a zero-byte row counts as one byte instead of dividing by zero
    zero_bytes = plan_slab_blocks(normalize_selection(None, (100, 10)), 0, target_bytes=20)
    assert zero_bytes.rows_per_block == 20
    assert plan_chunk_blocks(norm, (10, 10), 0, target_bytes=5).rows_per_block == 5


def test_plans_are_reiterable_and_immutable() -> None:
    plan = plan_chunk_blocks(normalize_selection(None, (9, 9)), (4, 4), 8)
    assert list(plan) == list(plan)
    with pytest.raises(AttributeError):
        plan.n_blocks = 0  # type: ignore[misc]


# --------------------------------------------------------------------------- 10**10 rows


@pytest.mark.parametrize(
    ("raw", "row"),
    [
        (0, 0),
        (-TEN_BILLION, 0),
        (TEN_BILLION // 2, TEN_BILLION // 2),
        (-(TEN_BILLION // 2), TEN_BILLION // 2),
        (TEN_BILLION - 1, TEN_BILLION - 1),
        (-1, TEN_BILLION - 1),
        (slice(TEN_BILLION // 2, TEN_BILLION // 2 + 1), TEN_BILLION // 2),
        (slice(-1, None), TEN_BILLION - 1),
        (slice(TEN_BILLION - 1, TEN_BILLION + 99), TEN_BILLION - 1),
    ],
)
def test_ten_billion_rows_first_middle_last_are_reachable(raw: SelItem, row: int) -> None:
    shape = (TEN_BILLION, 3)
    norm = normalize_selection(raw, shape)
    assert norm.starts == (row, 0)
    assert norm.counts == (1, 3)
    slab_rows = BLOCK_TARGET_BYTES // (8 * 3)  # 87381 rows of three float64
    plans = [
        (plan_chunk_blocks(norm, (1024, 3), 8), 1024),
        (plan_slab_blocks(norm, 8), slab_rows),
    ]
    for plan, rows in plans:
        blocks = list(plan)
        assert len(blocks) == plan.n_blocks == 1
        (block,) = blocks
        assert block.start == (row - row % rows, 0)
        assert block.stop == (min(block.start[0] + rows, TEN_BILLION), 3)
        placed = intersect(norm, block)
        assert placed is not None
        dest, src = placed
        # stand-in block values: value = row * 3 + column, built only for this block
        values = np.arange(block.start[0] * 3, block.stop[0] * 3, dtype=np.int64).reshape(-1, 3)
        out = np.full(norm.out_shape, -1, dtype=np.int64)
        out[dest] = values[src]
        np.testing.assert_array_equal(out.reshape(-1, 3), [[row * 3, row * 3 + 1, row * 3 + 2]])


def test_ten_billion_rows_scroll_window_at_the_end() -> None:
    shape = (TEN_BILLION + 7,)  # the final 1024-row chunk holds only 7 rows
    norm = normalize_selection(slice(-100, None), shape)
    plan = plan_chunk_blocks(norm, (1024,), 8)
    assert [(b.start, b.stop, b.chunk) for b in plan] == [
        ((TEN_BILLION - 1024,), (TEN_BILLION,), (TEN_BILLION // 1024 - 1,)),
        ((TEN_BILLION,), (TEN_BILLION + 7,), (TEN_BILLION // 1024,)),
    ]
    assert plan.n_blocks == 2
    out = np.full(norm.out_shape, -1, dtype=np.int64)
    for block in plan:
        placed = intersect(norm, block)
        assert placed is not None
        out[placed[0]] = np.arange(block.start[0], block.stop[0], dtype=np.int64)[placed[1]]
    np.testing.assert_array_equal(out, np.arange(TEN_BILLION - 93, TEN_BILLION + 7))
    slab = plan_slab_blocks(normalize_selection(-1, (TEN_BILLION,)), 8)
    # 10**10 = 38146 * 262144 + 254976: the final slab is clipped to 254976 rows
    assert list(slab) == [Block((38146 * 262144,), (TEN_BILLION,), None)]
    assert slab.max_block_nelems == 254_976


def test_planning_ten_billion_rows_is_lazy_and_fast() -> None:
    shape = (TEN_BILLION, 10**6)
    selections: list[Selection | None] = [
        None,
        (slice(None, None, 3), slice(5, None, 4096)),
        (slice(TEN_BILLION - 5000, None), slice(0, 1000)),
    ]
    for raw in selections:

        def plan_and_count(raw: Selection | None = raw) -> tuple[int, int]:
            plan = plan_chunk_blocks(normalize_selection(raw, shape), (1024, 1024), 8)
            return plan.n_blocks, plan.n_chunks

        # measured about 0.01 ms on an M-series Mac; 10 ms leaves a wide margin for loaded CI
        assert best_of(plan_and_count) < 0.010
    plan = plan_chunk_blocks(normalize_selection(None, shape), (1024, 1024), 8)
    # 8 KiB rows -> R_target 256 -> 4 parts per chunk; 9,765,625 row chunks x 977 column chunks
    assert (plan.parts_per_chunk, plan.rows_per_block) == (4, 256)
    assert plan.n_chunks == 9_765_625 * 977
    assert plan.n_blocks == 9_765_625 * 4 * 977
    assert best_of(lambda: next(iter(plan))) < 0.010  # no per-axis lists are built
    assert next(iter(plan)) == Block((0, 0), (256, 1024), (0, 0))
    slab = plan_slab_blocks(normalize_selection(None, (TEN_BILLION, 50_000)), 8)
    assert (slab.rows_per_block, slab.n_blocks) == (5, TEN_BILLION // 5)

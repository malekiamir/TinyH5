"""Tests for tinyh5.core.cost: hand-computed estimates for every formula branch, the order and
fields of check()'s refusals, headroom's borrow semantics, and ReadCost.describe()."""

from __future__ import annotations

import pickle
from dataclasses import replace

import pytest

from tinyh5.core.budget import BLOCK_CACHE, HDF5_CACHES, PLOT_BUFFERS, READ_SCRATCH, MemoryBudget
from tinyh5.core.cost import (
    CONVERSION_BUFFER,
    DECODE_HINT,
    OUTPUT_HINT,
    SOURCE_FILE_OVERHEAD,
    CostInputs,
    ReadCost,
    check,
    estimate,
    headroom,
    required_raise,
)
from tinyh5.core.errors import (
    BUDGET_HINT,
    BudgetExceededError,
    ChunkTooLargeError,
    ReadTooExpensiveError,
    TinyH5Error,
)
from tinyh5.core.selection import (
    BlockPlan,
    Selection,
    normalize_selection,
    plan_chunk_blocks,
    plan_slab_blocks,
)
from tinyh5.core.util import GiB, MiB

# --------------------------------------------------------------------------- fixtures


def chunked_inputs(**changes: object) -> CostInputs:
    """(10_000, 1_000) float64 in (1_000, 100) chunks: 800,000-byte chunks."""
    base = CostInputs(
        layout="chunked",
        file_itemsize=8,
        mem_itemsize=8,
        chunk_bytes=800_000,
        filtered=True,
        rdcc_bytes=500_000,
        vlen_bytes_per_element=0,
        needs_conversion=False,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def chunked_plan(sel: Selection | None = (slice(0, 2_500), slice(0, 250))) -> BlockPlan:
    # row_bytes = 8 x min(100, 250) = 800 -> R_target = 2 MiB // 800 = 2621 >= 1000: whole chunks.
    # Rows 0..2499 touch 3 row chunks, columns 0..249 touch 3 column chunks: 9 blocks.
    return plan_chunk_blocks(normalize_selection(sel, (10_000, 1_000)), (1_000, 100), 8)


def slab_inputs(layout: str = "contiguous", **changes: object) -> CostInputs:
    base = CostInputs(
        layout="contiguous",
        file_itemsize=4,
        mem_itemsize=4,
        chunk_bytes=0,
        filtered=False,
        rdcc_bytes=0,
        vlen_bytes_per_element=0,
        needs_conversion=False,
    )
    return replace(base, layout=layout, **changes)  # type: ignore[arg-type]


def stepped_slab_plan(bpe: int = 4) -> BlockPlan:
    # (10_000, 4) int32, rows 150, 850, ..., 9950 (15 rows); 4800 // (4 x 4) = 300 rows per slab.
    # Step 700 > 300: one slab per row; 14 full slabs + the final slab [9900, 10000) = 100 rows.
    norm = normalize_selection(slice(150, None, 700), (10_000, 4))
    return plan_slab_blocks(norm, bpe, target_bytes=bpe * 4 * 300)


# --------------------------------------------------------------------------- estimate: chunked


def test_plan_numbers_used_below() -> None:
    plan = chunked_plan()
    assert (plan.n_blocks, plan.n_chunks, plan.max_block_nelems) == (9, 9, 100_000)
    slab = stepped_slab_plan()
    assert (slab.n_blocks, slab.max_block_nelems, slab.total_nelems) == (15, 1_200, 17_200)


def test_chunked_filtered_chunk_larger_than_cache() -> None:
    cost = estimate(chunked_plan(), (2_500, 250), chunked_inputs(), direct=False)
    assert cost == ReadCost(
        output_bytes=2_500 * 250 * 8,  # 5,000,000
        block_bytes=100_000 * 8,  # one whole chunk: 800,000
        decompress_bytes=2 * 800_000,  # compressed input + decoded output bypass the cache
        conversion_bytes=0,
        rdcc_bytes=500_000,
        chunk_bytes=800_000,
        n_blocks=9,
        n_chunks=9,
        read_bytes=9 * 800_000,
        approximate=False,
    )
    assert cost.peak == 5_000_000 + 800_000 + 1_600_000
    assert cost.total_work == 5_000_000 + 7_200_000 + 500_000


@pytest.mark.parametrize("rdcc", [800_000, 8 * MiB])
def test_chunked_filtered_chunk_fits_cache(rdcc: int) -> None:
    cost = estimate(chunked_plan(), (2_500, 250), chunked_inputs(rdcc_bytes=rdcc), direct=False)
    assert cost.decompress_bytes == 800_000  # one decode buffer; the chunk then lives in the cache
    assert cost.peak == 5_000_000 + 800_000 + 800_000
    assert cost.total_work == 5_000_000 + 7_200_000 + rdcc


def test_chunked_unfiltered_bypasses_cache_only_when_larger() -> None:
    larger = estimate(chunked_plan(), (2_500, 250), chunked_inputs(filtered=False), direct=False)
    assert larger.decompress_bytes == 800_000
    assert larger.peak == 6_600_000
    fits = chunked_inputs(filtered=False, rdcc_bytes=800_000)
    assert estimate(chunked_plan(), (2_500, 250), fits, direct=False).decompress_bytes == 0


def test_chunked_direct_read_has_no_block_buffer() -> None:
    cost = estimate(chunked_plan(), (2_500, 250), chunked_inputs(), direct=True)
    assert cost.block_bytes == 0
    assert cost.decompress_bytes == 1_600_000  # decoding still happens
    assert cost.peak == 5_000_000 + 1_600_000
    assert cost.read_bytes == 7_200_000


def test_sub_chunk_parts_read_whole_chunks() -> None:
    # 2 MiB chunks of 262,144 float64 rows, cut into parts: the block is a part, the work is chunks
    norm = normalize_selection(slice(0, 300_000), (10**6,))
    plan = plan_chunk_blocks(norm, (262_144,), 8, target_bytes=512 * 1024)
    assert (plan.parts_per_chunk, plan.rows_per_block, plan.n_blocks, plan.n_chunks) == (
        4,
        65_536,
        5,
        2,
    )
    inputs = chunked_inputs(chunk_bytes=2 * MiB, rdcc_bytes=4 * MiB)
    cost = estimate(plan, norm.out_shape, inputs, direct=False)
    assert cost.block_bytes == 65_536 * 8
    assert cost.decompress_bytes == 2 * MiB
    assert cost.read_bytes == 2 * 2 * MiB


def test_sub_chunk_parts_of_a_chunk_bigger_than_the_cache_each_decode_it() -> None:
    """A filtered chunk the cache cannot hold is decoded once per block that reads part of it:
    the work counts every decode."""
    norm = normalize_selection(slice(0, 300_000), (10**6,))
    plan = plan_chunk_blocks(norm, (262_144,), 8, target_bytes=512 * 1024)
    assert (plan.n_blocks, plan.n_chunks) == (5, 2)
    cost = estimate(plan, norm.out_shape, chunked_inputs(chunk_bytes=2 * MiB), direct=False)
    assert cost.read_bytes == 5 * 2 * MiB
    unfiltered = chunked_inputs(chunk_bytes=2 * MiB, filtered=False)
    assert estimate(plan, norm.out_shape, unfiltered, direct=False).read_bytes == 2 * 2 * MiB


# --------------------------------------------------------------------------- estimate: others


@pytest.mark.parametrize("layout", ["contiguous", "compact"])
def test_contiguous_and_compact_decode_nothing(layout: str) -> None:
    cost = estimate(stepped_slab_plan(), (15, 4), slab_inputs(layout), direct=False)
    assert cost == ReadCost(
        output_bytes=15 * 4 * 4,
        block_bytes=300 * 4 * 4,
        decompress_bytes=0,
        conversion_bytes=0,
        rdcc_bytes=0,
        chunk_bytes=0,
        n_blocks=15,
        n_chunks=15,
        read_bytes=(14 * 300 + 100) * 4 * 4,  # every slab, the final one clipped to 100 rows
        approximate=False,
    )
    assert cost.peak == 240 + 4_800
    assert cost.total_work == 240 + 68_800


def test_virtual_decode_is_one_block_and_approximate() -> None:
    cost = estimate(stepped_slab_plan(), (15, 4), slab_inputs("virtual"), direct=False)
    assert cost.decompress_bytes == cost.block_bytes == 4_800
    assert cost.approximate
    assert cost.peak == 240 + 4_800 + 4_800
    direct = estimate(stepped_slab_plan(), (15, 4), slab_inputs("virtual"), direct=True)
    assert (direct.block_bytes, direct.decompress_bytes) == (0, 0)
    assert direct.peak == 240
    assert direct.read_bytes == 68_800


@pytest.mark.parametrize(("filtered", "factor"), [(True, 2), (False, 1)])
def test_virtual_prices_source_chunks_and_open_sources(filtered: bool, factor: int) -> None:
    """Sources inherit the virtual dataset's 0-byte chunk cache: each source chunk is decoded
    whole, bypassing it, and each open source file costs HDF5 memory."""
    inputs = slab_inputs(
        "virtual", source_chunk_bytes=128 * MiB, source_filtered=filtered, source_files=3
    )
    assert inputs.source_decode_bytes == factor * 128 * MiB
    cost = estimate(stepped_slab_plan(), (15, 4), inputs, direct=False)
    assert cost.decompress_bytes == 4_800 + factor * 128 * MiB
    assert cost.source_bytes == 3 * SOURCE_FILE_OVERHEAD
    assert cost.peak == 240 + 4_800 + 4_800 + factor * 128 * MiB + 3 * SOURCE_FILE_OVERHEAD
    assert cost.read_bytes == 68_800 + 15 * 128 * MiB  # at least one source chunk per block
    assert cost.chunk_bytes == 0
    assert "source files 1.9 MB" in cost.describe()
    direct = estimate(stepped_slab_plan(), (15, 4), inputs, direct=True)
    assert direct.decompress_bytes == factor * 128 * MiB  # decoding happens without a block too
    for total in (64 * MiB, 128 * MiB - 1):
        with pytest.raises(ChunkTooLargeError) as info:
            check(direct, inputs, MemoryBudget(total=total))
        assert (info.value.chunk_bytes, info.value.budget_bytes) == (128 * MiB, total)
        raise_by = required_raise(info.value)
        assert raise_by == direct.peak - total
        check(direct, inputs, MemoryBudget(total=total), allow_temporary_budget=raise_by)
    if not filtered:  # an unfiltered source chunk needs only itself: a budget of the peak fits
        assert direct.peak < 130 * MiB
        check(direct, inputs, MemoryBudget(total=direct.peak))
    empty = plan_slab_blocks(normalize_selection(slice(5, 5), (10_000, 4)), 4)
    assert estimate(empty, (0, 4), inputs, direct=True).peak == 0  # opens and decodes nothing


def test_source_inputs_are_for_virtual_datasets_only() -> None:
    with pytest.raises(ValueError, match="source_\\* inputs are for virtual datasets"):
        slab_inputs(source_files=1)
    with pytest.raises(ValueError, match="source_\\* inputs are for virtual datasets"):
        chunked_inputs(source_chunk_bytes=8)
    with pytest.raises(ValueError, match="source_files must be >= 0"):
        slab_inputs("virtual", source_files=-1)


def test_vlen_bytes_count_in_output_block_and_read() -> None:
    # vlen strings: 16-byte heap IDs on disk, 8-byte object pointers in memory, ~50 bytes each
    inputs = slab_inputs(file_itemsize=16, mem_itemsize=8, vlen_bytes_per_element=50)
    cost = estimate(stepped_slab_plan(bpe=58), (15, 4), inputs, direct=False)
    assert cost.output_bytes == 15 * 4 * (8 + 50)
    assert cost.block_bytes == 1_200 * (8 + 50)
    assert cost.read_bytes == 17_200 * (8 + 50)
    assert cost.approximate
    chunked = estimate(
        chunked_plan(), (2_500, 250), chunked_inputs(vlen_bytes_per_element=40), direct=False
    )
    assert chunked.output_bytes == 2_500 * 250 * 48
    assert chunked.block_bytes == 100_000 * 48
    assert chunked.read_bytes == 9 * 800_000  # decompressed chunk bytes, not Python objects
    assert chunked.approximate


def test_conversion_buffer() -> None:
    assert MiB == CONVERSION_BUFFER
    # e.g. big-endian data read in native order, or a compound field subset
    cost = estimate(
        chunked_plan(), (2_500, 250), chunked_inputs(needs_conversion=True), direct=False
    )
    assert cost.conversion_bytes == MiB
    assert cost.peak == 5_000_000 + 800_000 + 1_600_000 + MiB
    assert cost.total_work == 12_700_000  # conversion is transient memory, not work


def test_empty_selection_costs_nothing_to_decode() -> None:
    plan = chunked_plan((slice(5, 5), slice(None)))
    inputs = chunked_inputs(chunk_bytes=2 * GiB, needs_conversion=True)
    cost = estimate(plan, (0, 1_000), inputs, direct=False)
    assert (cost.output_bytes, cost.block_bytes, cost.decompress_bytes) == (0, 0, 0)
    assert (cost.conversion_bytes, cost.read_bytes, cost.n_chunks) == (0, 0, 0)
    check(cost, inputs, MemoryBudget(total=512 * MiB))  # touches no chunk: never "too large"


def test_scalar_read() -> None:
    plan = plan_slab_blocks(normalize_selection(None, ()), 8)
    cost = estimate(plan, (), slab_inputs(mem_itemsize=8, file_itemsize=8), direct=True)
    assert (cost.output_bytes, cost.block_bytes, cost.read_bytes, cost.n_blocks) == (8, 0, 8, 1)


def test_ten_billion_row_estimate_is_exact() -> None:
    norm = normalize_selection(None, (10**10,))
    plan = plan_chunk_blocks(norm, (1024,), 8)
    cost = estimate(plan, norm.out_shape, chunked_inputs(chunk_bytes=8 * 1024), direct=False)
    assert cost.output_bytes == 8 * 10**10
    assert cost.read_bytes == 9_765_625 * 8 * 1024
    with pytest.raises(BudgetExceededError) as info:
        check(cost, chunked_inputs(chunk_bytes=8 * 1024), MemoryBudget(total=2 * GiB))
    assert info.value.needed == 8 * 10**10


def test_cost_inputs_validation() -> None:
    with pytest.raises(ValueError, match="unknown layout"):
        slab_inputs("btree")
    with pytest.raises(ValueError, match="mem_itemsize must be >= 0"):
        slab_inputs(mem_itemsize=-1)
    with pytest.raises(ValueError, match="chunk_bytes must be 0 for a contiguous dataset"):
        slab_inputs(chunk_bytes=4096)


# --------------------------------------------------------------------------- headroom


def test_headroom_borrows_beyond_read_scratch_but_counts_other_accounts() -> None:
    budget = MemoryBudget(total=100 * MiB)
    assert budget.limit(READ_SCRATCH) == 15 * MiB
    assert headroom(budget) == 100 * MiB  # a read may borrow all free memory
    cache = budget.reserve(BLOCK_CACHE, 30 * MiB)
    assert headroom(budget) == 70 * MiB
    assert headroom(budget, allow_temporary_budget=5 * MiB) == 75 * MiB
    other_read = budget.reserve(READ_SCRATCH, 10 * MiB)  # another read in flight
    assert headroom(budget) == 60 * MiB
    forced = budget.reserve(HDF5_CACHES, 80 * MiB, force=True)  # 120 MiB used of 100
    assert headroom(budget) == 0
    assert headroom(budget, 7) == 7
    cache.release()  # 90 MiB used
    assert headroom(budget) == 10 * MiB
    forced.release()
    other_read.release()
    assert headroom(budget) == 100 * MiB
    with pytest.raises(ValueError, match="allow_temporary_budget"):
        headroom(budget, -1)
    cost, inputs = bigchunk_case()
    with pytest.raises(ValueError, match="allow_temporary_budget"):
        check(cost, inputs, budget, allow_temporary_budget=-1)


# --------------------------------------------------------------------------- check


def bigchunk_case() -> tuple[ReadCost, CostInputs]:
    # (32768, 32768) float64 in 2 GiB (16384, 16384) gzip chunks; a 10 x 10 window
    norm = normalize_selection((slice(0, 10), slice(0, 10)), (32_768, 32_768))
    plan = plan_chunk_blocks(norm, (16_384, 16_384), 8)
    inputs = CostInputs(
        layout="chunked",
        file_itemsize=8,
        mem_itemsize=8,
        chunk_bytes=2 * GiB,
        filtered=True,
        rdcc_bytes=MiB,
        vlen_bytes_per_element=0,
        needs_conversion=False,
    )
    return estimate(plan, norm.out_shape, inputs, direct=False), inputs


def test_chunk_too_large_message_and_fields() -> None:
    cost, inputs = bigchunk_case()
    assert cost.output_bytes == 800
    assert cost.block_bytes == 16_384 * 10 * 8  # rows of the whole chunk, the 10 visible columns
    assert cost.decompress_bytes == 4 * GiB
    with pytest.raises(ChunkTooLargeError) as info:
        check(cost, inputs, MemoryBudget(total=512 * MiB))
    err = info.value
    assert str(err) == "Chunk too large for memory budget (2.0 GB chunk, 512 MB budget)"
    assert (err.chunk_bytes, err.budget_bytes) == (2 * GiB, 512 * MiB)
    assert err.detail == cost.describe()
    restored = pickle.loads(pickle.dumps(err))  # noqa: S301 (our own error, worker -> UI)
    assert (restored.chunk_bytes, restored.detail) == (2 * GiB, err.detail)


def test_chunk_too_large_comes_before_the_output_check() -> None:
    cost, inputs = bigchunk_case()
    huge_output = replace(cost, output_bytes=10 * GiB)
    with pytest.raises(ChunkTooLargeError):
        check(huge_output, inputs, MemoryBudget(total=512 * MiB))


def test_allow_temporary_budget_lifts_chunk_too_large() -> None:
    cost, inputs = bigchunk_case()
    budget = MemoryBudget(total=512 * MiB)
    with pytest.raises(ChunkTooLargeError) as info:
        check(cost, inputs, budget)
    raise_by = required_raise(info.value)
    assert raise_by == cost.peak - 512 * MiB
    # enough for the chunk but not for its 4 GiB decode: still too large
    with pytest.raises(ChunkTooLargeError):
        check(cost, inputs, budget, allow_temporary_budget=2 * GiB - 512 * MiB)
    # one byte short of the peak: the decode fits the raised budget, the whole read does not
    with pytest.raises(BudgetExceededError) as short:
        check(cost, inputs, budget, allow_temporary_budget=raise_by - 1)
    assert (short.value.needed, short.value.available) == (cost.peak, cost.peak - 1)
    assert required_raise(short.value) == raise_by
    check(cost, inputs, budget, allow_temporary_budget=raise_by)  # the offered raise works
    restored = pickle.loads(pickle.dumps(info.value))  # noqa: S301 (our own error, worker -> UI)
    assert required_raise(restored) == raise_by
    # The same number through the declared, typed attribute; errors not raised by check()
    # have none.
    assert (info.value.required_raise, short.value.required_raise) == (raise_by, raise_by)
    assert restored.required_raise == raise_by
    assert ChunkTooLargeError(1, 1).required_raise is None
    assert BudgetExceededError(1, 0, account=READ_SCRATCH).required_raise is None


def one_element_case(chunk_bytes: int, side: int) -> tuple[ReadCost, CostInputs]:
    """One element of a ``(2 side, 2 side)`` float64 dataset in ``(side, side)`` gzip chunks of
    ``chunk_bytes``: no selection is smaller, so only the chunk decides what memory it needs."""
    norm = normalize_selection((0, slice(0, 1)), (2 * side, 2 * side))
    plan = plan_chunk_blocks(norm, (side, side), 8)
    inputs = CostInputs(
        layout="chunked",
        file_itemsize=8,
        mem_itemsize=8,
        chunk_bytes=chunk_bytes,
        filtered=True,
        rdcc_bytes=MiB,
        vlen_bytes_per_element=0,
        needs_conversion=False,
    )
    return estimate(plan, norm.out_shape, inputs, direct=False), inputs


@pytest.mark.parametrize(
    ("chunk_bytes", "side", "total"),
    [
        (2 * GiB, 16_384, 2 * GiB),  # the default budget of every machine with 8 GB of RAM or more
        (2 * GiB, 16_384, 3 * GiB),
        (128 * MiB, 4096, 130 * MiB),
        (128 * MiB, 4096, 200 * MiB),
        (128 * MiB, 4096, 256 * MiB),  # 256 MiB decode + 8 KiB block + 8 B output
    ],
)
def test_chunk_whose_decode_exceeds_the_budget_is_too_large(
    chunk_bytes: int, side: int, total: int
) -> None:
    """A filtered chunk that bypasses the cache needs twice its size to decode: when that does
    not fit in the whole budget, selecting less cannot help, so it is "Chunk too large"."""
    cost, inputs = one_element_case(chunk_bytes, side)
    assert cost.decompress_bytes == 2 * chunk_bytes
    with pytest.raises(ChunkTooLargeError) as info:
        check(cost, inputs, MemoryBudget(total=total))
    assert (info.value.chunk_bytes, info.value.budget_bytes) == (chunk_bytes, total)
    assert info.value.detail == cost.describe()  # names the decode size
    raise_by = required_raise(info.value)
    assert raise_by == cost.peak - total
    check(cost, inputs, MemoryBudget(total=total), allow_temporary_budget=raise_by)


def test_decode_that_does_not_fit_what_is_free_gets_the_decode_hint() -> None:
    cost, inputs = one_element_case(128 * MiB, 4096)  # 256 MiB to decode one chunk
    budget = MemoryBudget(total=1 * GiB)
    held = budget.reserve(BLOCK_CACHE, 900 * MiB, borrow=True)  # 124 MiB left
    with pytest.raises(BudgetExceededError) as info:
        check(cost, inputs, budget)
    assert info.value.hint == DECODE_HINT  # selecting fewer rows cannot help
    assert required_raise(info.value) == cost.peak - 124 * MiB
    held.release()
    check(cost, inputs, budget)
    # a peak driven by the output, not the decode, keeps the usual hint
    big = estimate(chunked_plan(), (2_500, 250), chunked_inputs(), direct=False)
    with pytest.raises(BudgetExceededError) as output:
        check(big, chunked_inputs(), MemoryBudget(total=7 * MiB))
    assert output.value.hint == OUTPUT_HINT


def test_refusals_for_work_carry_no_raise() -> None:
    cost = estimate(chunked_plan(), (2_500, 250), chunked_inputs(), direct=False)
    with pytest.raises(ReadTooExpensiveError) as info:
        check(cost, chunked_inputs(), MemoryBudget(total=8 * MiB), max_total_work=1)
    assert required_raise(info.value) is None
    assert required_raise(ValueError("x")) is None
    with pytest.raises(BudgetExceededError) as fits_after_raise:
        check(cost, chunked_inputs(), MemoryBudget(total=4 * MiB))
    assert required_raise(fits_after_raise.value) == cost.peak - 4 * MiB


def test_output_larger_than_headroom() -> None:
    cost = estimate(chunked_plan(), (2_500, 250), chunked_inputs(), direct=False)
    budget = MemoryBudget(total=8 * MiB)
    held = budget.reserve(BLOCK_CACHE, 4 * MiB, borrow=True)  # 4,194,304 left < 5,000,000
    with pytest.raises(BudgetExceededError) as info:
        check(cost, chunked_inputs(), budget)
    held.release()
    err = info.value
    assert (err.needed, err.available, err.account) == (5_000_000, 4 * MiB, READ_SCRATCH)
    assert (
        err.hint
        == OUTPUT_HINT
        == "Select fewer rows or columns, or raise the memory budget in Settings."
    )
    assert err.detail == cost.describe()


def test_small_read_refused_for_memory_others_hold_does_not_blame_the_selection() -> None:
    """An 8-byte read refused because other holders use the whole budget gets the default hint:
    selecting fewer rows or columns cannot help."""
    budget = MemoryBudget(total=64 * MiB)
    held = budget.reserve(PLOT_BUFFERS, 64 * MiB, borrow=True)
    norm = normalize_selection((0,), (1_000,))
    plan = plan_slab_blocks(norm, 8)
    inputs = slab_inputs(file_itemsize=8, mem_itemsize=8)
    cost = estimate(plan, norm.out_shape, inputs, direct=False)
    assert cost.output_bytes == 8
    with pytest.raises(BudgetExceededError) as info:
        check(cost, inputs, budget)
    assert (info.value.needed, info.value.available) == (8, 0)
    assert info.value.hint == BUDGET_HINT
    assert required_raise(info.value) == cost.peak
    # The peak check: the output fits what is free, the conversion buffer never can.
    held.release()
    held = budget.reserve(PLOT_BUFFERS, 64 * MiB - 512, borrow=True)
    converting = replace(inputs, needs_conversion=True)
    cost = estimate(plan, norm.out_shape, converting, direct=False)
    with pytest.raises(BudgetExceededError) as peak:
        check(cost, converting, budget)
    assert (peak.value.needed, peak.value.hint) == (cost.peak, BUDGET_HINT)
    held.release()
    check(cost, converting, budget)


def test_output_check_comes_before_the_peak_check() -> None:
    cost = estimate(chunked_plan(), (2_500, 250), chunked_inputs(), direct=False)
    with pytest.raises(BudgetExceededError) as info:
        check(cost, chunked_inputs(), MemoryBudget(total=4 * MiB))
    assert info.value.needed == cost.output_bytes  # not cost.peak


def test_peak_larger_than_headroom() -> None:
    cost = estimate(chunked_plan(), (2_500, 250), chunked_inputs(), direct=False)
    budget = MemoryBudget(total=7 * MiB)  # 7,340,032 >= output 5,000,000 but < peak 7,400,000
    with pytest.raises(BudgetExceededError) as info:
        check(cost, chunked_inputs(), budget)
    err = info.value
    assert (err.needed, err.available, err.account) == (7_400_000, 7 * MiB, READ_SCRATCH)
    check(cost, chunked_inputs(), budget, allow_temporary_budget=60_000)  # 7,400,032 fits


def test_read_too_expensive_only_after_memory_fits() -> None:
    cost = estimate(chunked_plan(), (2_500, 250), chunked_inputs(), direct=False)
    budget = MemoryBudget(total=8 * MiB)
    # total_work (12.7 MB) exceeds the whole budget, but peak fits: the read proceeds
    assert cost.total_work > budget.total >= cost.peak
    check(cost, chunked_inputs(), budget)
    check(cost, chunked_inputs(), budget, max_total_work=cost.total_work)
    with pytest.raises(ReadTooExpensiveError) as info:
        check(cost, chunked_inputs(), budget, max_total_work=10_000_000)
    err = info.value
    assert (err.total_work, err.limit) == (12_700_000, 10_000_000)
    assert err.detail == cost.describe()
    # memory refusals win over the work limit
    with pytest.raises(BudgetExceededError):
        check(cost, chunked_inputs(), MemoryBudget(total=4 * MiB), max_total_work=1)


def test_all_refusals_are_tinyh5_errors() -> None:
    for error in (ChunkTooLargeError, BudgetExceededError, ReadTooExpensiveError):
        assert issubclass(error, TinyH5Error)


# --------------------------------------------------------------------------- describe


def test_describe_matches_the_documented_example() -> None:
    cost = ReadCost(
        output_bytes=4 * MiB,
        block_bytes=2 * MiB,
        decompress_bytes=6 * MiB,
        conversion_bytes=0,
        rdcc_bytes=8 * MiB,
        chunk_bytes=3 * MiB,
        n_blocks=3,
        n_chunks=12,
        read_bytes=36 * MiB,
        approximate=False,
    )
    assert cost.describe() == (
        "needs 12.0 MB: output 4.0 MB, block 2.0 MB, decode 6.0 MB; "
        "3 blocks, 12 chunks, total work 48.0 MB"
    )


def test_describe_estimates() -> None:
    cost = estimate(
        chunked_plan(), (2_500, 250), chunked_inputs(needs_conversion=True), direct=False
    )
    assert cost.describe() == (
        "needs 8.1 MB: output 4.8 MB, block 781 KB, decode 1.5 MB, conversion 1.0 MB; "
        "9 blocks, 9 chunks, total work 12.1 MB"
    )
    direct = estimate(stepped_slab_plan(), (15, 4), slab_inputs("virtual"), direct=True)
    assert direct.describe() == "needs about 240 B: output 240 B; 15 blocks, total work 67.4 KB"
    one = estimate(
        plan_slab_blocks(normalize_selection(3, (10,)), 8),
        (),
        slab_inputs(mem_itemsize=8, file_itemsize=8),
        direct=True,
    )
    assert one.describe() == "needs 8 B: output 8 B; 1 block, total work 88 B"
    huge = estimate(
        plan_chunk_blocks(normalize_selection(None, (10**10,)), (1024,), 8),
        (10**10,),
        chunked_inputs(chunk_bytes=8 * 1024),
        direct=False,
    )
    assert huge.describe().endswith("; 9.8e6 blocks, 9.8e6 chunks, total work 149 GB")

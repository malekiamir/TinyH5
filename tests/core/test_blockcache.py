"""Tests for tinyh5.core.blockcache: LRU order, byte accounting against the budget, eviction
under account and total pressure, invalidation, budget-driven trims, re-entrancy and threads.

Sizes are mostly passed explicitly (``nbytes=``) so the accounting is exact and no large
arrays are allocated; tests of the default use real arrays.
"""

from __future__ import annotations

import dataclasses
import gc
import random
import threading
import time
import tracemalloc
import weakref
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

import numpy as np
import pytest

from tinyh5.core.blockcache import ENTRY_OVERHEAD, BlockCache, BlockKey, CacheStats
from tinyh5.core.budget import (
    BLOCK_CACHE,
    DEFAULT_SHARES,
    READ_SCRATCH,
    WORKER,
    BudgetSnapshot,
    MemoryBudget,
)
from tinyh5.core.util import MiB, measure_object_bytes

TOTAL = 10_000_000  # block_cache limit: int(10_000_000 * 0.40) == 4_000_000


@dataclasses.dataclass(frozen=True, slots=True)
class FakeFileKey:
    """Stands in for filehandle.FileKey: the cache only needs a hashable file identity."""

    path: str
    inode: int


F1 = FakeFileKey("/data/one.h5", 1)
F2 = FakeFileKey("C:\\data\\two.h5", 2)  # a Windows path is just part of an opaque identity
DTYPE = repr(np.dtype("float64"))


def key(
    i: int,
    *,
    file: Hashable = F1,
    path: str = "/d",
    generation: int = 0,
    fields: tuple[str, ...] | None = None,
) -> BlockKey:
    """Block ``i`` of a 2-D dataset: rows [10 i, 10 i + 10), columns [0, 4)."""
    return BlockKey(file, path, (10 * i, 0), (10 * i + 10, 4), fields, DTYPE, generation)


def tiny() -> np.ndarray[Any, Any]:
    return np.zeros(1)


def writeable(array: np.ndarray[Any, Any]) -> bool:
    return bool(array.flags.writeable)


def lru_keys(cache: BlockCache) -> list[BlockKey]:
    """Keys from least to most recently used."""
    cache._begin()
    try:
        return list(cache._entries)
    finally:
        cache._end()


def check(cache: BlockCache, budget: MemoryBudget, *, within_limit: bool = True) -> None:
    """The cache's internal structures agree with each other and with the budget."""
    assert cache._audit() == []
    stats = cache.stats
    assert stats.bytes == cache.bytes_used == budget.used(BLOCK_CACHE)
    assert stats.entries == len(cache) == len(lru_keys(cache))
    if within_limit:
        assert stats.bytes <= budget.limit(BLOCK_CACHE)


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(total=TOTAL)


# ---------------------------------------------------------------------- keys and construction
def test_block_key_normalizes_coordinates_to_python_ints() -> None:
    a = BlockKey(
        F1,
        "/d",
        (np.int64(10**10), np.uint32(5)),  # type: ignore[arg-type]
        [np.int64(10**10 + 7), 9],  # type: ignore[arg-type]
        ["x", "y"],  # type: ignore[arg-type]
        DTYPE,
        np.int64(3),  # type: ignore[arg-type]
    )
    b = BlockKey(F1, "/d", (10**10, 5), (10**10 + 7, 9), ("x", "y"), DTYPE, 3)
    assert a == b
    assert hash(a) == hash(b)
    assert all(type(v) is int for v in a.start + a.stop)
    assert type(a.generation) is int
    assert a.stop == (10**10 + 7, 9)
    assert a.fields == ("x", "y")
    huge = BlockKey(F1, "/d", (2**70,), (2**70 + 1,), None, DTYPE, 0)
    assert huge.stop[0] - huge.start[0] == 1
    scalar = BlockKey(F1, "/s", (), (), None, DTYPE, 0)  # 0-d dataset
    assert scalar.start == scalar.stop == ()
    variants = {
        b,
        dataclasses.replace(b, generation=4),
        dataclasses.replace(b, fields=None),
        dataclasses.replace(b, dtype=repr(np.dtype(">f8"))),
        dataclasses.replace(b, file=F2),
    }
    assert len(variants) == 5
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.path = "/e"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"stop": (1,)}, ValueError, "different lengths"),
        ({"start": (0.5, 0)}, TypeError, "integer"),
        ({"fields": "xy"}, TypeError, "tuple of field names"),
        ({"fields": ("x", 1)}, TypeError, "str names"),
        ({"dtype": np.dtype("f8")}, TypeError, "repr of the memory dtype"),
        ({"path": b"/d"}, TypeError, "path must be a str"),
        ({"file": ["not", "hashable"]}, TypeError, "hashable"),
    ],
)
def test_block_key_rejects_malformed_fields(
    kwargs: dict[str, Any], error: type[Exception], match: str
) -> None:
    fields: dict[str, Any] = {
        "file": F1,
        "path": "/d",
        "start": (0, 0),
        "stop": (1, 1),
        "fields": None,
        "dtype": DTYPE,
        "generation": 0,
    }
    fields.update(kwargs)
    with pytest.raises(error, match=match):
        BlockKey(**fields)


@pytest.mark.parametrize("fraction", [0.0, -0.25, 1.5, float("nan")])
def test_max_entry_fraction_must_be_in_unit_interval(budget: MemoryBudget, fraction: float) -> None:
    with pytest.raises(ValueError, match="max_entry_fraction"):
        BlockCache(budget, max_entry_fraction=fraction)


def test_constructor_rejects_unknown_account_and_negative_overhead(budget: MemoryBudget) -> None:
    with pytest.raises(ValueError, match="unknown budget account"):
        BlockCache(budget, account="nope")
    with pytest.raises(ValueError, match="entry_overhead"):
        BlockCache(budget, entry_overhead=-1)


# ---------------------------------------------------------------------- LRU behaviour
def test_lru_order_and_promotion_on_get(budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    unit = budget.limit(BLOCK_CACHE) // 4  # four entries fill the account exactly
    for i in range(4):
        assert cache.put(key(i), tiny(), nbytes=unit)
    assert lru_keys(cache) == [key(0), key(1), key(2), key(3)]
    assert cache.get(key(0)) is not None
    assert cache.get(key(2)) is not None
    assert lru_keys(cache) == [key(1), key(3), key(0), key(2)]

    assert cache.put(key(4), tiny(), nbytes=unit)  # evicts the LRU entry, key(1)
    assert key(1) not in cache
    assert lru_keys(cache) == [key(3), key(0), key(2), key(4)]
    assert cache.put(key(5), tiny(), nbytes=unit)  # then key(3)
    assert lru_keys(cache) == [key(0), key(2), key(4), key(5)]

    # Membership tests and misses neither promote nor reorder.
    assert key(0) in cache
    assert "not a key" not in cache
    assert cache.get(key(99)) is None
    assert lru_keys(cache) == [key(0), key(2), key(4), key(5)]
    assert cache.stats.evictions == 2
    assert "entries=4" in repr(cache)
    check(cache, budget)


@pytest.mark.parametrize("overhead", [0, ENTRY_OVERHEAD])
def test_random_sequence_matches_an_lru_model(overhead: int) -> None:
    """After every operation of a long random sequence the cache equals a reference LRU model:
    same keys in the same order, same counters, bytes == budget usage <= the account limit."""
    rng = random.Random(20261031 + overhead)
    budget = MemoryBudget(total=TOTAL)
    cache = BlockCache(budget, entry_overhead=overhead)
    model: OrderedDict[BlockKey, int] = OrderedDict()
    expected: Counter[str] = Counter()
    limit = budget.limit(BLOCK_CACHE)
    files = [FakeFileKey(f"/data/f{i}.h5", i) for i in range(3)]
    paths = ["/a", "/b", "/c"]

    def evict_model_to(target: int) -> int:
        evicted = 0
        while model and sum(model.values()) > target:
            model.popitem(last=False)
            evicted += 1
        expected["evictions"] += evicted
        return evicted

    for _ in range(4000):
        f, p = rng.choice(files), rng.choice(paths)
        row = rng.randrange(6) * 100
        k = BlockKey(f, p, (row, 0), (row + 100, 7), None, DTYPE, rng.randrange(2))
        op = rng.random()
        if op < 0.55:
            size = rng.choice([0, rng.randrange(1, limit // 3)])
            cost = size + overhead
            stored = cache.put(k, tiny(), nbytes=size)
            if cost > limit * 0.25:
                expected["rejected"] += 1
                assert not stored
            else:
                model.pop(k, None)
                evict_model_to(limit - cost)
                model[k] = cost
                expected["inserts"] += 1
                assert stored
        elif op < 0.80:
            got = cache.get(k)
            if k in model:
                model.move_to_end(k)
                expected["hits"] += 1
                assert got is not None
            else:
                expected["misses"] += 1
                assert got is None
        elif op < 0.85:
            gone = [x for x in model if x.file == f and x.path == p]
            for x in gone:
                del model[x]
            assert cache.invalidate_dataset(f, p) == len(gone)
        elif op < 0.88:
            gone = [x for x in model if x.file == f]
            for x in gone:
                del model[x]
            assert cache.invalidate_file(f) == len(gone)
        elif op < 0.93:
            target = rng.randrange(limit + 1)
            assert cache.trim_to(target) == evict_model_to(target)
        elif op < 0.98:
            budget.set_total(rng.choice([TOTAL, 6_000_000, 14_000_000, 3_000_000]))
            new_limit = budget.limit(BLOCK_CACHE)
            if new_limit < limit:
                evict_model_to(new_limit)
            limit = new_limit
        else:
            cache.clear()
            model.clear()

        assert lru_keys(cache) == list(model)
        assert cache.stats == CacheStats(
            hits=expected["hits"],
            misses=expected["misses"],
            inserts=expected["inserts"],
            evictions=expected["evictions"],
            rejected=expected["rejected"],
            bytes=sum(model.values()),
            entries=len(model),
        )
        assert budget.used(BLOCK_CACHE) == cache.bytes_used <= budget.limit(BLOCK_CACHE)
        assert cache._audit() == []
    assert expected["evictions"] > 50
    assert expected["rejected"] > 50
    assert expected["hits"] > 50


# ---------------------------------------------------------------------- put
def test_oversize_entry_is_rejected_without_touching_the_budget(budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    limit = budget.limit(BLOCK_CACHE)
    assert limit % 4 == 0
    max_entry = limit // 4  # limit * max_entry_fraction
    assert cache.put(key(0), tiny(), nbytes=max_entry // 2)
    before = budget.snapshot()

    writable = np.zeros(4)
    assert not cache.put(key(1), writable, nbytes=max_entry + 1)
    assert not cache.put(key(2), writable, nbytes=10**30)  # huge Python int: no overflow
    assert budget.snapshot() == before
    assert writeable(writable)  # not stored, so not frozen
    assert key(1) not in cache
    assert key(2) not in cache
    stats = cache.stats
    assert (stats.rejected, stats.evictions, stats.entries) == (2, 0, 1)

    # An oversize re-put of an existing key leaves the cached entry alone.
    old = cache.get(key(0))
    assert not cache.put(key(0), np.zeros(1), nbytes=max_entry + 1)
    assert cache.get(key(0)) is old
    assert budget.snapshot() == before

    assert cache.put(key(3), tiny(), nbytes=max_entry)  # "larger than" the fraction: equal fits
    check(cache, budget)


def test_custom_max_entry_fraction(budget: MemoryBudget) -> None:
    cache = BlockCache(budget, max_entry_fraction=1.0)
    limit = budget.limit(BLOCK_CACHE)
    assert cache.put(key(0), tiny(), nbytes=limit)  # one entry may fill the account
    assert not cache.put(key(1), tiny(), nbytes=limit + 1)
    assert cache.put(key(2), tiny(), nbytes=limit // 2)  # evicts key(0)
    assert lru_keys(cache) == [key(2)]
    check(cache, budget)


def test_oversize_rule_is_exact_for_decimal_fractions_and_huge_limits() -> None:
    budget = MemoryBudget(total=TOTAL)
    cache = BlockCache(budget, max_entry_fraction=0.3)
    thirty_percent = budget.limit(BLOCK_CACHE) * 3 // 10  # exactly 1,200,000
    assert cache.put(key(0), tiny(), nbytes=thirty_percent)
    assert not cache.put(key(1), tiny(), nbytes=thirty_percent + 1)

    huge = MemoryBudget(total=10**300)  # sizes far beyond float precision
    big = BlockCache(huge)
    largest = huge.limit(BLOCK_CACHE) // 4  # the largest size not above limit * 0.25
    assert big.put(key(0), tiny(), nbytes=largest)
    assert not big.put(key(1), tiny(), nbytes=largest + 1)
    assert huge.used(BLOCK_CACHE) == big.bytes_used == largest
    big.clear()


def test_reput_replaces_the_entry_and_fixes_accounting(budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    first = np.arange(1000.0)
    second = np.arange(10.0)
    assert cache.put(key(0), first)  # nbytes defaults to array.nbytes
    assert cache.bytes_used == 8000
    assert cache.put(key(1), np.zeros(5))
    assert cache.put(key(0), second)
    assert cache.get(key(0)) is second
    assert cache.bytes_used == 80 + 40 == budget.used(BLOCK_CACHE)
    assert len(cache) == 2
    assert lru_keys(cache) == [key(1), key(0)]  # the replacement is most recently used

    assert cache.put(key(0), second)  # the same object again
    assert cache.bytes_used == 120
    stats = cache.stats
    assert (stats.inserts, stats.evictions, stats.rejected) == (4, 0, 0)
    check(cache, budget)


def test_put_evicts_own_entries_or_rejects_when_another_account_exhausted_the_total(
    budget: MemoryBudget,
) -> None:
    cache = BlockCache(budget)
    unit = budget.limit(BLOCK_CACHE) // 8
    for i in range(3):
        assert cache.put(key(i), tiny(), nbytes=unit)

    # READ_SCRATCH borrows everything left of the total; the cache account itself has room.
    assert budget.try_reserve(READ_SCRATCH, budget.available(), borrow=True)
    assert budget.available() == 0
    assert budget.limit(BLOCK_CACHE) - budget.used(BLOCK_CACHE) >= 5 * unit

    assert cache.put(key(3), tiny(), nbytes=unit)  # makes room by evicting key(0)
    assert lru_keys(cache) == [key(1), key(2), key(3)]
    assert cache.put(key(4), tiny(), nbytes=2 * unit)  # needs two evictions
    assert lru_keys(cache) == [key(3), key(4)]
    assert budget.used() == budget.total
    assert cache.stats.evictions == 3

    # Another account forces usage past the total: evicting everything is not enough.
    assert budget.try_reserve(READ_SCRATCH, 3 * unit, force=True)
    assert not cache.put(key(5), tiny(), nbytes=unit)
    assert len(cache) == 0
    assert budget.used(BLOCK_CACHE) == 0
    # An already empty cache rejects at once.
    assert not cache.put(key(6), tiny(), nbytes=1)
    stats = cache.stats
    assert (stats.evictions, stats.rejected, stats.inserts) == (5, 2, 5)
    check(cache, budget)

    budget.release(READ_SCRATCH, budget.used(READ_SCRATCH))
    assert cache.put(key(7), tiny(), nbytes=unit)
    check(cache, budget)


def test_stored_arrays_are_read_only_and_returned_as_is(budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    big_endian = np.arange(12, dtype=">i4").reshape(3, 4)
    assert writeable(big_endian)
    assert cache.put(key(0), big_endian)
    assert not writeable(big_endian)
    got = cache.get(key(0))
    assert got is big_endian
    assert got.dtype == np.dtype(">i4")  # stored as handed over, byte order untouched
    with pytest.raises(ValueError, match="read-only"):
        got[0, 0] = 5

    empty = np.empty((0, 5))
    scalar = np.array(2.5)
    assert cache.put(key(1), empty)  # zero bytes is a valid entry
    assert cache.put(key(2), scalar)
    assert cache.get(key(1)) is empty
    assert cache.get(key(2)) is scalar
    assert cache.bytes_used == big_endian.nbytes + 0 + 8

    base = np.zeros(10)
    view = base[2:5]
    assert cache.put(key(3), view)
    assert not writeable(view)
    assert writeable(base)  # only the stored object is frozen
    check(cache, budget)


def test_explicit_nbytes_is_what_gets_accounted(budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    strings = np.array(["a" * 100, "b" * 2000, "ü" * 10, b"\xff\xfe"], dtype=object)
    measured = measure_object_bytes(strings)
    assert measured > strings.nbytes
    assert cache.put(key(0), strings, nbytes=measured)
    assert cache.bytes_used == measured == budget.used(BLOCK_CACHE)

    assert cache.put(key(1), np.zeros(2), nbytes=np.int64(123))  # type: ignore[arg-type]
    assert cache.bytes_used == measured + 123
    assert type(cache.bytes_used) is int

    with pytest.raises(TypeError, match="integer"):
        cache.put(key(2), np.zeros(2), nbytes=12.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="negative"):
        cache.put(key(2), np.zeros(2), nbytes=-1)
    with pytest.raises(TypeError, match="numpy arrays"):
        cache.put(key(2), [1, 2, 3])  # type: ignore[arg-type]
    assert cache.stats.rejected == 0  # argument errors are not rejections
    check(cache, budget)


def test_entry_overhead_is_added_to_every_entry(budget: MemoryBudget) -> None:
    cache = BlockCache(budget, entry_overhead=ENTRY_OVERHEAD)
    assert cache.put(key(0), np.zeros(10))
    assert cache.put(key(1), np.empty((0, 3)))
    assert cache.bytes_used == 80 + 2 * ENTRY_OVERHEAD == budget.used(BLOCK_CACHE)
    max_entry = budget.limit(BLOCK_CACHE) // 4
    # The oversize rule applies to the accounted size.
    assert not cache.put(key(2), tiny(), nbytes=max_entry - ENTRY_OVERHEAD + 1)
    assert cache.put(key(2), tiny(), nbytes=max_entry - ENTRY_OVERHEAD)
    check(cache, budget)


def test_entry_overhead_covers_the_measured_bookkeeping() -> None:
    """ENTRY_OVERHEAD must bound what the cache really allocates per entry beyond the data
    (2-D grid blocks with large coordinates; measured ~700 bytes here)."""
    cache = BlockCache(MemoryBudget(total=1 << 50))
    file = FakeFileKey("/data/some/longer/path/file.h5", 7)
    n = 10_000
    gc.collect()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        for i in range(n):
            start = (1_000_000 + i, 2_000_000 + i)
            stop = tuple(v + 1000 for v in start)
            k = BlockKey(file, "/group/dataset", start, stop, None, repr(np.dtype("f8")), 1)
            cache.put(k, np.empty(1))
        after, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    per_entry = (after - before) / n - 8  # minus the 8-byte payload
    assert 300 < per_entry <= ENTRY_OVERHEAD
    cache.clear()


# ---------------------------------------------------------------------- removal
def test_invalidate_removes_exactly_the_matching_entries(budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    sizes: dict[BlockKey, int] = {}
    layout = {(F1, "/a"): 3, (F1, "/b"): 2, (F2, "/a"): 4}
    for (file, path), count in layout.items():
        for i in range(count):
            k = key(i, file=file, path=path)
            sizes[k] = 1000 + 10 * len(sizes)
            assert cache.put(k, tiny(), nbytes=sizes[k])
    older = key(0, file=F1, path="/a", generation=1)
    sizes[older] = 7
    assert cache.put(older, tiny(), nbytes=7)
    assert budget.used(BLOCK_CACHE) == sum(sizes.values())

    # An equal (not identical) file key matches; all generations of the dataset go.
    removed = cache.invalidate_dataset(FakeFileKey("/data/one.h5", 1), "/a")
    assert removed == 4
    remaining = {k: s for k, s in sizes.items() if not (k.file == F1 and k.path == "/a")}
    assert set(lru_keys(cache)) == set(remaining)
    assert budget.used(BLOCK_CACHE) == sum(remaining.values())
    assert cache.invalidate_dataset(F1, "/a") == 0
    assert cache.invalidate_dataset(F1, "/missing") == 0
    assert cache.invalidate_dataset(FakeFileKey("/nope.h5", 9), "/a") == 0

    assert cache.invalidate_file(F2) == 4
    assert set(lru_keys(cache)) == {key(0, path="/b"), key(1, path="/b")}
    assert budget.used(BLOCK_CACHE) == sizes[key(0, path="/b")] + sizes[key(1, path="/b")]
    assert cache.invalidate_file(F2) == 0
    assert cache.invalidate_file(F1) == 2
    assert len(cache) == 0
    assert budget.used(BLOCK_CACHE) == 0
    assert cache.stats.evictions == 0  # invalidation is not eviction
    check(cache, budget)


class CountingFile:
    """A file identity that counts equality comparisons."""

    eq_calls = 0

    def __init__(self, ident: int) -> None:
        self.ident = ident

    def __hash__(self) -> int:
        return hash(("CountingFile", self.ident))

    def __eq__(self, other: object) -> bool:
        CountingFile.eq_calls += 1
        return isinstance(other, CountingFile) and other.ident == self.ident


def test_invalidation_touches_only_the_matching_entries(budget: MemoryBudget) -> None:
    """Invalidation goes through the per-file and per-dataset indexes: its cost depends on the
    entries removed, not on the cache size (a scan would compare ~1500 file identities)."""
    cache = BlockCache(budget)
    files = [CountingFile(i) for i in range(300)]
    for file in files:
        for i in range(5):
            k = BlockKey(file, f"/d{i % 2}", (i,), (i + 1,), None, DTYPE, 0)
            assert cache.put(k, tiny(), nbytes=1)
    assert len(cache) == 1500

    CountingFile.eq_calls = 0
    assert cache.invalidate_dataset(CountingFile(123), "/d0") == 3
    assert CountingFile.eq_calls <= 2
    CountingFile.eq_calls = 0
    assert cache.invalidate_file(CountingFile(123)) == 2
    assert CountingFile.eq_calls <= 2
    assert len(cache) == 1495
    check(cache, budget)


def test_trim_to_evicts_lru_until_under_the_limit(budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    for i, size in enumerate([100, 200, 300, 400]):
        assert cache.put(key(i), tiny(), nbytes=size)
    assert cache.get(key(0)) is not None  # LRU order: 1, 2, 3, 0
    assert cache.trim_to(10**30) == 0
    assert cache.trim_to(1000) == 0  # already exactly at the limit
    assert cache.trim_to(999) == 1
    assert lru_keys(cache) == [key(2), key(3), key(0)]
    assert cache.bytes_used == 800
    assert cache.trim_to(150) == 2
    assert lru_keys(cache) == [key(0)]
    assert cache.trim_to(-5) == 1  # a negative limit means "empty"
    assert cache.trim_to(0) == 0
    assert cache.stats.evictions == 4
    assert budget.used(BLOCK_CACHE) == 0
    check(cache, budget)


def test_clear_returns_the_account_to_zero(budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    for i in range(10):
        assert cache.put(key(i), np.arange(100.0))
    assert budget.used(BLOCK_CACHE) == 8000
    assert budget.try_reserve(READ_SCRATCH, 12345)
    cache.clear()
    assert budget.used(BLOCK_CACHE) == 0
    assert len(cache) == 0
    assert cache.bytes_used == 0
    assert budget.used() == 12345  # other accounts are untouched
    stats = cache.stats
    assert (stats.inserts, stats.evictions) == (10, 0)  # counters survive clear()
    cache.clear()
    assert cache.put(key(0), np.zeros(3))
    check(cache, budget)


# ---------------------------------------------------------------------- budget changes
def test_shrinking_the_budget_trims_through_the_listener() -> None:
    budget = MemoryBudget(total=TOTAL)
    cache = BlockCache(budget)
    unit = 400_000
    for i in range(10):
        assert cache.put(key(i), tiny(), nbytes=unit)  # 4,000,000: exactly full
    assert cache.get(key(0)) is not None
    assert cache.get(key(1)) is not None

    budget.set_total(5_000_000)  # limit 2,000,000
    assert lru_keys(cache) == [key(7), key(8), key(9), key(0), key(1)]
    assert cache.stats.evictions == 5
    check(cache, budget)

    budget.set_total(20_000_000)  # growing never evicts
    assert len(cache) == 5
    shares = dict(DEFAULT_SHARES)
    shares[WORKER] += shares[BLOCK_CACHE] - 0.05
    shares[BLOCK_CACHE] = 0.05  # limit 1,000,000
    budget.set_shares(shares)
    assert lru_keys(cache) == [key(0), key(1)]
    assert cache.stats.evictions == 8
    check(cache, budget)


def test_close_unsubscribes_from_the_budget() -> None:
    budget = MemoryBudget(total=TOTAL)
    listeners_before = len(budget._listeners)
    cache = BlockCache(budget)
    assert len(budget._listeners) == listeners_before + 1
    for i in range(10):
        assert cache.put(key(i), tiny(), nbytes=400_000)

    cache.close()
    assert len(budget._listeners) == listeners_before
    budget.set_total(5_000_000)  # no longer followed: nothing is trimmed
    cache._on_budget_change()  # a notification already in flight is ignored as well
    assert len(cache) == 10
    assert cache.stats.evictions == 0
    cache.close()  # idempotent

    # Still a working cache: a put respects the new limit through the reservation.
    assert cache.put(key(10), tiny(), nbytes=400_000)
    assert budget.used(BLOCK_CACHE) == cache.bytes_used <= budget.limit(BLOCK_CACHE)
    cache.clear()
    assert budget.used(BLOCK_CACHE) == 0
    check(cache, budget)


def test_dropping_an_unclosed_cache_returns_its_bytes_and_its_listener() -> None:
    budget = MemoryBudget(total=TOTAL)
    listeners_before = len(budget._listeners)
    cache = BlockCache(budget)
    for i in range(5):
        assert cache.put(key(i), np.arange(10.0))
    assert budget.used(BLOCK_CACHE) == 400
    ref = weakref.ref(cache)
    del cache
    gc.collect()
    assert ref() is None
    assert budget.used(BLOCK_CACHE) == 0
    assert len(budget._listeners) == listeners_before


def test_stats_counters_are_exact(budget: MemoryBudget) -> None:
    cache = BlockCache(budget)
    unit = budget.limit(BLOCK_CACHE) // 4
    assert cache.stats == CacheStats(0, 0, 0, 0, 0, 0, 0)
    assert cache.get(key(0)) is None  # miss
    assert cache.put(key(0), tiny(), nbytes=unit)
    assert cache.put(key(1), tiny(), nbytes=unit)
    assert cache.get(key(0)) is not None  # hit
    assert cache.get(key(0)) is not None  # hit
    assert cache.get(key(5)) is None  # miss
    assert key(1) in cache  # neither hit nor miss
    assert cache.stats == CacheStats(2, 2, 2, 0, 0, 2 * unit, 2)
    assert not cache.put(key(2), tiny(), nbytes=unit + 1)  # rejected: oversize
    assert cache.put(key(0), tiny(), nbytes=unit)  # replacement: an insert, not an eviction
    assert cache.put(key(2), tiny(), nbytes=unit)
    assert cache.put(key(3), tiny(), nbytes=unit)  # full now
    assert cache.put(key(4), tiny(), nbytes=unit)  # evicts key(1)
    assert cache.stats == CacheStats(2, 2, 6, 1, 1, 4 * unit, 4)
    assert cache.invalidate_dataset(F1, "/d") == 4  # not counted as evictions
    assert cache.stats == CacheStats(2, 2, 6, 1, 1, 0, 0)
    check(cache, budget)


# ---------------------------------------------------------------------- re-entrancy
def run_with_timeout(target: Callable[[], object], timeout: float) -> list[Exception]:
    """Run ``target`` in a daemon thread; fail the test if it does not finish in time."""
    errors: list[Exception] = []

    def wrapper() -> None:
        try:
            target()
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=wrapper, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "operation did not finish: deadlock?"
    return errors


@pytest.mark.timeout(120)
def test_puts_crossing_notification_steps_never_deadlock() -> None:
    """Sizes of 1-3 % of the total make almost every put (and its evictions) cross a 1 % step,
    so listeners fire re-entrantly from inside put() on the putting thread."""
    budget = MemoryBudget(total=TOTAL)
    cache = BlockCache(budget)
    seen: list[tuple[int, int]] = []

    def nosy_listener(_snapshot: BudgetSnapshot) -> None:
        seen.append((cache.bytes_used, len(cache)))
        cache.get(key(0))
        _ = key(1) in cache
        _ = cache.stats

    unsubscribe = budget.add_listener(nosy_listener)
    step = budget.total // 100

    def run() -> None:
        rng = random.Random(5)
        for i in range(3000):
            cache.put(key(i % 60), tiny(), nbytes=rng.randrange(step, 3 * step))

    assert run_with_timeout(run, 60) == []
    assert len(seen) > 1000
    unsubscribe()
    check(cache, budget)


@pytest.mark.timeout(120)
def test_concurrent_puts_and_budget_changes_never_deadlock() -> None:
    """Four threads put while a fifth keeps changing the total; a listener reads the cache."""
    budget = MemoryBudget(total=TOTAL)
    cache = BlockCache(budget)

    def reader(_snapshot: BudgetSnapshot) -> None:
        cache.get(key(0))
        _ = cache.stats

    budget.add_listener(reader)
    step = budget.total // 100
    done = threading.Event()
    errors: list[Exception] = []

    def putter(seed: int) -> None:
        rng = random.Random(seed)
        try:
            for i in range(2000):
                k = key(i % 40, path=f"/p{seed}")
                cache.put(k, tiny(), nbytes=rng.randrange(step, 3 * step))
        except Exception as exc:
            errors.append(exc)

    def churn() -> None:
        rng = random.Random(1)
        try:
            while not done.is_set():
                budget.set_total(rng.choice([TOTAL, TOTAL // 2, 2 * TOTAL]))
                time.sleep(0.0005)
        except Exception as exc:
            errors.append(exc)

    churner = threading.Thread(target=churn, daemon=True)
    putters = [threading.Thread(target=putter, args=(s,), daemon=True) for s in range(4)]
    churner.start()
    for t in putters:
        t.start()
    for t in putters:
        t.join(60)
    done.set()
    churner.join(10)
    assert not any(t.is_alive() for t in [*putters, churner]), "deadlock"
    assert errors == []
    check(cache, budget)


def test_reentrant_put_of_the_same_key_keeps_accounting() -> None:
    """A listener that puts the very key whose put() is notifying must not leak bytes."""
    budget = MemoryBudget(total=TOTAL)
    cache = BlockCache(budget)
    step = budget.total // 100
    inner = np.ones(3)
    state = {"active": False, "fired": 0}

    def listener(_snapshot: BudgetSnapshot) -> None:
        if state["active"] or state["fired"]:
            return
        state["active"] = True
        try:
            assert cache.put(key(0), inner, nbytes=step // 2)
            state["fired"] += 1
        finally:
            state["active"] = False

    budget.add_listener(listener)
    outer = np.zeros(3)
    assert cache.put(key(0), outer, nbytes=2 * step)  # crosses two steps, so it notifies
    assert state["fired"] == 1
    assert cache.get(key(0)) is outer
    assert cache.bytes_used == 2 * step
    check(cache, budget)


def test_limit_shrinking_during_put_is_applied_before_put_returns() -> None:
    """The budget shrinks while put() is between its reservation and the insert; the trim must
    include the new entry (a trim applied mid-put would leave the cache over its limit)."""
    budget = MemoryBudget(total=TOTAL)
    cache = BlockCache(budget)
    unit = 400_000
    for i in range(9):
        assert cache.put(key(i), tiny(), nbytes=unit)
    armed = [True]

    def shrink_once(_snapshot: BudgetSnapshot) -> None:
        if armed[0]:
            armed[0] = False
            budget.set_total(5_000_000)  # limit 2,000,000

    budget.add_listener(shrink_once)
    assert cache.put(key(9), tiny(), nbytes=unit)
    assert not armed[0]
    assert budget.limit(BLOCK_CACHE) == 2_000_000
    assert lru_keys(cache) == [key(5), key(6), key(7), key(8), key(9)]
    check(cache, budget)


@pytest.mark.timeout(120)
def test_listener_never_blocks_on_the_cache_lock() -> None:
    """A notification delivered while the notifying thread still holds the budget lock, with
    another thread inside put() waiting for that lock, must not deadlock (budget -> cache order
    inversion); the putter applies the new limit when its put finishes."""
    budget = MemoryBudget(total=TOTAL)
    cache = BlockCache(budget)
    unit = 400_000
    for i in range(10):
        assert cache.put(key(i), tiny(), nbytes=unit)
    holding = threading.Event()
    errors: list[Exception] = []

    def holder() -> None:
        try:
            with budget._lock:
                holding.set()
                deadline = time.monotonic() + 10
                while cache._lock.acquire(blocking=False):  # wait for the putter to own it
                    cache._lock.release()
                    assert time.monotonic() < deadline, "putter never took the cache lock"
                    time.sleep(0.001)
                budget.set_total(5_000_000)  # listeners run while this thread holds the lock
        except Exception as exc:
            errors.append(exc)

    def putter() -> None:
        try:
            assert holding.wait(10)
            assert cache.put(key(10), tiny(), nbytes=unit)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=holder, daemon=True), threading.Thread(target=putter)]
    threads[1].daemon = True
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert not any(t.is_alive() for t in threads), "deadlock between cache and budget locks"
    assert errors == []
    assert budget.limit(BLOCK_CACHE) == 2_000_000
    assert key(10) in cache
    check(cache, budget)


# ---------------------------------------------------------------------- threads
@pytest.mark.timeout(180)
def test_eight_threads_keep_every_invariant() -> None:
    budget = MemoryBudget(total=8 * MiB)
    cache = BlockCache(budget)
    files = [FakeFileKey(f"/data/f{i}.h5", i) for i in range(3)]
    paths = ("/a", "/b", "/c")
    max_size = budget.limit(BLOCK_CACHE) // 6
    deadline = time.monotonic() + 2.0
    stop_churn = threading.Event()
    errors: list[Exception] = []
    counts: list[Counter[str]] = [Counter() for _ in range(8)]

    def ident(fi: int, pi: int, b: int) -> int:
        return (fi * 10 + pi) * 100 + b

    def worker(n: int) -> None:
        rng = random.Random(n)
        c = counts[n]
        try:
            while time.monotonic() < deadline:
                fi, pi, b = rng.randrange(3), rng.randrange(3), rng.randrange(24)
                k = BlockKey(
                    files[fi], paths[pi], (64 * b, 0), (64 * b + 64, 8), None, DTYPE, b % 2
                )
                op = rng.random()
                if op < 0.45:
                    arr = np.full(4, ident(fi, pi, b), dtype=np.int64)
                    cache.put(k, arr, nbytes=rng.randrange(1, max_size))
                    c["put"] += 1
                elif op < 0.90:
                    got = cache.get(k)
                    c["get"] += 1
                    if got is not None and (writeable(got) or got[0] != ident(fi, pi, b)):
                        raise AssertionError(f"wrong or writable block for {k}")
                elif op < 0.95:
                    cache.invalidate_dataset(files[fi], paths[pi])
                elif op < 0.98:
                    cache.invalidate_file(files[fi])
                elif op < 0.995:
                    cache.trim_to(rng.randrange(6 * max_size))
                else:
                    cache._begin()  # no other cache operation can be in flight now
                    try:
                        problems = cache._audit()
                        used, mine = budget.used(BLOCK_CACHE), cache._bytes
                    finally:
                        cache._end()
                    if problems or used != mine:
                        raise AssertionError(f"{problems}; budget {used} vs cache {mine}")
                    c["audit"] += 1
        except Exception as exc:
            errors.append(exc)

    def churn() -> None:
        """Budget changes and total pressure from another account, concurrently."""
        rng = random.Random(99)
        try:
            while not stop_churn.is_set():
                budget.set_total(rng.choice([8 * MiB, 5 * MiB, 12 * MiB]))
                n = rng.randrange(1, 2 * MiB)
                if budget.try_reserve(READ_SCRATCH, n, borrow=True):
                    time.sleep(0.001)
                    budget.release(READ_SCRATCH, n)
                time.sleep(0.001)
        except Exception as exc:
            errors.append(exc)

    workers = [threading.Thread(target=worker, args=(n,), daemon=True) for n in range(8)]
    churner = threading.Thread(target=churn, daemon=True)
    churner.start()
    for t in workers:
        t.start()
    for t in workers:
        t.join(60)
    stop_churn.set()
    churner.join(60)
    assert not any(t.is_alive() for t in [*workers, churner]), "a thread hung: deadlock?"
    assert errors == []

    total: Counter[str] = Counter()
    for c in counts:
        total.update(c)
    stats = cache.stats
    assert stats.hits + stats.misses == total["get"]
    assert stats.inserts + stats.rejected == total["put"]
    assert budget.used(READ_SCRATCH) == 0
    check(cache, budget)
    assert total["put"] > 1000
    assert stats.hits > 0
    assert stats.evictions > 0
    assert total["audit"] > 0


def test_audit_reports_corruption(budget: MemoryBudget) -> None:
    """The invariant checker used above is not vacuous."""
    cache = BlockCache(budget)
    assert cache.put(key(0), np.zeros(4))
    cache._bytes += 1
    assert any("bytes counter" in p for p in cache._audit())
    cache._bytes -= 1
    cache._by_file.clear()
    assert any("not indexed" in p for p in cache._audit())
    cache._index(key(0))
    assert cache._audit() == []

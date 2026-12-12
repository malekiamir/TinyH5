"""``TextCache`` (M3 contract 4.4.3, 3.6): chunks charged by ``chunk_nbytes`` to one
``decoded_strings`` lease (within 25 % of tracemalloc [RN23]); a refused growth evicts the least
recently used unprotected chunks, then grows for a protected chunk with ``force=True`` up to
``TEXT_CACHE_FLOOR``, then reports ``False``; the whole cache stays under
``TEXT_CACHE_MAX_BYTES``; dropping, clearing and releasing return the bytes."""

from __future__ import annotations

import sys
import tracemalloc
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest

from tests.fakes.grid import synthetic_info
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.util import KiB, MiB
from tinyh5.services import cells
from tinyh5.services.cells import NumberFormat
from tinyh5.services.colspec import ColumnSpec, column_specs
from tinyh5.services.gridgeom import TileKey
from tinyh5.ui.grid.textcache import (
    TEXT_CACHE_FLOOR,
    TEXT_CACHE_MAX_BYTES,
    TEXT_CHUNK_ROWS,
    TextCache,
    TextKey,
    chunk_nbytes,
)


def key(tr: int, local: int = 0, ci: int = 0, *, tc: int = 0) -> TextKey:
    return (TileKey(0, (0, None), (0,), tr, tc), local, ci)


def never(_key: TextKey) -> bool:
    return False


def always(_key: TextKey) -> bool:
    return True


def chunk(width: int, n: int = TEXT_CHUNK_ROWS, *, seed: int = 0) -> tuple[list[str], bytearray]:
    """``n`` distinct ASCII texts of ``width`` characters and their styles."""
    texts = [f"{seed:04d}{i:0{max(1, width - 4)}d}"[:width].ljust(width, "x") for i in range(n)]
    return texts, bytearray(n)


def cost(width: int, n: int = TEXT_CHUNK_ROWS) -> int:
    texts, styles = chunk(width, n)
    return chunk_nbytes(texts, styles)


def spec_for(dtype: str) -> ColumnSpec:
    return column_specs(synthetic_info("/c", dtype, (TEXT_CHUNK_ROWS,)), {}, {})[0]


# ------------------------------------------------------------------------------ the charge
def test_chunk_nbytes_counts_distinct_texts_slots_and_styles() -> None:
    texts = [f"value {i}" for i in range(10)]
    expected = sum((sys.getsizeof(t) + 15) // 16 * 16 for t in texts) + 8 * 10 + 10
    assert chunk_nbytes(texts, bytearray(10)) == expected
    # A label shared by many cells counts once (enum labels, "True"/"False", "null").
    label = "RUNNING_AT_FULL_SPEED"
    shared = [label] * 128
    assert chunk_nbytes(shared, bytearray(128)) == (sys.getsizeof(label) + 15) // 16 * 16 + 9 * 128
    assert chunk_nbytes([], bytearray()) == 0


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        ("int64", lambda n: np.arange(n, dtype=np.int64) * 7_919_000_000_013),
        ("int32", lambda n: np.arange(n, dtype=np.int32) * 1_301),
        ("float64", lambda n: np.linspace(-1.0, 1.0, n) * np.pi),
        ("float32", lambda n: (np.arange(n, dtype=np.float32) / 3).astype(np.float32)),
        ("bool", lambda n: np.arange(n) % 3 == 0),
        ("S24", lambda n: np.array([f"text value {i:06d}".encode() for i in range(n)])),
    ],
    ids=["int64", "int32", "float64", "float32", "bool", "S24"],
)
def test_charges_are_within_25_percent_of_tracemalloc(
    dtype: str, values: Callable[[int], np.ndarray[Any, Any]]
) -> None:
    spec = spec_for(dtype)
    fmt = NumberFormat()
    data = values(TEXT_CHUNK_ROWS)
    cells.format_column(data, spec, fmt)  # warm-up: module caches are not the chunk's
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        texts, styles = cells.format_column(data, spec, fmt)
        traced = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    charged = chunk_nbytes(texts, styles)
    assert traced > 0
    assert abs(charged - traced) <= 0.25 * traced, (dtype, charged, traced)


# ------------------------------------------------------------------------------ get and put
def test_put_get_and_the_lease_follow_each_other() -> None:
    budget = MemoryBudget(256 * MiB)
    cache = TextCache(budget)
    texts, styles = chunk(10)
    assert cache.get(key(0)) is None
    assert cache.put(key(0), texts, styles, never)
    assert cache.get(key(0)) == (texts, styles)
    assert cache.nbytes == chunk_nbytes(texts, styles) == budget.used(DECODED_STRINGS)
    assert key(0) in cache
    assert len(cache) == 1
    # Replacing a chunk replaces its charge.
    texts2, styles2 = chunk(30, seed=1)
    assert cache.put(key(0), texts2, styles2, never)
    assert cache.nbytes == chunk_nbytes(texts2, styles2) == budget.used(DECODED_STRINGS)
    assert len(cache) == 1
    cache.release()
    assert budget.used(DECODED_STRINGS) == 0


def test_drop_tile_clear_and_release_return_the_bytes() -> None:
    budget = MemoryBudget(256 * MiB)
    cache = TextCache(budget)
    for tr in range(3):
        for ci in range(4):
            assert cache.put(key(tr, 0, ci), *chunk(12, seed=tr * 10 + ci), never)
    per = cost(12)
    assert cache.nbytes == 12 * per == budget.used(DECODED_STRINGS)
    cache.drop_tile(key(1)[0])
    assert all(cache.get(key(1, 0, ci)) is None for ci in range(4))
    assert cache.get(key(0, 0, 3)) is not None
    assert cache.nbytes == 8 * per == budget.used(DECODED_STRINGS)
    cache.drop_tile(key(7)[0])  # no chunks: nothing happens
    cache.drop_column(0)
    assert len(cache) == 0
    assert budget.used(DECODED_STRINGS) == 0
    for ci in range(2):
        assert cache.put(key(0, 1, ci), *chunk(12, seed=ci), never)
    cache.clear()
    assert len(cache) == 0
    assert cache.nbytes == 0 == budget.used(DECODED_STRINGS)
    assert cache.put(key(0), *chunk(12), never)
    cache.release()
    assert cache.nbytes == 0 == budget.used(DECODED_STRINGS)
    # Usable again after a release (the next view opens).
    assert cache.put(key(0), *chunk(12), never)
    assert budget.used(DECODED_STRINGS) == cache.nbytes > 0
    cache.release()
    assert budget.used(DECODED_STRINGS) == 0


# ------------------------------------------------------------------------------ the budget
def tight_budget(room: int) -> tuple[MemoryBudget, Any]:
    """A budget whose ``decoded_strings`` account has exactly ``room`` bytes left."""
    budget = MemoryBudget(16 * MiB)
    other = budget.reserve(DECODED_STRINGS, budget.limit(DECODED_STRINGS) - room)
    return budget, other


def test_refused_growth_evicts_unprotected_chunks_least_recently_used_first() -> None:
    per = cost(8)
    budget, other = tight_budget(3 * per)
    cache = TextCache(budget)
    for tr in "ABC":
        assert cache.put(key(ord(tr)), *chunk(8, seed=ord(tr)), never)
    assert len(cache) == 3
    assert budget.available(DECODED_STRINGS) == 0
    # A fourth chunk evicts the least recently used one (A).
    assert cache.put(key(ord("D")), *chunk(8, seed=4), never)
    assert [c for c in "ABCD" if key(ord(c)) in cache] == ["B", "C", "D"]
    # get() refreshes: B was used last, so E evicts C.
    cache.get(key(ord("B")))
    cache.get(key(ord("D")))
    cache.get(key(ord("B")))
    assert cache.put(key(ord("E")), *chunk(8, seed=5), never)
    assert cache.get(key(ord("C"))) is None
    assert cache.get(key(ord("B"))) is not None
    assert cache.get(key(ord("D"))) is not None
    # Nothing is ever forced past the account limit for unprotected chunks.
    assert budget.used(DECODED_STRINGS) <= budget.limit(DECODED_STRINGS)
    assert cache.nbytes == 3 * per
    cache.release()
    other.release()
    assert budget.used(DECODED_STRINGS) == 0


def test_protected_chunks_grow_to_the_floor_then_put_reports_false() -> None:
    per = cost(8)
    budget, other = tight_budget(2 * per)
    cache = TextCache(budget)
    protected = {key(1), key(2)}

    def under_viewport(k: TextKey) -> bool:
        return k in protected

    assert cache.put(key(1), *chunk(8, seed=1), under_viewport)
    assert cache.put(key(2), *chunk(8, seed=2), under_viewport)
    # The account is full and every chunk is protected: an unprotected chunk is not kept ...
    assert not cache.put(key(3), *chunk(8, seed=3), under_viewport)
    assert cache.get(key(3)) is None
    # ... but a chunk under the viewport forces the lease (the account goes over its limit).
    n = 2
    while True:
        k = key(100 + n)
        protected.add(k)
        kept = cache.put(k, *chunk(8, seed=n), under_viewport)
        if not kept:
            break
        n += 1
        assert n < 10_000
    assert cache.get(k) is None
    assert cache.nbytes <= TEXT_CACHE_FLOOR < cache.nbytes + per
    assert budget.used(DECODED_STRINGS) > budget.limit(DECODED_STRINGS)
    assert len(cache) == n
    # Above the floor, unprotected chunks would be evicted first: none exist here.
    cache.release()
    other.release()
    assert budget.used(DECODED_STRINGS) == 0


def test_unprotected_chunks_are_evicted_before_a_protected_chunk_forces() -> None:
    per = cost(8)
    budget, other = tight_budget(2 * per)
    cache = TextCache(budget)
    assert cache.put(key(1), *chunk(8, seed=1), never)
    assert cache.put(key(2), *chunk(8, seed=2), never)
    used = budget.used(DECODED_STRINGS)
    # A protected chunk takes an unprotected one's place without forcing the account.
    assert cache.put(key(3), *chunk(8, seed=3), lambda k: k == key(3))
    assert cache.get(key(1)) is None
    assert budget.used(DECODED_STRINGS) == used <= budget.limit(DECODED_STRINGS)
    cache.release()
    other.release()


def test_the_cache_stays_under_its_hard_cap() -> None:
    budget = MemoryBudget(2048 * MiB)  # decoded_strings has about 100 MB: only the cap binds
    cache = TextCache(budget)
    per = cost(1_000)
    for tr in range(60):
        assert cache.put(key(tr), *chunk(1_000, seed=tr), never)
        assert cache.nbytes <= TEXT_CACHE_MAX_BYTES
    kept = [tr for tr in range(60) if key(tr) in cache]
    assert len(kept) == TEXT_CACHE_MAX_BYTES // per
    assert kept == list(range(60 - len(kept), 60))  # the oldest went first
    assert budget.used(DECODED_STRINGS) == cache.nbytes
    # A chunk larger than the cap on its own is drawn and not kept.
    huge = ["x" * 40_000] * 1 + [f"{i}" * 40_000 for i in range(1, 128)]
    assert chunk_nbytes(huge, bytearray(128)) > TEXT_CACHE_MAX_BYTES
    assert not cache.put(key(999), huge, bytearray(128), always)
    assert key(999) not in cache
    cache.release()
    assert budget.used(DECODED_STRINGS) == 0


def test_the_cap_never_evicts_protected_chunks() -> None:
    budget = MemoryBudget(2048 * MiB)
    cache = TextCache(budget)
    per = cost(1_000)
    fit = TEXT_CACHE_MAX_BYTES // per
    for tr in range(fit):
        assert cache.put(key(tr), *chunk(1_000, seed=tr), always)
    assert not cache.put(key(fit), *chunk(1_000, seed=fit), always)
    assert len(cache) == fit
    assert cache.nbytes <= TEXT_CACHE_MAX_BYTES
    cache.release()


def test_floor_and_cap_constants() -> None:
    assert 1536 * KiB == TEXT_CACHE_FLOOR
    assert 4 * MiB == TEXT_CACHE_MAX_BYTES
    assert TEXT_CHUNK_ROWS == 128


def test_eviction_at_the_cap_visits_only_the_oldest_chunks() -> None:
    """A put into a full cache looks at the least recently used chunks only up to the first one
    it may evict: it never walks every key (iterating the LRU hashes each key it passes, and a
    full walk per formatted chunk cost about 4 ms of each 2560×1440 full repaint, wave-2
    integration). Protected chunks at the old end are skipped, not evicted."""

    class CountingKey:
        """A tile key that counts how often it is hashed."""

        hashes = 0

        def __init__(self, n: int) -> None:
            self.n = n

        def __hash__(self) -> int:
            CountingKey.hashes += 1
            return hash(self.n)

        def __eq__(self, other: object) -> bool:
            return isinstance(other, CountingKey) and other.n == self.n

    def counted(n: int) -> TextKey:
        return cast(TextKey, (CountingKey(n), 0, 0))

    budget = MemoryBudget(2048 * MiB)  # only the cap binds
    cache = TextCache(budget)
    texts, styles = chunk(8, seed=1)
    fit = TEXT_CACHE_MAX_BYTES // chunk_nbytes(texts, styles)
    assert fit > 400
    for n in range(fit):
        assert cache.put(counted(n), *chunk(8, seed=n), never)
    first_two = {0, 1}

    def protected(k: TextKey) -> bool:
        return cast(Any, k[0]).n in first_two

    CountingKey.hashes = 0
    assert cache.put(counted(fit), *chunk(8, seed=fit), protected)
    assert CountingKey.hashes < 20  # not about `fit` (= len(cache)) per put
    assert counted(0) in cache  # protected: skipped
    assert counted(1) in cache
    assert counted(2) not in cache  # the least recently used unprotected chunk went
    assert cache.nbytes <= TEXT_CACHE_MAX_BYTES
    cache.release()
    assert budget.used(DECODED_STRINGS) == 0

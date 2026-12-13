"""``TileStore`` (M3 contract 4.4.3, 3.6): an LRU of delivered tiles of one epoch, at most 64
tiles and 16 MiB except for protected tiles; evicted, replaced and cleared tiles release their
``read_scratch`` leases (the budget returns to its start); a new epoch clears the store; failed
keys are kept until ``clear_failed``."""

from __future__ import annotations

import numpy as np
import pytest

from tinyh5.core.budget import READ_SCRATCH, MemoryBudget
from tinyh5.core.util import KiB, MiB
from tinyh5.services.errorinfo import plain_error
from tinyh5.services.grid_types import GridTile
from tinyh5.services.gridgeom import TileKey
from tinyh5.ui.grid.tilestore import (
    TILE_STORE_MAX_BYTES,
    TILE_STORE_MAX_TILES,
    TileStore,
    tile_nbytes,
)

EPOCH = (1, 0, "/data")


@pytest.fixture
def budget() -> MemoryBudget:
    return MemoryBudget(512 * MiB)


def key(tr: int, tc: int = 0, *, index: tuple[int, ...] = (0, 0)) -> TileKey:
    return TileKey(0, (0, 1), index, tr, tc)


def released(t: GridTile) -> bool:
    """The tile's lease was returned."""
    return t.lease is not None and t.lease.released


def epoch_of(store: TileStore) -> object:
    return store.epoch


def tile(budget: MemoryBudget, tr: int, nbytes: int = KiB, *, tc: int = 0) -> GridTile:
    """A tile holding ``nbytes`` of ``read_scratch`` as its read lease."""
    lease = budget.reserve(READ_SCRATCH, nbytes, force=True)
    data = np.zeros((4, 4), dtype=np.int8)
    return GridTile(
        key=key(tr, tc),
        kind="matrix",
        rows=(4 * tr, 4 * tr + 4),
        cols=(4 * tc, 4 * tc + 4),
        data=data,
        nbytes=nbytes,
        lease=lease,
    )


def test_tile_cap_evicts_the_least_recently_used_and_releases_them(budget: MemoryBudget) -> None:
    store = TileStore()
    store.set_epoch(EPOCH)
    tiles = [tile(budget, tr) for tr in range(TILE_STORE_MAX_TILES)]
    for t in tiles:
        assert store.put(t, ()) == []
    assert len(store) == TILE_STORE_MAX_TILES
    # Tile 0 was used recently: tile 1 is the least recently used one.
    assert store.get(key(0)) is tiles[0]
    extra = [tile(budget, TILE_STORE_MAX_TILES + i) for i in range(6)]
    evicted: list[TileKey] = []
    for t in extra:
        evicted += store.put(t, ())
    assert evicted == [key(tr) for tr in range(1, 7)]
    assert len(store) == TILE_STORE_MAX_TILES
    assert all(released(tiles[tr]) for tr in range(1, 7))
    assert store.peek(key(0)) is tiles[0]
    assert budget.used(READ_SCRATCH) == TILE_STORE_MAX_TILES * KiB == store.nbytes
    store.clear()
    assert len(store) == 0
    assert store.nbytes == 0
    assert budget.used(READ_SCRATCH) == 0


def test_byte_cap(budget: MemoryBudget) -> None:
    store = TileStore()
    store.set_epoch(EPOCH)
    evicted: list[TileKey] = []
    for tr in range(24):
        evicted += store.put(tile(budget, tr, 2 * MiB), ())
        assert store.nbytes <= TILE_STORE_MAX_BYTES
    assert len(store) == TILE_STORE_MAX_BYTES // (2 * MiB)
    assert evicted == [key(tr) for tr in range(24 - len(store))]
    assert budget.used(READ_SCRATCH) == store.nbytes == TILE_STORE_MAX_BYTES
    store.clear()
    assert budget.used(READ_SCRATCH) == 0


def test_protected_tiles_are_never_evicted(budget: MemoryBudget) -> None:
    store = TileStore()
    store.set_epoch(EPOCH)
    protected = frozenset(key(tr) for tr in range(5))
    for tr in range(TILE_STORE_MAX_TILES + 10):
        store.put(tile(budget, tr), protected)
    assert all(key(tr) in store for tr in range(5))
    assert len(store) == TILE_STORE_MAX_TILES
    assert key(5) not in store  # the oldest unprotected ones went
    # A viewport that needs more than the caps keeps every tile it needs.
    store.clear()
    everything = frozenset(key(tr) for tr in range(100))
    for tr in range(100):
        assert store.put(tile(budget, tr, 512 * KiB), everything) == []
    assert len(store) == 100
    assert store.nbytes == 50 * MiB > TILE_STORE_MAX_BYTES
    store.clear()
    assert budget.used(READ_SCRATCH) == 0


def test_the_tile_just_put_is_kept_even_when_everything_else_is_protected(
    budget: MemoryBudget,
) -> None:
    store = TileStore()
    store.set_epoch(EPOCH)
    protected = [key(tr) for tr in range(TILE_STORE_MAX_TILES)]
    for tr in range(TILE_STORE_MAX_TILES):
        store.put(tile(budget, tr), protected)
    newest = tile(budget, 999)
    assert store.put(newest, protected) == []
    assert store.peek(key(999)) is newest
    store.clear()


def test_epochs(budget: MemoryBudget) -> None:
    store = TileStore()
    assert epoch_of(store) is None
    store.set_epoch(EPOCH)
    first = tile(budget, 0)
    store.put(first, ())
    store.set_failed(key(1), plain_error("CorruptFileError", "damaged"))
    store.set_epoch(EPOCH)  # the same epoch changes nothing
    assert store.get(key(0)) is first
    # Another epoch (a refreshed file: its generation grew) clears tiles and failures.
    store.set_epoch((1, 1, "/data"))
    assert store.get(key(0)) is None
    assert store.keys() == frozenset()
    assert store.failed_keys() == frozenset()
    assert released(first)
    # put() with the tile's epoch clears a store of another epoch first.
    second = tile(budget, 0)
    store.put(second, ())
    third = tile(budget, 1)
    store.put(third, (), epoch=(2, 0, "/other"))
    assert epoch_of(store) == (2, 0, "/other")
    assert store.keys() == frozenset({key(1)})
    assert released(second)
    store.put(tile(budget, 2), (), epoch=(2, 0, "/other"))
    assert store.keys() == frozenset({key(1), key(2)})
    store.clear()
    assert budget.used(READ_SCRATCH) == 0


def test_failed_keys(budget: MemoryBudget) -> None:
    store = TileStore()
    store.set_epoch(EPOCH)
    error = plain_error("FilterUnavailableError", "Filter 32767 (mystery) is not available.")
    store.set_failed(key(3), error)
    store.set_failed(key(4), error)
    assert store.failed(key(3)) is error
    assert store.failed(key(5)) is None
    assert store.failed_keys() == frozenset({key(3), key(4)})
    store.clear()  # releasing tiles keeps the failures (Retry forgets them)
    assert store.failed_keys() == frozenset({key(3), key(4)})
    # A tile delivered for a failed key clears its failure.
    store.put(tile(budget, 3), ())
    assert store.failed(key(3)) is None
    assert store.failed_keys() == frozenset({key(4)})
    store.clear_failed()
    assert store.failed_keys() == frozenset()
    store.clear()


def test_replacing_and_discarding_release_the_old_tile(budget: MemoryBudget) -> None:
    store = TileStore()
    store.set_epoch(EPOCH)
    old = tile(budget, 0, 3 * KiB)
    new = tile(budget, 0, 5 * KiB)
    store.put(old, ())
    store.put(new, ())
    assert released(old)
    assert store.get(key(0)) is new
    assert store.nbytes == 5 * KiB == budget.used(READ_SCRATCH)
    store.put(new, ())  # the same tile again is not released
    assert not released(new)
    assert store.discard(key(0))
    assert not store.discard(key(0))
    assert released(new)
    assert store.nbytes == 0 == budget.used(READ_SCRATCH)


def test_tile_nbytes_takes_the_larger_of_measure_and_lease(budget: MemoryBudget) -> None:
    measured = tile(budget, 0, 4 * KiB)
    assert tile_nbytes(measured) == 4 * KiB
    lease = budget.reserve(READ_SCRATCH, 7 * KiB, force=True)
    unmeasured = GridTile(key(1), "plain", (0, 4), (0, 1), np.zeros(4), lease=lease)
    assert tile_nbytes(unmeasured) == 7 * KiB
    unmeasured.release()
    assert tile_nbytes(unmeasured) == 0
    measured.release()
    assert budget.used(READ_SCRATCH) == 0


def test_tiles_lists_least_recently_used_first(budget: MemoryBudget) -> None:
    store = TileStore()
    store.set_epoch(EPOCH)
    for tr in range(3):
        store.put(tile(budget, tr), ())
    store.get(key(0))
    assert [t.key for t in store.tiles()] == [key(1), key(2), key(0)]
    store.peek(key(1))  # peek does not touch the order
    assert [t.key for t in store.tiles()] == [key(1), key(2), key(0)]
    store.clear()

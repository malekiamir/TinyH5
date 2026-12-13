"""Display texts of the data grid, cached per tile, column and row chunk (M3 contract 4.4.3).

The painter never formats a cell twice: :class:`TextCache` keeps the texts and style bytes
``cells.format_column`` produced for one chunk of :data:`TEXT_CHUNK_ROWS` rows
(:data:`TEXT_CHUNK_ROWS_SEQ` for array and sequence columns) of one column of one tile, keyed
``(TileKey, local column, chunk)``. A cached lookup costs 0.16-0.18 ms per 3,000 cells against
0.33-0.77 µs per cell to format again [RN20][RN22].

Memory (contract 3.6): one ``decoded_strings`` lease, grown per chunk **without** borrowing, by
:func:`chunk_nbytes` (Σ ``sys.getsizeof`` of the distinct text objects rounded up to 16 B, so a
label shared by many cells counts once, plus 8 B per slot and 1 B per style; 77.6-98.5 % of
what tracemalloc sees [RN23]). The whole cache stays under :data:`TEXT_CACHE_MAX_BYTES`. When the
account refuses a growth, the least recently used chunks that are not under the viewport
(``protected``) are evicted first; a protected chunk may then grow the lease with ``force=True``
while the lease stays within :data:`TEXT_CACHE_FLOOR`, so a full account never makes every paint
format every visible chunk again; otherwise :meth:`TextCache.put` reports ``False`` and the
caller draws the texts without keeping them.

Thread: UI only.
"""

from __future__ import annotations

import sys
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Final

from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.core.util import KiB, MiB
from tinyh5.services.gridgeom import TileKey

__all__ = [
    "TEXT_CACHE_FLOOR",
    "TEXT_CACHE_MAX_BYTES",
    "TEXT_CHUNK_ROWS",
    "TEXT_CHUNK_ROWS_SEQ",
    "TextCache",
    "TextKey",
    "chunk_nbytes",
]

#: Rows formatted (and cached) together for one column of one tile.
TEXT_CHUNK_ROWS: Final = 128
#: Rows per chunk of array and sequence columns (1.0-4.4 µs per cell [RN12]).
TEXT_CHUNK_ROWS_SEQ: Final = 32
#: Hard cap of the cache, whatever the budget allows.
TEXT_CACHE_MAX_BYTES: Final = 4 * MiB
#: Chunks under the viewport may force the lease up to this size (contract 3.6).
TEXT_CACHE_FLOOR: Final = 1536 * KiB

#: ``(tile, local column, chunk)``: chunk ``k`` holds the tile's local rows
#: ``[k × chunk rows, (k + 1) × chunk rows)``.
type TextKey = tuple[TileKey, int, int]

_SLOT_BYTES: Final = 8


def _round16(n: int) -> int:
    return (n + 15) & ~15


def chunk_nbytes(texts: Sequence[str], styles: bytearray) -> int:
    """Bytes charged for one chunk: Σ ``getsizeof(text)`` rounded up to 16 over the distinct
    text objects (a label shared by many cells counts once), plus 8 B per slot and 1 B per
    style [RN23]."""
    seen: set[int] = set()
    total = 0
    size = sys.getsizeof
    for text in texts:
        ident = id(text)
        if ident in seen:
            continue
        seen.add(ident)
        total += _round16(size(text))
    return total + _SLOT_BYTES * len(texts) + len(styles)


class TextCache:
    """LRU of formatted chunks charged to one ``decoded_strings`` lease (see the module notes).
    UI thread."""

    __slots__ = ("_budget", "_by_tile", "_chunks", "_lease", "_nbytes")

    def __init__(self, budget: MemoryBudget) -> None:
        self._budget = budget
        self._lease: BudgetLease | None = None
        #: key -> (texts, styles, charged bytes), least recently used first
        self._chunks: OrderedDict[TextKey, tuple[list[str], bytearray, int]] = OrderedDict()
        self._by_tile: dict[TileKey, set[TextKey]] = {}
        self._nbytes = 0

    # ------------------------------------------------------------------ queries
    @property
    def nbytes(self) -> int:
        """Bytes charged for the cached chunks (the lease's size)."""
        return self._nbytes

    def __len__(self) -> int:
        return len(self._chunks)

    def __contains__(self, key: object) -> bool:
        return key in self._chunks

    def get(self, key: TextKey) -> tuple[list[str], bytearray] | None:
        """The texts and styles of a cached chunk (it becomes the most recently used)."""
        entry = self._chunks.get(key)
        if entry is None:
            return None
        self._chunks.move_to_end(key)
        return entry[0], entry[1]

    # ------------------------------------------------------------------ changes
    def put(
        self,
        key: TextKey,
        texts: list[str],
        styles: bytearray,
        protected: Callable[[TextKey], bool],
    ) -> bool:
        """Keep a formatted chunk. ``protected(key)`` tells whether a chunk is under the
        viewport. Returns ``False`` when the chunk is not kept (the budget or the cap refused
        it); the caller then draws the texts and drops them."""
        if key in self._chunks:
            self._remove(key)
        cost = chunk_nbytes(texts, styles)
        if cost > TEXT_CACHE_MAX_BYTES:
            return False
        # The hard cap first: least recently used unprotected chunks make room.
        if self._nbytes + cost > TEXT_CACHE_MAX_BYTES and not self._evict_until(
            lambda: self._nbytes + cost <= TEXT_CACHE_MAX_BYTES, protected
        ):
            return False
        lease = self._ensure_lease()
        if not lease.grow(cost):
            # A refused growth evicts unprotected chunks (least recently used first) ...
            self._evict_until(lambda: lease.grow(cost), protected)
            if lease.nbytes == self._nbytes:  # the growth did not happen
                # ... then a chunk under the viewport may force the lease up to the floor.
                if not (protected(key) and self._nbytes + cost <= TEXT_CACHE_FLOOR):
                    return False
                lease.grow(cost, force=True)
        self._chunks[key] = (texts, styles, cost)
        self._by_tile.setdefault(key[0], set()).add(key)
        self._nbytes += cost
        return True

    def drop_tile(self, tile: TileKey) -> None:
        """Drop every chunk of one tile (evicted, replaced, or its texts changed meaning)."""
        keys = self._by_tile.pop(tile, None)
        if not keys:
            return
        freed = 0
        for key in keys:
            entry = self._chunks.pop(key, None)
            if entry is not None:
                freed += entry[2]
        self._give_back(freed)

    def drop_column(self, local: int) -> None:
        """Drop the chunks of local column ``local`` of every tile (its texts changed)."""
        doomed = [key for key in self._chunks if key[1] == local]
        for key in doomed:
            self._remove(key)

    def clear(self) -> None:
        """Drop every chunk (a number-format change re-formats from the stored tiles)."""
        self._chunks.clear()
        self._by_tile.clear()
        self._give_back(self._nbytes)

    def release(self) -> None:
        """Drop every chunk and return the lease (the view closes); the cache stays usable."""
        self._chunks.clear()
        self._by_tile.clear()
        self._nbytes = 0
        if self._lease is not None:
            self._lease.release()
            self._lease = None

    # ------------------------------------------------------------------ internals
    def _ensure_lease(self) -> BudgetLease:
        if self._lease is None or self._lease.released:
            self._lease = self._budget.reserve(DECODED_STRINGS, 0)
            self._nbytes = 0
        return self._lease

    def _remove(self, key: TextKey) -> None:
        entry = self._chunks.pop(key, None)
        if entry is None:
            return
        keys = self._by_tile.get(key[0])
        if keys is not None:
            keys.discard(key)
            if not keys:
                del self._by_tile[key[0]]
        self._give_back(entry[2])

    def _give_back(self, freed: int) -> None:
        if freed <= 0:
            return
        self._nbytes = max(0, self._nbytes - freed)
        lease = self._lease
        if lease is not None and not lease.released:
            lease.shrink(min(lease.nbytes, self._nbytes))

    def _evict_until(self, done: Callable[[], bool], protected: Callable[[TextKey], bool]) -> bool:
        """Evict least recently used unprotected chunks until ``done()`` holds; returns
        whether it does."""
        if done():
            return True
        while True:
            # Walk from the least recently used end only as far as the first unprotected chunk:
            # iterating an OrderedDict hashes every key it passes (a TileKey hash runs Python
            # code), and copying all keys per eviction cost about 60 µs per formatted chunk once
            # the cache was full (wave-2 integration, 2560×1440 full repaints).
            victim = next((key for key in self._chunks if not protected(key)), None)
            if victim is None:
                return False
            self._remove(victim)
            if done():
                return True

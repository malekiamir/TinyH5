"""Delivered tiles of the data grid (M3 contract 4.4.3, 3.6).

:class:`TileStore` is the UI side's LRU of :class:`~tinyh5.services.grid_types.GridTile`\\ s: at
most :data:`TILE_STORE_MAX_TILES` tiles and :data:`TILE_STORE_MAX_BYTES` bytes [RD16]. Each tile
keeps its own ``read_scratch`` lease (its read's, resized on the I/O thread to the tile's
measured bytes), so evicting a tile returns its bytes; the store reserves nothing itself
(product decision 7 #10: ``block_cache`` is filled LRU-first by the Slicer and could refuse a UI
reservation).

Entries belong to an *epoch* ``(file_id, file generation, dataset path)``: a different epoch
(another dataset, a refreshed file) clears the store, so tiles of a refreshed file never show as
current. Tiles that could not be read are remembered as *failed keys* until Retry, a refresh, a
slice or dimension change or a raise (:meth:`TileStore.clear_failed`), so a failing tile is not
requested again on every scroll (contract 3.3 #1).

Protected tiles (under the viewport and its prefetch margin) are never evicted: while one
viewport needs more, the store exceeds its caps.

Thread: UI only.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection
from typing import Final

from tinyh5.core.util import MiB
from tinyh5.services.errorinfo import ErrorInfo
from tinyh5.services.grid_types import GridTile
from tinyh5.services.gridgeom import TileKey

__all__ = [
    "TILE_STORE_MAX_BYTES",
    "TILE_STORE_MAX_TILES",
    "Epoch",
    "TileStore",
    "tile_nbytes",
]

#: Tiles kept at most (unless protected).
TILE_STORE_MAX_TILES: Final = 64
#: Bytes kept at most (unless protected): below ``read_scratch``'s 38.4 MB at 256 MiB.
TILE_STORE_MAX_BYTES: Final = 16 * MiB

#: ``(file_id, file generation, dataset path)``.
type Epoch = tuple[int, int, str]


def tile_nbytes(tile: GridTile) -> int:
    """The bytes a tile holds: its measured ``nbytes``, or its lease when that is larger (a
    tile built without a measurement)."""
    held = 0
    lease = tile.lease
    if lease is not None and not lease.released:
        held = lease.nbytes
    return max(int(tile.nbytes), held)


class TileStore:
    """LRU of the delivered tiles of one epoch, plus the keys that failed (see the module
    notes). UI thread."""

    __slots__ = ("_bytes", "_epoch", "_failed", "_sizes", "_tiles")

    def __init__(self) -> None:
        self._epoch: Epoch | None = None
        self._tiles: OrderedDict[TileKey, GridTile] = OrderedDict()  # least recent first
        self._sizes: dict[TileKey, int] = {}
        self._failed: dict[TileKey, ErrorInfo] = {}
        self._bytes = 0

    # ------------------------------------------------------------------ epoch
    @property
    def epoch(self) -> Epoch | None:
        """The epoch the stored tiles belong to."""
        return self._epoch

    def set_epoch(self, epoch: Epoch) -> None:
        """Make ``epoch`` current; a different one clears the store (tiles released, failed
        keys forgotten)."""
        if epoch == self._epoch:
            return
        self.clear()
        self._failed.clear()
        self._epoch = epoch

    # ------------------------------------------------------------------ tiles
    def get(self, key: TileKey) -> GridTile | None:
        """The stored tile of ``key`` (it becomes the most recently used), or None."""
        tile = self._tiles.get(key)
        if tile is not None:
            self._tiles.move_to_end(key)
        return tile

    def peek(self, key: TileKey) -> GridTile | None:
        """The stored tile of ``key`` without changing the LRU order."""
        return self._tiles.get(key)

    def __contains__(self, key: object) -> bool:
        return key in self._tiles

    def __len__(self) -> int:
        return len(self._tiles)

    def keys(self) -> frozenset[TileKey]:
        """Keys of the stored tiles (current epoch only: other epochs are cleared)."""
        return frozenset(self._tiles)

    def tiles(self) -> list[GridTile]:
        """The stored tiles, least recently used first."""
        return list(self._tiles.values())

    def put(
        self, tile: GridTile, protected: Collection[TileKey], *, epoch: Epoch | None = None
    ) -> list[TileKey]:
        """Store ``tile`` (it replaces and releases a stored tile of the same key) and return
        the keys evicted to stay within :data:`TILE_STORE_MAX_TILES` and
        :data:`TILE_STORE_MAX_BYTES`; evicted tiles are released, ``protected`` ones never
        are. ``epoch`` (the tile's) clears the store first when it is not the current one.
        A stored tile clears its key's failure."""
        if epoch is not None and epoch != self._epoch:
            self.set_epoch(epoch)
        key = tile.key
        old = self._tiles.pop(key, None)
        if old is not None:
            self._bytes -= self._sizes.pop(key, 0)
            if old is not tile:
                old.release()
        size = tile_nbytes(tile)
        self._tiles[key] = tile
        self._sizes[key] = size
        self._bytes += size
        self._failed.pop(key, None)
        return self._evict(protected, keep=key)

    def discard(self, key: TileKey) -> bool:
        """Release and forget the tile of ``key``; True when there was one."""
        tile = self._tiles.pop(key, None)
        if tile is None:
            return False
        self._bytes -= self._sizes.pop(key, 0)
        tile.release()
        return True

    def discard_source(self, source: int) -> list[TileKey]:
        """Release and forget every tile of ``source`` (``TileKey.source``) and its failures:
        a row scale replaced by another (Milestone 5b, ``GridController.apply_row_labels``).
        Returns the keys of the tiles released."""
        keys = [key for key in self._tiles if key.source == source]
        for key in keys:
            self.discard(key)
        for key in [key for key in self._failed if key.source == source]:
            del self._failed[key]
        return keys

    def clear(self) -> None:
        """Release every stored tile (failed keys stay; see :meth:`clear_failed`)."""
        tiles = list(self._tiles.values())
        self._tiles.clear()
        self._sizes.clear()
        self._bytes = 0
        for tile in tiles:
            tile.release()

    @property
    def nbytes(self) -> int:
        """Bytes of the stored tiles."""
        return self._bytes

    def _evict(self, protected: Collection[TileKey], *, keep: TileKey) -> list[TileKey]:
        if len(self._tiles) <= TILE_STORE_MAX_TILES and self._bytes <= TILE_STORE_MAX_BYTES:
            return []
        guard = protected if isinstance(protected, (set, frozenset)) else frozenset(protected)
        evicted: list[TileKey] = []
        for key in list(self._tiles):
            if len(self._tiles) <= TILE_STORE_MAX_TILES and self._bytes <= TILE_STORE_MAX_BYTES:
                break
            if key == keep or key in guard:
                continue
            tile = self._tiles.pop(key)
            self._bytes -= self._sizes.pop(key, 0)
            tile.release()
            evicted.append(key)
        return evicted

    # ------------------------------------------------------------------ failures
    def set_failed(self, key: TileKey, error: ErrorInfo) -> None:
        """Remember that ``key`` could not be read (it is not requested again until
        :meth:`clear_failed`)."""
        self._failed[key] = error

    def failed(self, key: TileKey) -> ErrorInfo | None:
        """Why ``key`` could not be read, or None."""
        return self._failed.get(key)

    def failed_keys(self) -> frozenset[TileKey]:
        return frozenset(self._failed)

    def clear_failed(self) -> None:
        """Forget every failure (Retry, refresh, slice or dimension change, raise)."""
        self._failed.clear()

"""Byte-accounted LRU cache of decoded blocks.

The Slicer keeps the blocks it reads here, so showing the same rows again (scrolling back,
switching panels) costs no I/O and no decompression. Every entry's bytes are reserved in one
:class:`~tinyh5.core.budget.MemoryBudget` account (``block_cache`` by default) before the entry
is stored, and released when it leaves, so the cache never holds more than its account allows:

* ``put`` evicts least-recently-used entries until the reservation fits both the account and
  the budget total. When even an empty cache cannot make room (other accounts hold the rest of
  the total) the entry is rejected.
* An entry larger than ``max_entry_fraction`` of the account limit is rejected outright, so one
  huge block cannot flush everything else.
* When the account limit shrinks (the user lowers the budget or changes the shares), a budget
  listener trims the cache to the new limit.

Keys carry the file identity and its generation (bumped by refresh and close), so a block read
before a file changed is never served afterwards; ``invalidate_file`` and ``invalidate_dataset``
release such blocks early, in time proportional to the number of entries they remove.

Threading: one ``RLock`` guards the cache and the lock order is always cache lock, then budget
lock. The budget listener never blocks on the cache lock. It raises a flag, and the thread that
holds the lock (or the listener itself, when the lock is free) applies the new limit as soon as
no cache operation is in progress on that thread. A notification can therefore arrive
re-entrantly from inside ``put`` (the budget notifies on the thread that reserved) or on any
other thread, even one that still holds the budget lock, without deadlocking and without
trimming the cache halfway through another operation.
"""

from __future__ import annotations

import operator
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

import numpy as np

from tinyh5.core.budget import BLOCK_CACHE, BudgetLease, BudgetSnapshot, MemoryBudget

#: Memory the cache itself spends per entry beyond the array's data: the ndarray header, the
#: key with its coordinate tuples and dtype string, the entry record, and the LRU and index
#: slots. Measured on macOS arm64 / CPython 3.12 / numpy 2.5 with 1-element float64 arrays and
#: coordinates above 256 (fresh int objects): with 300,000 entries RSS grew by 645, 741, 744 and
#: 849 bytes per entry for 1-D to 4-D keys; tracemalloc over 2,000-40,000 entries, where
#: hash-table slack adds up to ~170 bytes, gave 683-851 (2-D keys) and 843-1018 (4-D keys).
#: Pass ``entry_overhead=ENTRY_OVERHEAD`` to account it, which keeps a cache of tiny blocks
#: (datasets with tiny chunks) inside its budget in real memory, not only on paper.
ENTRY_OVERHEAD: Final = 1024


@dataclass(frozen=True, slots=True)
class BlockKey:
    """Identity of one cached block.

    ``file`` is the file identity (a ``FileKey`` in practice), ``path`` the dataset path,
    ``start``/``stop`` the block's absolute hyperslab (stop exclusive), ``fields`` the compound
    members read (``None`` for all), ``dtype`` the ``repr`` of the in-memory dtype and
    ``generation`` the file handle's generation. Coordinates are stored as Python ints, so keys
    built from numpy integers equal keys built from Python ints.
    """

    file: Hashable
    path: str
    start: tuple[int, ...]
    stop: tuple[int, ...]
    fields: tuple[str, ...] | None
    dtype: str
    generation: int

    def __post_init__(self) -> None:
        try:
            hash(self.file)
        except TypeError:
            raise TypeError(
                f"BlockKey.file must be hashable, not {type(self.file).__name__}"
            ) from None
        start = tuple(operator.index(v) for v in self.start)
        stop = tuple(operator.index(v) for v in self.stop)
        if len(start) != len(stop):
            raise ValueError(f"block start {start} and stop {stop} have different lengths")
        path: object = self.path
        if not isinstance(path, str):
            raise TypeError(f"BlockKey.path must be a str, not {type(path).__name__}")
        dtype: object = self.dtype
        if not isinstance(dtype, str):
            raise TypeError(
                f"BlockKey.dtype must be a str (repr of the memory dtype), "
                f"not {type(dtype).__name__}"
            )
        fields: object = self.fields
        if fields is not None:
            if isinstance(fields, str) or not isinstance(fields, Iterable):
                raise TypeError("BlockKey.fields must be a tuple of field names or None")
            fields = tuple(fields)
            for name in fields:
                if not isinstance(name, str):
                    raise TypeError(f"BlockKey.fields must hold str names, got {name!r}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "stop", stop)
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "generation", operator.index(self.generation))


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Counters since the cache was created, plus its current size.

    ``hits``/``misses`` count ``get`` calls; ``inserts`` counts successful ``put`` calls
    (replacements included) and ``rejected`` the unsuccessful ones; ``evictions`` counts entries
    removed to make room (``put``, ``trim_to`` and budget-driven trims), not entries removed by
    ``invalidate_*`` or ``clear``. ``bytes`` is the accounted size of all entries.
    """

    hits: int
    misses: int
    inserts: int
    evictions: int
    rejected: int
    bytes: int
    entries: int


class _Entry:
    __slots__ = ("array", "nbytes")

    def __init__(self, array: np.ndarray[Any, Any], nbytes: int) -> None:
        self.array = array
        self.nbytes = nbytes


def _finalize_cache(
    budget: MemoryBudget,
    account: str,
    entries: OrderedDict[BlockKey, _Entry],
    unsubscribe: Callable[[], None],
) -> None:
    """GC backstop: a cache dropped without ``clear()`` still returns its bytes.

    The cyclic garbage collector may run this inside one of the budget's locked sections, so
    the bytes are not released directly: they are handed to a lease that is dropped at once,
    whose own backstop queues them for the budget to reclaim under its lock.
    """
    unsubscribe()
    nbytes = sum(entry.nbytes for entry in entries.values())
    entries.clear()
    if nbytes:
        BudgetLease(budget, account, nbytes)  # adopts the reservation; dropped immediately


class BlockCache:
    """Thread-safe LRU of read-only numpy blocks, accounted in one budget account.

    ``entry_overhead`` bytes are added to every entry's accounted size (default 0, so exactly
    ``nbytes`` is accounted); see :data:`ENTRY_OVERHEAD`.
    """

    def __init__(
        self,
        budget: MemoryBudget,
        *,
        account: str = BLOCK_CACHE,
        max_entry_fraction: float = 0.25,
        entry_overhead: int = 0,
    ) -> None:
        fraction = float(max_entry_fraction)
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"max_entry_fraction must be in (0, 1], got {max_entry_fraction!r}")
        overhead = operator.index(entry_overhead)
        if overhead < 0:
            raise ValueError(f"entry_overhead must be non-negative, got {overhead}")
        self._budget = budget
        self._account = account
        # The oversize rule (cost > limit * fraction) in exact integers, with the fraction taken
        # at its decimal value (0.3 is 3/10), so huge limits neither overflow nor round.
        ratio = Fraction(repr(fraction))
        self._fraction_num, self._fraction_den = ratio.numerator, ratio.denominator
        self._entry_overhead = overhead
        self._lock = threading.RLock()
        # LRU order: least recently used first.
        self._entries: OrderedDict[BlockKey, _Entry] = OrderedDict()
        # file -> dataset path -> keys, so invalidation touches only the matching entries.
        self._by_file: dict[Hashable, dict[str, set[BlockKey]]] = {}
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._inserts = 0
        self._evictions = 0
        self._rejected = 0
        # Nesting depth of cache operations on the thread that holds the lock.
        self._depth = 0
        # Set by the budget listener; cleared by whoever applies the new limit.
        self._limit_dirty = False
        self._closed = False
        self._limit = budget.limit(account)  # also rejects an unknown account

        self_ref = weakref.ref(self)

        def on_budget_change(_snapshot: BudgetSnapshot) -> None:
            cache = self_ref()
            if cache is not None:
                cache._on_budget_change()

        self._unsubscribe = budget.add_listener(on_budget_change)
        finalizer = weakref.finalize(
            self, _finalize_cache, budget, account, self._entries, self._unsubscribe
        )
        finalizer.atexit = False

    # ------------------------------------------------------------------ queries
    @property
    def stats(self) -> CacheStats:
        """A consistent snapshot of the counters."""
        self._begin()
        try:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                inserts=self._inserts,
                evictions=self._evictions,
                rejected=self._rejected,
                bytes=self._bytes,
                entries=len(self._entries),
            )
        finally:
            self._end()

    @property
    def bytes_used(self) -> int:
        """Accounted bytes of all entries (what the cache holds in its budget account)."""
        self._begin()
        try:
            return self._bytes
        finally:
            self._end()

    def __len__(self) -> int:
        self._begin()
        try:
            return len(self._entries)
        finally:
            self._end()

    def __contains__(self, key: object) -> bool:
        """Membership test; unlike :meth:`get` it neither promotes nor counts."""
        if not isinstance(key, BlockKey):
            return False
        self._begin()
        try:
            return key in self._entries
        finally:
            self._end()

    def __repr__(self) -> str:
        return (
            f"BlockCache(account={self._account!r}, entries={len(self._entries)}, "
            f"bytes={self._bytes})"
        )

    # ------------------------------------------------------------------ lookups and inserts
    def get(self, key: BlockKey) -> np.ndarray[Any, Any] | None:
        """The cached (read-only) array for ``key``, promoted to most recently used, or
        ``None``."""
        self._begin()
        try:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return entry.array
        finally:
            self._end()

    def put(self, key: BlockKey, array: np.ndarray[Any, Any], nbytes: int | None = None) -> bool:
        """Store ``array`` under ``key``; return whether it was stored.

        ``nbytes`` defaults to ``array.nbytes``; pass ``measure_object_bytes(array)`` for
        object arrays. The cache takes ownership: a stored array is made read-only. An entry
        larger than ``max_entry_fraction`` of the account limit is rejected and changes
        nothing. Otherwise an existing entry for ``key`` is replaced (its bytes released first)
        and least-recently-used entries are evicted until the reservation fits; if the cache
        runs empty and it still does not fit, the entry is rejected.
        """
        candidate: object = array
        if not isinstance(candidate, np.ndarray):
            raise TypeError(f"BlockCache stores numpy arrays, not {type(candidate).__name__}")
        size = int(array.nbytes) if nbytes is None else operator.index(nbytes)
        if size < 0:
            raise ValueError(f"cannot cache an entry of negative size ({size})")
        cost = size + self._entry_overhead
        self._begin()
        try:
            if cost * self._fraction_den > self._budget.limit(self._account) * self._fraction_num:
                self._rejected += 1
                return False
            old = self._entries.pop(key, None)
            if old is not None:
                self._unindex(key)
                self._bytes -= old.nbytes
                if old.nbytes:
                    self._budget.release(self._account, old.nbytes)
            while not self._budget.try_reserve(self._account, cost):
                if not self._entries:
                    self._rejected += 1
                    return False
                missing = cost - self._budget.available(self._account)
                self._evict_lru(max(1, missing))
            # A listener may have re-entered put() for the same key while the budget notified.
            stale = self._entries.pop(key, None)
            if stale is not None:
                self._unindex(key)
                self._bytes -= stale.nbytes
            array.setflags(write=False)
            self._entries[key] = _Entry(array, cost)
            self._index(key)
            self._bytes += cost
            self._inserts += 1
            if stale is not None and stale.nbytes:
                self._budget.release(self._account, stale.nbytes)
            return True
        finally:
            self._end()

    # ------------------------------------------------------------------ removal
    def invalidate_file(self, file: Hashable) -> int:
        """Remove every entry of ``file`` (all datasets, all generations); return how many."""
        self._begin()
        try:
            paths = self._by_file.pop(file, None)
            if paths is None:
                return 0
            return self._drop([key for keys in paths.values() for key in keys])
        finally:
            self._end()

    def invalidate_dataset(self, file: Hashable, path: str) -> int:
        """Remove every entry of dataset ``path`` in ``file``; return how many."""
        self._begin()
        try:
            paths = self._by_file.get(file)
            if paths is None:
                return 0
            keys = paths.pop(path, None)
            if keys is None:
                return 0
            if not paths:
                self._by_file.pop(file, None)
            return self._drop(keys)
        finally:
            self._end()

    def clear(self) -> None:
        """Remove every entry and return all of the account's bytes."""
        self._begin()
        try:
            freed = self._bytes
            self._entries.clear()
            self._by_file.clear()
            self._bytes = 0
            if freed:
                self._budget.release(self._account, freed)
        finally:
            self._end()

    def trim_to(self, limit: int) -> int:
        """Evict least-recently-used entries until at most ``limit`` bytes remain (a negative
        limit means 0); return how many were evicted."""
        target = max(0, operator.index(limit))
        self._begin()
        try:
            excess = self._bytes - target
            if excess <= 0:
                return 0
            return self._evict_lru(excess)
        finally:
            self._end()

    def close(self) -> None:
        """Stop following budget changes (idempotent). Entries stay until :meth:`clear`, or
        until the cache is garbage-collected, which releases their bytes too."""
        self._begin()
        try:
            if self._closed:
                return
            self._closed = True
            self._limit_dirty = False
            self._unsubscribe()
        finally:
            self._end()

    # ------------------------------------------------------------------ internals
    def _begin(self) -> None:
        self._lock.acquire()
        self._depth += 1

    def _end(self) -> None:
        self._depth -= 1
        self._lock.release()
        if self._limit_dirty:
            self._apply_pending_limit()

    def _on_budget_change(self) -> None:
        # Never block here: a notification may come from a thread that still holds the budget
        # lock while another thread, inside this cache, waits for that lock; blocking on the
        # cache lock would then invert the lock order and deadlock.
        self._limit_dirty = True
        self._apply_pending_limit()

    def _apply_pending_limit(self) -> None:
        while self._limit_dirty:
            if not self._lock.acquire(blocking=False):
                return  # the thread holding the lock applies it in _end()
            try:
                if self._depth:
                    return  # re-entered mid-operation: that operation applies it in _end()
                self._limit_dirty = False
                if self._closed:
                    return
                self._depth += 1
                try:
                    self._follow_limit()
                finally:
                    self._depth -= 1
            finally:
                self._lock.release()

    def _follow_limit(self) -> None:
        limit = self._budget.limit(self._account)
        previous = self._limit
        if limit == previous:
            return  # a usage notification, not a configuration change
        self._limit = limit
        if limit < previous and self._bytes > limit:
            self._evict_lru(self._bytes - limit)

    def _evict_lru(self, target: int) -> int:
        """Evict least-recently-used entries until ``target`` bytes are freed or the cache is
        empty; release the freed bytes in one call. Returns the number of entries evicted."""
        count = 0
        freed = 0
        entries = self._entries
        while freed < target and entries:
            key, entry = entries.popitem(last=False)
            self._unindex(key)
            self._bytes -= entry.nbytes
            freed += entry.nbytes
            count += 1
        self._evictions += count
        if freed:
            self._budget.release(self._account, freed)
        return count

    def _drop(self, keys: Iterable[BlockKey]) -> int:
        """Remove ``keys`` (already detached from the index); release their bytes at once."""
        count = 0
        freed = 0
        for key in keys:
            entry = self._entries.pop(key, None)
            if entry is None:
                continue
            self._bytes -= entry.nbytes
            freed += entry.nbytes
            count += 1
        if freed:
            self._budget.release(self._account, freed)
        return count

    def _index(self, key: BlockKey) -> None:
        paths = self._by_file.get(key.file)
        if paths is None:
            paths = self._by_file[key.file] = {}
        keys = paths.get(key.path)
        if keys is None:
            keys = paths[key.path] = set()
        keys.add(key)

    def _unindex(self, key: BlockKey) -> None:
        paths = self._by_file.get(key.file)
        if paths is None:
            return
        keys = paths.get(key.path)
        if keys is None:
            return
        keys.discard(key)
        if not keys:
            paths.pop(key.path, None)
            if not paths:
                self._by_file.pop(key.file, None)

    def _audit(self) -> list[str]:
        """Internal consistency problems (empty when healthy); used by the tests."""
        self._begin()
        try:
            problems: list[str] = []
            total = sum(entry.nbytes for entry in self._entries.values())
            if total != self._bytes:
                problems.append(f"bytes counter {self._bytes} != sum of entries {total}")
            indexed = 0
            for file, paths in self._by_file.items():
                if not paths:
                    problems.append(f"empty path index for file {file!r}")
                for path, keys in paths.items():
                    if not keys:
                        problems.append(f"empty key set for {file!r}:{path}")
                    for key in keys:
                        indexed += 1
                        if key.file != file or key.path != path:
                            problems.append(f"{key!r} indexed under {file!r}:{path}")
                        if key not in self._entries:
                            problems.append(f"{key!r} indexed but not cached")
            if indexed != len(self._entries):
                problems.append(f"{indexed} indexed keys for {len(self._entries)} entries")
            for key, entry in self._entries.items():
                if key not in self._by_file.get(key.file, {}).get(key.path, ()):
                    problems.append(f"{key!r} cached but not indexed")
                if entry.array.flags.writeable:
                    problems.append(f"{key!r} holds a writeable array")
                if entry.nbytes < 0:
                    problems.append(f"{key!r} has negative size {entry.nbytes}")
            return problems
        finally:
            self._end()

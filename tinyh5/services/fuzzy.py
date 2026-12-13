"""Fuzzy matching for the command palette: character masks, the subsequence score, the bounded
top-k, the turn clock and the mask arena (Qt-free; the UI thread only). Milestone 5b contract
4.2.3, 3.4, 3.8 and rule 69 [PL1][PL2].

**Time bound (rule 69).** Every piece of palette work runs in turns of at most
:data:`PALETTE_TURN_MS` (8 ms). A :class:`TurnClock` counts work items (names masked,
segments checked, candidates scored) and reads ``time.perf_counter()`` only every
:data:`PALETTE_CHECK_EVERY` (64) items; the most one item costs is about 9 µs (a 1,000-character
adversarial name scored with the caps below [PL2]), so a turn overruns its budget by well under
1 ms. Counts alone cannot bound a turn: even with the caps, 8,192 adversarial candidates take
51-74 ms [PL2].

**Caps.** Masks and scores look at most at the first :data:`FUZZY_NAME_MAX` (256) characters of
a name; in path mode (a query starting with ``/``) also at the last 256 characters of its parent
path (:func:`path_tail`, :func:`path_score`). :func:`fuzzy_score` tries at most
:data:`FUZZY_STARTS` (8) start positions.

**Masks.** :func:`char_mask` folds a text (``str.casefold``, which is idempotent and maps each
character on its own, so a mask of a prefix's fold covers the fold's prefix) and sets one of 64
bits per distinct character: ``a``-``z`` bits 0-25, ``0``-``9`` bits 26-35, ``_ - . space /``
bits 36-40 and every other character hashed into bits 41-63. A name passes the prefilter of a
query when its mask holds every bit of the query's mask, so a query that is a subsequence of
the scored text is never dropped (collisions of hashed characters only let more through).

**The arena (3.4 #2, 3.8).** :class:`MaskArena` holds the masks of every loaded name in one
``uint64`` array, so a query's prefilter is one NumPy expression over the whole arena (0.33 ms
for 200,000 masks; one call per tree node instead costs 78.7 ms for 50,000 nodes [PL2]). A
*segment* holds one tree node's names under the key ``(node id, node gen, id(names list))``;
the tree replaces a node's names list and bumps its ``gen`` when it rebases, refreshes or
unloads it (``FlatTreeModel.rebase``/``_clear_rows``), so a stale key is never used again: its
range is zeroed (a zero mask passes no non-empty query) and counted dead, and the arena
compacts when half of it is dead. A second array maps each masked slot to its segment's row,
so a hit's segment is a NumPy gather (no per-node work), and in path mode the per-slot
requirement ``query & ~path mask`` is one gather of the segments' path masks.

A compaction costs 3.4 ms (median; 7.5 ms with fresh pages) for 200,000 masks in 50,000
segments, 23 ms for 1,000,000 in 250,000, so it never lands at the end of a turn: calls given
a :class:`TurnClock` compact only in the first half of its turn, :meth:`MaskArena.segment`
waits for the next such call, and calls without a clock (:meth:`MaskArena.drop_file`, an
unbounded :meth:`MaskArena.drop_missing`) compact at once. Three quarters dead compacts at
once whatever the turn (the live part, the cost, is small then), so dead slots stay bounded.

Segment ids are stable handles: an id stays valid until its segment is dropped and is never
given to another segment (the row's serial is part of it), so ids returned by
:meth:`MaskArena.candidates` can be checked with :meth:`MaskArena.info` after later turns.

**Memory (3.8).** The arena's bytes (both slot arrays, the segment table and
:data:`SEGMENT_BYTES` per live segment) are reserved through the injected ``reserve(total)``
callable before an array grows: ``total`` is the arena's whole reservation (rounded up to
64 KiB, so the callable runs rarely), ``reserve(0)`` releases it (:meth:`MaskArena.release`).
The palette passes a callable that resizes its ``decoded_strings`` lease with ``force=True``
(the prefilter must cover every loaded name); one that answers False stops the arena from
growing, and the names that do not fit are not masked (:attr:`MaskArena.refused`).

Nothing here touches Qt, HDF5 or the file system.
"""

from __future__ import annotations

import heapq
import itertools
import math
import operator
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "COMMAND_BONUS",
    "FUZZY_NAME_MAX",
    "FUZZY_STARTS",
    "PALETTE_CHECK_EVERY",
    "PALETTE_MAX_RESULTS",
    "PALETTE_TURN_MS",
    "PATH_TEXT_MAX",
    "SEGMENT_BYTES",
    "MaskArena",
    "Ranked",
    "Segment",
    "TopK",
    "TurnClock",
    "char_mask",
    "fuzzy_score",
    "masks_of",
    "name_text",
    "path_score",
    "path_tail",
]

#: One turn of palette work on the UI thread (rule 69).
PALETTE_TURN_MS: Final = 8.0
#: Names, masks, segments or candidates between two clock reads (rule 69).
PALETTE_CHECK_EVERY: Final = 64
#: Characters scored and masked: a name's first; in path mode also its parent path's last.
FUZZY_NAME_MAX: Final = 256
#: Start positions :func:`fuzzy_score` tries per candidate (the query's first character).
FUZZY_STARTS: Final = 8
#: Results the palette keeps (3.4 #3).
PALETTE_MAX_RESULTS: Final = 50
#: Added to a command's score, so an equally matching command ranks first (3.4 #4).
COMMAND_BONUS: Final = 24
#: Longest text scored in path mode: a parent path's last 256 characters, "/" and a name's
#: first 256 (:func:`path_tail`, :func:`path_score`).
PATH_TEXT_MAX: Final = 2 * FUZZY_NAME_MAX + 1
#: Bytes accounted per live segment beyond the arrays: its key tuple, its list slot and its
#: entry in the node index (3.8: "96 B per segment").
SEGMENT_BYTES: Final = 96

# -- score weights (contract 4.2.3) ----------------------------------------------------------------
_PER_CHAR: Final = 16
_CONSECUTIVE: Final = 8
_BOUNDARY_BONUS: Final = 10
_GAP_MAX: Final = 8
#: The characters after which a match is at a word boundary.
_SEPARATORS: Final = "_-. /"
_BOUNDARY: Final = frozenset(_SEPARATORS)

# -- masks -----------------------------------------------------------------------------------------
_OTHER_FIRST: Final = 41  #: first of the bits that hold hashed characters
_OTHER_BITS: Final = 23  #: bits 41-63
_ALL_BITS: Final = (1 << 64) - 1
#: Fewest slots and segment-table rows the arena allocates.
_MIN_SLOTS: Final = 1_024
_MIN_ROWS: Final = 64
#: Most masks one vectorised step of a compaction moves (bounds its index temporaries).
_COMPACT_BATCH: Final = 65_536
#: The reservation is rounded up to this (so ``reserve`` runs rarely).
_RESERVE_GRANULE: Final = 64 * 1_024
#: Segment ids: the row in the low 32 bits, the segment's serial above them.
_ROW_BITS: Final = 32
_ROW_MASK: Final = (1 << _ROW_BITS) - 1
#: Bytes of one row of the segment table (start, count, cap, path mask, serial, file id) plus
#: its key slot.
_ROW_BYTES: Final = 6 * 8 + 8
#: Bytes of one arena slot: its mask (uint64) and its owner row (int32).
_SLOT_BYTES: Final = 8 + 4


def _bit_of(ch: str) -> int:
    o = ord(ch)
    if 97 <= o <= 122:
        return 1 << (o - 97)
    if 48 <= o <= 57:
        return 1 << (26 + o - 48)
    i = _SEPARATORS.find(ch)
    if i >= 0:
        return 1 << (36 + i)
    return 1 << (_OTHER_FIRST + o % _OTHER_BITS)


#: The bit of every ASCII character (the common case: one dict lookup per distinct character).
_ASCII_BITS: Final[dict[str, int]] = {chr(o): _bit_of(chr(o)) for o in range(128)}


def _mask_folded(folded: str) -> int:
    """The mask of an already folded text (0.9 µs for a 15-character name)."""
    m = 0
    get = _ASCII_BITS.get
    for ch in set(folded):
        b = get(ch)
        m |= b if b is not None else 1 << (_OTHER_FIRST + ord(ch) % _OTHER_BITS)
    return m


def char_mask(text: str) -> int:
    """The 64-bit set of the characters of ``text.casefold()``: ``a``-``z`` bits 0-25, ``0``-``9``
    bits 26-35, ``_ - . space /`` bits 36-40, any other character hashed into bits 41-63 (module
    notes). Folding twice changes nothing, so a query's folded text may be passed as it is. The
    whole text is masked (callers cap it: :func:`masks_of`, :func:`path_tail`). Any thread."""
    return _mask_folded(text.casefold())


def masks_of(names: Sequence[str], start: int, stop: int) -> NDArray[np.uint64]:
    """The masks of ``names[start:stop]`` (slice semantics), each of the name's first
    :data:`FUZZY_NAME_MAX` characters folded: 0.9 µs per realistic name, 1.2-8 µs per
    1,000-character ASCII or CJK name. Any thread."""
    part = names[operator.index(start) : operator.index(stop)]
    return np.fromiter(
        (_mask_folded(name[:FUZZY_NAME_MAX].casefold()) for name in part),
        dtype=np.uint64,
        count=len(part),
    )


# -- scoring ---------------------------------------------------------------------------------------
def name_text(name: str) -> tuple[str, str | None]:
    """``(folded, original)``: the text :func:`fuzzy_score` scores for ``name`` (its first
    :data:`FUZZY_NAME_MAX` characters folded, at most 256 characters) and the original
    characters aligned with it for the lower-to-upper boundary bonus, or None when folding
    changed the length ("ß" -> "ss": positions no longer line up, so no case bonus). Every
    character of ``folded`` is covered by the name's mask (:func:`masks_of`)."""
    head = name[:FUZZY_NAME_MAX]
    folded = head.casefold()
    if len(folded) == len(head):
        return folded, head
    return folded[:FUZZY_NAME_MAX], None


def path_tail(parent_path: str) -> str:
    """The folded part of the path-mode text that comes from a node's path (3.4 #3): the last
    :data:`FUZZY_NAME_MAX` characters of ``parent_path`` folded (at most 256), ending with
    ``"/"`` (the root ``"/"`` stays ``"/"``). A segment's path mask is the mask of this text, so
    it covers every character :func:`path_score` takes from the path."""
    tail = parent_path[-FUZZY_NAME_MAX:].casefold()[-FUZZY_NAME_MAX:]
    return tail if tail.endswith("/") else tail + "/"


def fuzzy_score(text_folded: str, query_folded: str, original: str | None = None) -> int | None:
    """The fuzzy score of ``query_folded`` in ``text_folded[:FUZZY_NAME_MAX]``, or None unless the
    query is a subsequence of it (the empty query scores 0).

    Greedy subsequence matches from at most :data:`FUZZY_STARTS` occurrences of the query's
    first character; the best one counts. Each matched character scores 16, +8 when it follows
    the previous match directly, +10 at a boundary (the text's start, after ``_ - . space /``,
    or a lower-to-upper change in ``original``), minus its gap to the previous match (or, for the
    first character, its distance from the start), at most 8 per gap. So a prefix match outranks
    a boundary match, which outranks a match in a word's middle, and consecutive characters
    outrank scattered ones. ``original`` counts only when it is as long as ``text_folded``
    (aligned; :func:`name_text` gives it). At most about 9 µs per adversarial candidate [PL2].
    Any thread."""
    return _score(text_folded, query_folded, original, FUZZY_NAME_MAX)


def path_score(tail_folded: str, name: str, query_folded: str) -> int | None:
    """The path-mode score (3.4 #3) of ``query_folded`` in ``tail_folded`` (:func:`path_tail` of
    the node's path) + the name's folded first 256 characters (:func:`name_text`), at most
    :data:`PATH_TEXT_MAX` characters: every scored character is covered by the segment's path
    mask or the name's mask. Boundaries come from separators only (``/`` starts every path
    component). None when the query is not a subsequence. Any thread."""
    folded, _ = name_text(name)
    return _score(tail_folded + folded, query_folded, None, PATH_TEXT_MAX)


def _score(text: str, query: str, original: str | None, limit: int) -> int | None:
    m = len(query)
    if m == 0:
        return 0
    camel = original is not None and len(original) == len(text)
    orig = original if original is not None and camel else ""
    if len(text) > limit:
        text = text[:limit]
        orig = orig[:limit]
    if m > len(text):
        return None
    first = query[0]
    find = text.find
    pos = find(first)
    if pos < 0:
        return None
    rest = query[1:]
    best: int | None = None
    starts = 0
    while pos >= 0 and starts < FUZZY_STARTS:
        starts += 1
        s = _PER_CHAR - (pos if pos < _GAP_MAX else _GAP_MAX)
        if (
            pos == 0
            or text[pos - 1] in _BOUNDARY
            or (camel and orig[pos].isupper() and orig[pos - 1].islower())
        ):
            s += _BOUNDARY_BONUS
        prev = pos
        for ch in rest:
            j = find(ch, prev + 1)
            if j < 0:
                # a later start only leaves a suffix of the text: it cannot match either
                return best
            gap = j - prev - 1
            if gap == 0:
                s += _PER_CHAR + _CONSECUTIVE
            else:
                s += _PER_CHAR - (gap if gap < _GAP_MAX else _GAP_MAX)
            if text[j - 1] in _BOUNDARY or (camel and orig[j].isupper() and orig[j - 1].islower()):
                s += _BOUNDARY_BONUS
            prev = j
        if best is None or s > best:
            best = s
        pos = find(first, pos + 1)
    return best


# -- ranking ---------------------------------------------------------------------------------------
@dataclass(order=True, slots=True)
class Ranked:
    """One ranked palette entry: ordered by ``key`` = ``(score + bonus, -len(text), recency)``
    (greater is better); ``item`` is the caller's entry and never compared."""

    key: tuple[int, int, int]
    item: object = field(compare=False)


class TopK:
    """The best ``k`` :class:`Ranked` entries pushed so far (a bounded min-heap): O(log k) per
    push; an entry whose key equals the weakest kept one does not enter, so among equal keys
    the entries pushed first are kept and listed first. UI thread."""

    __slots__ = ("_heap", "_k", "_seq")

    def __init__(self, k: int = PALETTE_MAX_RESULTS) -> None:
        k = operator.index(k)
        if k < 1:
            raise ValueError(f"TopK needs k >= 1, not {k}")
        self._k = k
        self._heap: list[tuple[tuple[int, int, int], int, Ranked]] = []
        self._seq = itertools.count()

    @property
    def k(self) -> int:
        return self._k

    def __len__(self) -> int:
        return len(self._heap)

    def would_enter(self, key: tuple[int, int, int]) -> bool:
        """Whether an entry with ``key`` would enter now (lets a caller skip building it)."""
        return len(self._heap) < self._k or key > self._heap[0][0]

    def push(self, r: Ranked) -> bool:
        """Offer ``r``; True when it entered the top ``k`` (the caller then captures what the
        entry needs to stay usable, such as its parent path, 3.4 #3)."""
        entry = (r.key, -next(self._seq), r)
        heap = self._heap
        if len(heap) < self._k:
            heapq.heappush(heap, entry)
            return True
        if r.key > heap[0][0]:
            heapq.heapreplace(heap, entry)
            return True
        return False

    def best(self) -> list[Ranked]:
        """The kept entries, best first (equal keys: pushed first, first)."""
        return [e[2] for e in sorted(self._heap, reverse=True)]

    def clear(self) -> None:
        self._heap.clear()


# -- the turn clock --------------------------------------------------------------------------------
class TurnClock:
    """Bounds one event-loop turn of palette work (rule 69): :meth:`start` at the turn's start,
    :meth:`tick` after every item (or every ``n`` items); every :data:`PALETTE_CHECK_EVERY`
    items it reads ``clock`` and, once ``budget_ms`` have passed since :meth:`start`, answers
    True (the turn is over) until the next :meth:`start`. UI thread."""

    __slots__ = ("_budget_s", "_clock", "_count", "_over", "_reads", "_t0")

    def __init__(
        self, budget_ms: float = PALETTE_TURN_MS, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        budget = float(budget_ms)
        if not (math.isfinite(budget) and budget > 0):
            raise ValueError(
                f"budget_ms must be a positive number of milliseconds, not {budget_ms!r}"
            )
        self._budget_s = budget / 1000.0
        self._clock = clock
        self._count = 0
        self._over = False
        self._reads = 0
        self._t0 = 0.0
        self.start()

    def start(self) -> None:
        """Begin a turn: the budget counts from now."""
        self._count = 0
        self._over = False
        self._t0 = self._clock()
        self._reads += 1

    def tick(self, n: int = 1) -> bool:
        """Count ``n`` finished items; True when the turn's time is used up (checked every
        :data:`PALETTE_CHECK_EVERY` items, then sticky until :meth:`start`)."""
        if self._over:
            return True
        self._count += n
        if self._count < PALETTE_CHECK_EVERY:
            return False
        self._count = 0
        self._reads += 1
        if self._clock() - self._t0 >= self._budget_s:
            self._over = True
        return self._over

    @property
    def over(self) -> bool:
        """True once a check found the turn's time used up (no clock read)."""
        return self._over

    @property
    def budget_ms(self) -> float:
        """The turn's budget in milliseconds."""
        return self._budget_s * 1000.0

    @property
    def reads(self) -> int:
        """Clock reads so far (:meth:`start` included): the cost the check cadence bounds."""
        return self._reads

    def elapsed_ms(self) -> float:
        """Milliseconds since :meth:`start` (reads the clock)."""
        self._reads += 1
        return (self._clock() - self._t0) * 1000.0


# -- the mask arena --------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Segment:
    """One tree node's names in the arena (:meth:`MaskArena.info`)."""

    key: tuple[int, int, int]  #: (node id, node gen, id(names list)): stale on any mismatch
    file_id: int
    start: int  #: first slot of its range (it moves when the arena relocates or compacts it)
    count: int  #: names masked so far; it grows as :meth:`MaskArena.extend` masks more
    path_mask: int  #: char_mask of path_tail(the node's path)


def _round_up(nbytes: int) -> int:
    return -(-nbytes // _RESERVE_GRANULE) * _RESERVE_GRANULE


class MaskArena:
    """Every loaded name's mask in one array, one segment per tree node (module notes, 3.4 #2).

    UI thread only. ``reserve(total)`` keeps ``total`` bytes reserved for the arena and answers
    whether it could (False: refused growth); ``reserve(0)`` releases them."""

    __slots__ = (
        "_by_node",
        "_cap",
        "_count",
        "_dead",
        "_end",
        "_file",
        "_free",
        "_keys",
        "_live",
        "_masked",
        "_masks",
        "_owner",
        "_pmask",
        "_refused",
        "_reserve",
        "_reserved",
        "_rows",
        "_serial",
        "_start",
        "_sweep",
        "_tag",
    )

    def __init__(self, reserve: Callable[[int], bool]) -> None:
        self._reserve = reserve
        self._reserved = 0
        self._refused = False
        self._serial = 0  # never reset: an id is never given to two segments
        self._masks: NDArray[np.uint64]
        self._owner: NDArray[np.int32]
        self._start: NDArray[np.int64]
        self._count: NDArray[np.int64]
        self._cap: NDArray[np.int64]
        self._pmask: NDArray[np.uint64]
        self._tag: NDArray[np.int64]
        self._file: NDArray[np.int64]
        self._keys: list[tuple[int, int, int] | None]
        self._free: list[int]
        self._by_node: dict[int, int]
        self._end = 0
        self._dead = 0
        self._rows = 1
        self._live = 0
        self._masked = 0
        self._sweep = 1
        self._clear()

    def _clear(self) -> None:
        self._masks = np.zeros(0, dtype=np.uint64)
        self._owner = np.zeros(0, dtype=np.int32)
        self._start = np.zeros(_MIN_ROWS, dtype=np.int64)
        self._count = np.zeros(_MIN_ROWS, dtype=np.int64)
        self._cap = np.zeros(_MIN_ROWS, dtype=np.int64)
        self._pmask = np.zeros(_MIN_ROWS, dtype=np.uint64)
        self._tag = np.zeros(_MIN_ROWS, dtype=np.int64)
        self._file = np.zeros(_MIN_ROWS, dtype=np.int64)
        self._keys = [None] * _MIN_ROWS
        self._free = []
        self._by_node = {}
        self._end = 0  # slots handed out to segment ranges (live, slack or dead)
        self._dead = 0  # slots in [0, end) that belong to no live segment
        self._rows = 1  # row 0 is the "no segment" row: owner of every unmasked slot
        self._live = 0
        self._masked = 0
        self._sweep = 1

    # -- figures -----------------------------------------------------------------------------------
    @property
    def nbytes(self) -> int:
        """Bytes the arena holds: both slot arrays, the segment table and
        :data:`SEGMENT_BYTES` per live segment (what the reservation covers)."""
        return (
            self._masks.nbytes
            + self._owner.nbytes
            + len(self._keys) * _ROW_BYTES
            + self._live * SEGMENT_BYTES
        )

    @property
    def reserved(self) -> int:
        """Bytes the ``reserve`` callable holds for the arena now."""
        return self._reserved

    @property
    def capacity(self) -> int:
        """Slots allocated (masks the arena can hold before its arrays grow)."""
        return len(self._masks)

    @property
    def used_slots(self) -> int:
        """Slots handed out to segment ranges: masked, slack or dead. Once half of them are
        dead the arena compacts at its first chance (module notes); it never lets three
        quarters be dead."""
        return self._end

    @property
    def live_segments(self) -> int:
        return self._live

    @property
    def masked_names(self) -> int:
        """Names masked in live segments (what a prefilter covers)."""
        return self._masked

    @property
    def dead_slots(self) -> int:
        """Slots of dropped or moved ranges not reclaimed yet (compaction at half)."""
        return self._dead

    @property
    def refused(self) -> bool:
        """True when ``reserve`` refused a growth and names were left unmasked; cleared by
        the next growth it grants and by :meth:`release`."""
        return self._refused

    # -- segments ----------------------------------------------------------------------------------
    def segment(self, key: tuple[int, int, int], file_id: int, path: str) -> int:
        """The id of the segment of ``key`` (``(node id, node gen, id(names list))``), added
        empty when missing. A segment of the same node with another key is stale (its node
        was rebased, refreshed or unloaded): it is dropped first (its range zeroed). ``path``
        is the node's path (its :func:`path_tail` gives the path mask); ``file_id`` its file.
        O(1) to find; it compacts only when three quarters of the arena are dead."""
        if type(key) is not tuple or len(key) != 3:
            if len(key) != 3:
                raise ValueError(f"a segment key is (node id, gen, id(names)), not {key!r}")
            key = (key[0], key[1], key[2])
        row = self._by_node.get(key[0])
        if row is not None and self._keys[row] == key:
            return (int(self._tag[row]) << _ROW_BITS) | row
        norm = (operator.index(key[0]), operator.index(key[1]), operator.index(key[2]))
        if row is not None:
            self._drop_row(row)
        row = self._new_row()
        self._serial += 1
        self._tag[row] = self._serial
        self._keys[row] = norm
        self._file[row] = operator.index(file_id)
        self._pmask[row] = _mask_folded(path_tail(path))
        self._start[row] = 0
        self._count[row] = 0
        self._cap[row] = 0
        self._by_node[norm[0]] = row
        self._live += 1
        self._account()
        self._maybe_compact(forced_only=True)
        return (self._serial << _ROW_BITS) | row

    def info(self, seg: int) -> Segment | None:
        """The segment ``seg`` as it is now, or None once it was dropped."""
        row = self._row_of(seg)
        if row is None:
            return None
        key = self._keys[row]
        if key is None:  # a live row always has its key
            return None
        return Segment(
            key=key,
            file_id=int(self._file[row]),
            start=int(self._start[row]),
            count=int(self._count[row]),
            path_mask=int(self._pmask[row]),
        )

    def extend(self, seg: int, names: Sequence[str], clock: TurnClock) -> bool:
        """Mask more of ``names`` (the segment's node's names list, only ever appended to while
        the key holds) into segment ``seg``, :data:`PALETTE_CHECK_EVERY` names between clock
        checks, until ``clock`` says the turn is over. True when every name is masked (or the
        arena could not grow: :attr:`refused`). A list shorter than the masked count is masked
        again from its start. Raises :class:`KeyError` for a dropped segment."""
        row = self._row_of(seg)
        if row is None:
            raise KeyError(f"segment {seg} was dropped")
        if self._dead:
            self._maybe_compact(clock)
        n = len(names)
        count = int(self._count[row])
        if n < count:
            self._unmask(row)
            count = 0
        if count >= n:
            return True
        if clock.over:
            return False
        if n > int(self._cap[row]) and not self._make_room(row, n):
            self._refused = True
            return True
        start = int(self._start[row])
        masks = self._masks
        pos = count
        while pos < n:
            stop = min(n, pos + PALETTE_CHECK_EVERY)
            masks[start + pos : start + stop] = masks_of(names, pos, stop)
            done = stop - pos
            pos = stop
            if clock.tick(done):
                break
        self._owner[start + count : start + pos] = row
        self._count[row] = pos
        self._masked += pos - count
        return pos >= n

    def drop_missing(
        self, live: Callable[[tuple[int, int, int]], bool], clock: TurnClock | None = None
    ) -> bool:
        """Drop every segment whose key ``live(key)`` rejects (its node is gone or changed):
        its range is zeroed and counted dead. With ``clock`` the sweep stops when the turn is
        over and the next call resumes it; True when the sweep reached the last segment (always
        without ``clock``)."""
        row = 1 if clock is None else self._sweep
        nrows = self._rows
        keys = self._keys
        if clock is not None and clock.over:
            return row >= nrows
        if self._dead:
            self._maybe_compact(clock)
        while row < nrows:
            key = keys[row]
            if key is not None and not live(key):
                self._drop_row(row)
            row += 1
            if clock is not None and clock.tick():
                break
        done = row >= nrows
        self._sweep = 1 if done else row
        self._maybe_compact(clock)
        self._account()
        return done

    def drop_file(self, file_id: int) -> None:
        """Drop every segment of file ``file_id`` (the file closed)."""
        fid = operator.index(file_id)
        n = self._rows
        rows = np.flatnonzero((self._tag[:n] != 0) & (self._file[:n] == fid))
        for row in rows.tolist():
            self._drop_row(int(row))
        self._maybe_compact()
        self._account()

    def candidates(
        self, query_mask: int, by_path: bool
    ) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        """``(segment ids, rows)`` of every masked name that passes the prefilter of
        ``query_mask`` (:func:`char_mask` of the folded query), in arena order: one NumPy
        expression over the whole arena (rule 69). By name, a mask must hold every bit of the
        query; by path (``by_path``), every bit the segment's path mask lacks. A row is the
        name's index in its node's names list."""
        end = self._end
        if end == 0:
            return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
        qm = np.uint64(operator.index(query_mask) & _ALL_BITS)
        masks = self._masks[:end]
        if by_path:
            # (mask | path mask) holds the query <=> mask holds query & ~path mask; in place
            have = self._pmask[self._owner[:end]]
            np.bitwise_or(have, masks, out=have)
            np.bitwise_and(have, qm, out=have)
            hit = np.flatnonzero(have == qm)
        else:
            hit = np.flatnonzero((masks & qm) == qm)
        own = self._owner[hit]
        keep = own != 0
        if not keep.all():
            hit = hit[keep]
            own = own[keep]
        rows = hit - self._start[own]
        sids = (self._tag[own] << _ROW_BITS) | own
        return sids.astype(np.intp, copy=False), rows.astype(np.intp, copy=False)

    def release(self) -> None:
        """Forget every segment and give the reservation back (``reserve(0)``). The arena
        stays usable; ids given before never become valid again."""
        self._clear()
        self._refused = False
        if self._reserved:
            self._reserved = 0
            self._reserve(0)

    # -- internals ---------------------------------------------------------------------------------
    def _row_of(self, seg: int) -> int | None:
        sid = operator.index(seg)
        row = sid & _ROW_MASK
        serial = sid >> _ROW_BITS
        if serial <= 0 or not 0 < row < self._rows or int(self._tag[row]) != serial:
            return None
        return row

    def _new_row(self) -> int:
        if self._free:
            return self._free.pop()
        row = self._rows
        if row >= len(self._keys):
            size = 2 * len(self._keys)
            self._start = _grown(self._start, size)
            self._count = _grown(self._count, size)
            self._cap = _grown(self._cap, size)
            self._pmask = _grown(self._pmask, size)
            self._tag = _grown(self._tag, size)
            self._file = _grown(self._file, size)
            self._keys.extend([None] * (size - len(self._keys)))
        self._rows = row + 1
        return row

    def _unmask(self, row: int) -> None:
        start = int(self._start[row])
        count = int(self._count[row])
        if count:
            self._masks[start : start + count] = 0
            self._owner[start : start + count] = 0
        self._masked -= count
        self._count[row] = 0

    def _drop_row(self, row: int) -> None:
        start = int(self._start[row])
        cap = int(self._cap[row])
        self._unmask(row)
        if cap:
            if start + cap == self._end:
                self._end = start  # the last range: handed back at once
            else:
                self._dead += cap
        key = self._keys[row]
        self._keys[row] = None
        if key is not None and self._by_node.get(key[0]) == row:
            del self._by_node[key[0]]
        self._tag[row] = 0
        self._cap[row] = 0
        self._start[row] = 0
        self._pmask[row] = 0
        self._file[row] = 0
        self._free.append(row)
        self._live -= 1
        # a trailing range handed back never leaves more dead slots than slots
        self._dead = min(self._dead, self._end)

    def _make_room(self, row: int, n: int) -> bool:
        """Give ``row`` room for ``n`` masks: grow it in place when its range is the last one,
        else move its masks to a range of max(n, 2 x cap) slots at the end (the old range is
        dead). False when the arena could not grow."""
        start = int(self._start[row])
        cap = int(self._cap[row])
        count = int(self._count[row])
        if cap and start + cap == self._end:
            if not self._ensure_slots(start + n):
                return False
            self._cap[row] = n
            self._end = start + n
            return True
        new_cap = n if cap == 0 else max(n, 2 * cap)
        new_start = self._end
        if not self._ensure_slots(new_start + new_cap):
            return False
        if count:
            self._masks[new_start : new_start + count] = self._masks[start : start + count]
            self._owner[new_start : new_start + count] = row
            self._masks[start : start + count] = 0
            self._owner[start : start + count] = 0
        self._dead += cap
        self._start[row] = new_start
        self._cap[row] = new_cap
        self._end = new_start + new_cap
        self._maybe_compact(forced_only=True)
        return True

    def _ensure_slots(self, need: int) -> bool:
        size = len(self._masks)
        if need <= size:
            return True
        new_size = max(need, 2 * size, _MIN_SLOTS)
        if not self._account(self.nbytes + (new_size - size) * _SLOT_BYTES):
            return False
        self._refused = False
        masks = np.zeros(new_size, dtype=np.uint64)
        owner = np.zeros(new_size, dtype=np.int32)
        masks[: self._end] = self._masks[: self._end]
        owner[: self._end] = self._owner[: self._end]
        self._masks = masks
        self._owner = owner
        return True

    def _maybe_compact(self, clock: TurnClock | None = None, *, forced_only: bool = False) -> None:
        """Compact when half of the used slots are dead: at once without ``clock``, else only
        in the first half of the clock's turn (a compaction costs 3-8 ms at 200,000 masks, so
        a turn stays well under twice its budget); three quarters dead compacts at once
        whatever the turn (the live part is small then)."""
        dead = self._dead
        if not dead:
            return
        if 4 * dead >= 3 * self._end:
            self._compact()
            return
        if forced_only or 2 * dead < self._end:
            return
        if clock is None or (not clock.over and clock.elapsed_ms() <= clock.budget_ms / 2):
            self._compact()

    def _compact(self) -> None:
        """Pack every live range (masked part and slack) to the front, in slot order, into
        fresh arrays: a few NumPy calls per batch of at most :data:`_COMPACT_BATCH` moved
        masks (so the index temporaries stay under 3 MB whatever the arena's size), and one
        slice copy per segment larger than a batch; about 2 ms for 200,000 masks in 50,000
        segments."""
        n = self._rows
        rows = np.flatnonzero((self._tag[:n] != 0) & (self._cap[:n] > 0))
        old_size = len(self._masks)
        if rows.size == 0:
            total = 0
            new_size = min(old_size, _MIN_SLOTS)
            masks = np.zeros(new_size, dtype=np.uint64)
            owner = np.zeros(new_size, dtype=np.int32)
        else:
            starts = self._start[rows]
            order = np.argsort(starts, kind="stable")
            rows = rows[order]
            starts = starts[order]
            caps = self._cap[rows]
            counts = self._count[rows]
            new_starts = np.zeros_like(caps)
            np.cumsum(caps[:-1], out=new_starts[1:])
            total = int(caps.sum())
            new_size = (
                old_size if old_size <= 4 * max(total, _MIN_SLOTS) else max(2 * total, _MIN_SLOTS)
            )
            masks = np.zeros(new_size, dtype=np.uint64)
            owner = np.zeros(new_size, dtype=np.int32)
            ends = np.cumsum(counts)  # moved masks up to and including each segment
            old_masks = self._masks
            i = 0
            nseg = len(rows)
            while i < nseg:
                c = int(counts[i])
                if c >= _COMPACT_BATCH:  # one big segment: a slice copy
                    src0 = int(starts[i])
                    dst0 = int(new_starts[i])
                    masks[dst0 : dst0 + c] = old_masks[src0 : src0 + c]
                    owner[dst0 : dst0 + c] = rows[i]
                    i += 1
                    continue
                before = int(ends[i]) - c
                j = int(np.searchsorted(ends, before + _COMPACT_BATCH, side="right"))
                j = max(j, i + 1)
                cnt = counts[i:j]
                moved = int(cnt.sum())
                if moved:
                    first = np.zeros_like(cnt)  # each segment's first moved mask in the batch
                    np.cumsum(cnt[:-1], out=first[1:])
                    within = np.arange(moved, dtype=np.int64) - np.repeat(first, cnt)
                    src = np.repeat(starts[i:j], cnt) + within
                    dst = np.repeat(new_starts[i:j], cnt) + within
                    masks[dst] = old_masks[src]
                    owner[dst] = np.repeat(rows[i:j].astype(np.int32), cnt)
                i = j
            self._start[rows] = new_starts
        self._masks = masks
        self._owner = owner
        self._end = total
        self._dead = 0
        if new_size < old_size:
            self._account()

    def _account(self, need: int | None = None) -> bool:
        """Make the reservation cover ``need`` bytes (default: :attr:`nbytes`), rounded up to
        64 KiB; give back what is more than four granules above it. False when ``reserve``
        refused a growth (nothing changed then)."""
        nbytes = self.nbytes if need is None else need
        if nbytes <= self._reserved:
            if self._reserved - nbytes > 4 * _RESERVE_GRANULE:
                target = _round_up(nbytes)
                self._reserve(target)
                self._reserved = target
            return True
        target = _round_up(nbytes)
        if not self._reserve(target):
            return False
        self._reserved = target
        return True


def _grown[T: np.generic](array: NDArray[T], size: int) -> NDArray[T]:
    out = np.zeros(size, dtype=array.dtype)
    out[: len(array)] = array
    return out

"""What the command palette lists and how it ranks it (Milestone 5b contract 4.4.2, 3.4, 5.2,
rule 69; [PL1][PL2]). UI thread only.

* :class:`CommandSource` lists every enabled, visible registry action except ``tree.*`` (their
  texts without mnemonics, their menus as "Data › Number Format › Float", their first shortcut in
  the platform's notation, their check state) and the Open Recent entries ("Open Recent:
  {name}", menu "File"), in menu order, in well under 1 ms for 145 actions;
  :meth:`CommandSource.run` triggers an entry on the next event-loop turn
  (``QTimer.singleShot(0, ...)``), so an action that depends on the focus sees the window's
  focus as it was before the palette opened.
* :class:`ObjectSource` keeps the masks of every name the tree has loaded in one
  :class:`~tinyh5.services.fuzzy.MaskArena`: one segment per tree node keyed ``(node.id,
  node.gen, id(node.names))``, so a node the tree rebased, refreshed or unloaded never feeds a
  stale row (the key no longer matches and its segment is dropped). :meth:`ObjectSource.build`
  masks in turns of :data:`~tinyh5.services.fuzzy.PALETTE_TURN_MS` from the palette's first open
  and again whenever the tree's ``store_version`` moved (only new names cost work: segments
  already masked answer at once). A closed file's segments go at once (``rowsRemoved`` /
  ``modelReset`` of the tree), and the arena's ``decoded_strings`` lease (``force=True``,
  contract 3.8) returns to zero when no file is open.
* :meth:`ObjectSource.scan` ranks the loaded names for a query in turns: one NumPy prefilter
  over the whole arena (``MaskArena.candidates``), then the candidates scored with
  ``fuzzy_score`` (``path_score`` for a ``/`` query) and kept in a bounded
  :class:`~tinyh5.services.fuzzy.TopK`. A query typed while the masks are incomplete scores the
  masked part first; the build then continues inside the scan's turns and records which rows
  it masked (per segment, a row range), and the next prefilter keeps only those rows, so no
  name is scored twice and none is missed.
* :class:`PaletteScan` is one query's ranking: the commands scored in one call (with
  :data:`~tinyh5.services.fuzzy.COMMAND_BONUS`), then the object scan's turns; the empty query
  lists the recent picks and every command in menu order.

Helpers: :func:`shortcut_text` (a key sequence in a platform's notation, macOS symbols even on
another host), :func:`strip_mnemonics`, :func:`match_positions` (the matched characters of
the score's best start, for bold drawing) and :func:`highlight_spans`.
"""

from __future__ import annotations

import contextlib
import operator
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import shiboken6
from numpy.typing import NDArray
from PySide6.QtCore import QKeyCombination, QModelIndex, QPersistentModelIndex, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QMenu

from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.services.describe import display_text
from tinyh5.services.fuzzy import (
    COMMAND_BONUS,
    FUZZY_NAME_MAX,
    FUZZY_STARTS,
    PALETTE_MAX_RESULTS,
    PALETTE_TURN_MS,
    MaskArena,
    Ranked,
    TopK,
    TurnClock,
    char_mask,
    fuzzy_score,
    name_text,
    path_score,
    path_tail,
)
from tinyh5.services.palette_types import CommandEntry, ObjectEntry, PaletteQuery
from tinyh5.ui.actions import ACTION_IDS, RECENT_ACTION_NAME, ActionRegistry
from tinyh5.ui.tree.model import FlatTreeModel, FNode

__all__ = [
    "MENU_SEP",
    "RECENT_PREFIX",
    "CommandSource",
    "ObjectHit",
    "ObjectScan",
    "ObjectSource",
    "PaletteScan",
    "highlight_spans",
    "key_at",
    "match_positions",
    "shortcut_text",
    "strip_mnemonics",
]

#: Between the levels of a command's menu ("Data › Number Format › Float").
MENU_SEP: Final = " › "
#: ``CommandEntry.action_id`` of an Open Recent entry: this prefix and the file's path.
RECENT_PREFIX: Final = f"{RECENT_ACTION_NAME}:"
#: The menu of an action no menu holds, by its id's prefix.
_MENU_BY_PREFIX: Final[dict[str, str]] = {
    "file": "File",
    "edit": "Edit",
    "go": "Go",
    "view": "View",
    "data": "Data",
    "plot": "Plot",
    "image": "Image",
    "help": "Help",
}
#: Candidates converted to Python ints at a time while scoring (bounds one ``tolist``).
_SCORE_BATCH: Final = 2_048
#: Work items one prefilter counts toward the turn (a NumPy pass over the whole arena costs
#: about what 64 scored candidates do).
_PREFILTER_ITEMS: Final = 64
#: Score weights of ``services.fuzzy`` (contract 4.2.3), for :func:`match_positions`.
_PER_CHAR: Final = 16
_CONSECUTIVE: Final = 8
_BOUNDARY_BONUS: Final = 10
_GAP_MAX: Final = 8
_BOUNDARY: Final = frozenset("_-. /")

# -- macOS notation on another host ---------------------------------------------------------------
_MAC_MODIFIERS: Final = (
    (Qt.KeyboardModifier.MetaModifier, "⌃"),
    (Qt.KeyboardModifier.AltModifier, "⌥"),
    (Qt.KeyboardModifier.ShiftModifier, "⇧"),
    (Qt.KeyboardModifier.ControlModifier, "⌘"),
)
_MAC_KEYS: Final[dict[Qt.Key, str]] = {
    Qt.Key.Key_Left: "←",
    Qt.Key.Key_Right: "→",
    Qt.Key.Key_Up: "↑",
    Qt.Key.Key_Down: "↓",
    Qt.Key.Key_Return: "↵",
    Qt.Key.Key_Enter: "⌤",
    Qt.Key.Key_Backspace: "⌫",
    Qt.Key.Key_Delete: "⌦",
    Qt.Key.Key_Escape: "⎋",
    Qt.Key.Key_Tab: "⇥",
    Qt.Key.Key_PageUp: "⇞",
    Qt.Key.Key_PageDown: "⇟",
    Qt.Key.Key_Home: "↖",
    Qt.Key.Key_End: "↘",
}
_MODIFIER_MASK: Final = (
    Qt.KeyboardModifier.ShiftModifier
    | Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)


def _mac_text(combo: QKeyCombination) -> str:
    mods = combo.keyboardModifiers()
    out = "".join(symbol for flag, symbol in _MAC_MODIFIERS if mods & flag)
    key = combo.key()
    name = _MAC_KEYS.get(key)
    if name is None:
        name = QKeySequence(QKeyCombination(key)).toString(QKeySequence.SequenceFormat.PortableText)
    return out + name


def key_at(sequence: QKeySequence, i: int) -> QKeyCombination:
    """Key ``i`` of ``sequence`` (``QKeySequence[i]``; the stub lacks ``__getitem__``)."""
    combo: QKeyCombination = sequence[i]  # type: ignore[index]  # PySide6 stub gap
    return combo


def shortcut_text(sequence: QKeySequence, platform: str = sys.platform) -> str:
    """``sequence`` in the notation of ``platform``: Qt's native text when ``platform`` is the
    running one ("⇧⌘F" on macOS, "Ctrl+Shift+F" elsewhere), macOS symbols drawn by hand for
    ``"darwin"`` on another host, Qt's portable text for any other platform. ``""`` for an
    empty sequence."""
    if sequence.isEmpty():
        return ""
    if platform == sys.platform:
        return sequence.toString(QKeySequence.SequenceFormat.NativeText)
    if platform == "darwin":
        return ", ".join(_mac_text(key_at(sequence, i)) for i in range(sequence.count()))
    return sequence.toString(QKeySequence.SequenceFormat.PortableText)


def strip_mnemonics(text: str) -> str:
    """A menu text without its mnemonic markers: "&Open" -> "Open", "A && B" -> "A & B"."""
    return text.replace("&&", "\0").replace("&", "").replace("\0", "&")


# -- highlight positions --------------------------------------------------------------------------
def match_positions(
    text_folded: str, query_folded: str, original: str | None = None, limit: int = FUZZY_NAME_MAX
) -> tuple[int, ...] | None:
    """The positions in ``text_folded[:limit]`` of the characters ``fuzzy_score`` matched for
    ``query_folded``: the greedy subsequence from the best of the first
    :data:`~tinyh5.services.fuzzy.FUZZY_STARTS` occurrences of the query's first character,
    with the score's weights (so the bold characters are the scored ones). None when the
    query is not a subsequence; ``()`` for the empty query."""
    m = len(query_folded)
    if m == 0:
        return ()
    text = text_folded[:limit]
    camel = original is not None and len(original) == len(text_folded)
    orig = original[:limit] if original is not None and camel else ""
    if m > len(text):
        return None
    first = query_folded[0]
    rest = query_folded[1:]
    find = text.find
    pos = find(first)
    best: tuple[int, tuple[int, ...]] | None = None
    starts = 0
    while pos >= 0 and starts < FUZZY_STARTS:
        starts += 1
        s = _PER_CHAR - min(pos, _GAP_MAX)
        if (
            pos == 0
            or text[pos - 1] in _BOUNDARY
            or (camel and orig[pos].isupper() and orig[pos - 1].islower())
        ):
            s += _BOUNDARY_BONUS
        positions = [pos]
        prev = pos
        for ch in rest:
            j = find(ch, prev + 1)
            if j < 0:
                return best[1] if best is not None else None
            gap = j - prev - 1
            s += _PER_CHAR + _CONSECUTIVE if gap == 0 else _PER_CHAR - min(gap, _GAP_MAX)
            if text[j - 1] in _BOUNDARY or (camel and orig[j].isupper() and orig[j - 1].islower()):
                s += _BOUNDARY_BONUS
            positions.append(j)
            prev = j
        if best is None or s > best[0]:
            best = (s, tuple(positions))
        pos = find(first, pos + 1)
    return best[1] if best is not None else None


def highlight_spans(shown: str, query_folded: str) -> tuple[int, ...]:
    """Positions of ``shown`` (a displayed name) to draw bold for ``query_folded``: located on
    ``shown.casefold()``, or on ``shown.lower()`` when folding changes the length ("ß" -> "ss";
    the tree's rule, ``model.py``); ``()`` when neither lines up or nothing matches."""
    if not query_folded:
        return ()
    folded = shown.casefold()
    if len(folded) == len(shown):
        found = match_positions(folded, query_folded, shown)
        return found if found is not None else ()
    lowered = shown.lower()
    if len(lowered) == len(shown):
        found = match_positions(lowered, query_folded, None)
        return found if found is not None else ()
    return ()


# -- commands -------------------------------------------------------------------------------------
class CommandSource:
    """The palette's commands: the registry's enabled actions and the Open Recent entries
    (3.4 #2). UI thread."""

    def __init__(self, registry: ActionRegistry, recent: Callable[[], Sequence[str]]) -> None:
        self._registry = registry
        self._recent = recent
        self._menus: dict[str, str] | None = None
        self._order: tuple[str, ...] = ()
        self._paths: dict[str, str] = {}

    @property
    def registry(self) -> ActionRegistry:
        return self._registry

    def _menu_map(self) -> tuple[dict[str, str], tuple[str, ...]]:
        """Action id -> menu path, and every id in menu order (menu bar order; an action no
        menu holds is named by its id's prefix and follows in ``ACTION_IDS`` order). Built from
        the menu bar once it exists."""
        if self._menus is not None:
            return self._menus, self._order
        actions = self._registry.all()
        menus: dict[str, str] = {}
        order: list[str] = []
        bar = self._registry.menu_bar()

        def walk(items: Sequence[QAction], path: tuple[str, ...]) -> None:
            for action in items:
                if action.isSeparator():
                    continue
                sub = action.menu()
                if isinstance(sub, QMenu):
                    if sub.objectName() == "menuRecent":
                        continue
                    walk(sub.actions(), (*path, strip_mnemonics(sub.title())))
                    continue
                action_id = action.objectName()
                if action_id in actions and action_id not in menus:
                    menus[action_id] = MENU_SEP.join(path)
                    order.append(action_id)

        if bar is not None and shiboken6.isValid(bar):
            walk(bar.actions(), ())
        known = [a for a in ACTION_IDS if a in actions]
        known.extend(a for a in actions if a not in known)
        for action_id in known:
            if action_id not in menus:
                menus[action_id] = _MENU_BY_PREFIX.get(action_id.partition(".")[0], "")
                order.append(action_id)
        if bar is not None:
            self._menus = menus
            self._order = tuple(order)
        return menus, tuple(order)

    def entries(self) -> list[CommandEntry]:
        """Every enabled, visible action except ``tree.*``, in menu order, with the Open
        Recent entries after File > Open… (5.2)."""
        menus, order = self._menu_map()
        actions = self._registry.all()
        platform = self._registry.platform
        out: list[CommandEntry] = []
        for action_id in order:
            if action_id.startswith("tree."):
                continue
            action = actions.get(action_id)
            if action is None or not action.isEnabled() or not action.isVisible():
                continue
            out.append(
                CommandEntry(
                    action_id=action_id,
                    text=strip_mnemonics(action.text()),
                    menu=menus.get(action_id, ""),
                    shortcut=shortcut_text(action.shortcut(), platform),
                    checked=action.isChecked() if action.isCheckable() else None,
                )
            )
            if action_id == "file.open":
                out.extend(self._recent_entries())
        if not any(e.action_id.startswith(RECENT_PREFIX) for e in out):
            out.extend(self._recent_entries())
        return out

    def _recent_entries(self) -> list[CommandEntry]:
        self._paths = {}
        out: list[CommandEntry] = []
        paths: list[object]
        try:
            paths = list(self._recent())
        except Exception:  # a broken recent list must not empty the palette
            paths = []
        for path in paths:
            if not isinstance(path, str) or not path:
                continue
            name = os.path.basename(path.replace("\\", "/").rstrip("/")) or path
            action_id = RECENT_PREFIX + path
            if action_id in self._paths:
                continue
            self._paths[action_id] = path
            out.append(
                CommandEntry(
                    action_id=action_id,
                    text=f"Open Recent: {display_text(name)}",
                    menu="File",
                    shortcut="",
                    checked=None,
                )
            )
        return out

    def action(self, entry: CommandEntry) -> QAction | None:
        """The registry action of ``entry`` (None for a recent entry or an unknown id)."""
        if entry.action_id.startswith(RECENT_PREFIX):
            return None
        return self._registry.all().get(entry.action_id)

    def run(self, entry: CommandEntry) -> None:
        """Trigger ``entry`` on the next event-loop turn (``QTimer.singleShot(0, ...)``): the
        palette has closed and given the focus back by then. A recent entry triggers its Open
        Recent item (or emits ``recentTriggered`` when the menu was not built)."""
        if entry.action_id.startswith(RECENT_PREFIX):
            path = entry.action_id[len(RECENT_PREFIX) :]
            for item in self._registry.recent_actions():
                if shiboken6.isValid(item) and item.data() == path:
                    QTimer.singleShot(0, item, item.trigger)
                    return
            registry = self._registry
            QTimer.singleShot(0, registry, lambda: registry.recentTriggered.emit(path))
            return
        action = self.action(entry)
        if action is not None and shiboken6.isValid(action):
            QTimer.singleShot(0, action, action.trigger)


# -- objects --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ObjectHit:
    """An object result: its entry and the row kind it had when it was ranked."""

    entry: ObjectEntry
    kind: int


@dataclass(slots=True)
class _Resolved:
    """A segment's node as a scan sees it (None in the cache: stale)."""

    node: FNode
    names: list[str]
    file_id: int
    parent: str
    tail: str
    recent: bool


def _node_key(node: FNode) -> tuple[int, int, int]:
    return (node.id, node.gen, id(node.names))


class _Builder:
    """The resumable mask build of :class:`ObjectSource` (one pass over the tree's loaded
    nodes, then a sweep of stale segments; repeated while the tree's ``store_version``
    moves). UI thread."""

    __slots__ = (
        "_current",
        "_feed",
        "_pass_version",
        "_source",
        "_sweeping",
        "complete",
        "version",
    )

    def __init__(self, source: ObjectSource) -> None:
        self._source = source
        self._feed: Iterator[tuple[FNode, list[str]]] | None = None
        self._current: FNode | None = None
        self._sweeping = False
        self._pass_version = -1
        self.complete = False
        self.version = -1  #: the store version the last complete pass saw

    def reset(self) -> None:
        self._feed = None
        self._current = None
        self._sweeping = False
        self.complete = False
        self.version = -1

    def up_to_date(self) -> bool:
        return self.complete and self.version == self._source.model.store_version

    def turn(self, clock: TurnClock, fresh: dict[int, list[int]] | None = None) -> bool:
        """Mask more names until ``clock``'s turn is over; True when every loaded name is
        masked and every stale segment dropped. ``fresh`` collects ``sid -> [lo, hi)`` of the
        rows masked (for a scan that started before them)."""
        source = self._source
        if source.closed:
            return True
        model = source.model
        if self.complete:
            if self.version == model.store_version:
                return True
            self.complete = False
        arena = source.arena
        if self._feed is None and not self._sweeping:
            self._pass_version = model.store_version
            self._feed = iter(model.loaded_names())
            self._current = None
        while not self._sweeping:
            node = self._current
            if node is None:
                feed = self._feed
                item = next(feed, None) if feed is not None else None
                if item is None:
                    self._feed = None
                    self._sweeping = True
                    break
                node = item[0]
            self._current = None
            if node.parent is None or model.node_by_id(node.id) is not node:
                continue  # the invisible root, or a node dropped since the pass started
            names = node.names
            if not names:
                continue
            seg = arena.segment(_node_key(node), node.file_id, node.path())
            source.note_file(node.file_id)
            before = 0
            if fresh is not None:
                info = arena.info(seg)
                before = info.count if info is not None else 0
            done = arena.extend(seg, names, clock)
            if fresh is not None:
                info = arena.info(seg)
                after = info.count if info is not None else 0
                if after > before:
                    span = fresh.get(seg)
                    if span is None:
                        fresh[seg] = [before, after]
                    else:
                        span[0] = min(span[0], before)
                        span[1] = max(span[1], after)
            if not done:
                self._current = node  # resume this node's names next turn
                return False
            if clock.tick():
                return False
        if not arena.drop_missing(source.live, clock):
            return False
        self._sweeping = False
        if model.store_version != self._pass_version:
            return False  # the tree changed during the pass: another pass, next turn
        self.complete = True
        self.version = self._pass_version
        return True


class _BuildIterator(Iterator[None]):
    """:meth:`ObjectSource.build`: one turn per ``next()``, ``StopIteration`` once complete."""

    def __init__(self, source: ObjectSource) -> None:
        self._source = source

    def __next__(self) -> None:
        source = self._source
        if source.closed:
            raise StopIteration
        clock = source.clock
        clock.start()
        if source.builder.turn(clock):
            raise StopIteration


class ObjectScan(Iterator[None]):
    """One query's ranking of the loaded names (:meth:`ObjectSource.scan`): one turn per
    ``next()``, ``StopIteration`` when every loaded name was considered. :attr:`matches`
    counts the names that matched; results go into the caller's ``TopK`` as
    :class:`~tinyh5.services.fuzzy.Ranked` items holding an :class:`ObjectHit`."""

    def __init__(self, source: ObjectSource, query: PaletteQuery, top: TopK) -> None:
        self._source = source
        self.query = query
        self._top = top
        self._q = query.folded
        self._by_path = query.by_path
        self._qmask = char_mask(query.folded)
        self._sids: NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        self._rows: NDArray[np.intp] = np.zeros(0, dtype=np.intp)
        self._i = 0
        self._phase = "prefilter"  #: prefilter -> score -> build -> prefilter (fresh) ...
        self._fresh: dict[int, list[int]] | None = None  #: rows masked since the prefilter
        self._recent = source.recent_parents()
        self.matches = 0
        self.scored = 0
        self.done = False
        self.turns = 0

    def close(self) -> None:
        """Abandon the scan (a newer keystroke)."""
        self.done = True
        self._sids = np.zeros(0, dtype=np.intp)
        self._rows = np.zeros(0, dtype=np.intp)

    def __next__(self) -> None:
        if self.done or self._source.closed:
            self.done = True
            raise StopIteration
        clock = self._source.clock
        clock.start()
        self.turns += 1
        if self._step(clock):
            self.done = True
            raise StopIteration

    def _step(self, clock: TurnClock) -> bool:
        source = self._source
        builder = source.builder
        while True:
            if self._phase == "prefilter":
                self._prefilter()
                self._phase = "score"
                if clock.tick(_PREFILTER_ITEMS):
                    return False
            if self._phase == "score":
                if not self._score(clock):
                    return False
                if builder.up_to_date():
                    if not self._fresh:
                        return True
                    self._phase = "prefilter"
                    continue
                self._phase = "build"
                if self._fresh is None:
                    self._fresh = {}
            if self._phase == "build":
                fresh = self._fresh if self._fresh is not None else {}
                self._fresh = fresh
                complete = builder.turn(clock, fresh)
                if fresh:
                    # score what this turn masked before masking more: results stay current
                    self._phase = "prefilter"
                    if clock.over:
                        return False
                    continue
                if complete:
                    return True
                if clock.over:
                    return False

    def _prefilter(self) -> None:
        """One NumPy prefilter over the whole arena; after a build phase only the rows it
        masked are kept (vectorised: no call per segment)."""
        sids, rows = self._source.arena.candidates(self._qmask, self._by_path)
        fresh = self._fresh
        if fresh is not None:
            self._fresh = {}
            if not fresh or not len(sids):
                sids = sids[:0]
                rows = rows[:0]
            else:
                keys = np.fromiter(fresh.keys(), dtype=np.int64, count=len(fresh))
                order = np.argsort(keys)
                keys = keys[order]
                spans = np.array(list(fresh.values()), dtype=np.int64)[order]
                at = np.searchsorted(keys, sids)
                at = np.minimum(at, len(keys) - 1)
                keep = (keys[at] == sids) & (rows >= spans[at, 0]) & (rows < spans[at, 1])
                sids = sids[keep]
                rows = rows[keep]
        self._sids = sids
        self._rows = rows
        self._i = 0

    def _resolve(self, sid: int) -> _Resolved | None:
        """The live node of segment ``sid`` (None: dropped or stale, gate 1 (c): a rebased
        node's old rows must never be read)."""
        source = self._source
        found: _Resolved | None = None
        seg = source.arena.info(sid)
        if seg is not None:
            node = source.model.node_by_id(seg.key[0])
            if node is not None and _node_key(node) == seg.key:
                parent = node.path()
                found = _Resolved(
                    node=node,
                    names=node.names,
                    file_id=node.file_id,
                    parent=parent,
                    tail=path_tail(parent) if self._by_path else "",
                    recent=(node.file_id, parent) in self._recent,
                )
        return found

    def _score(self, clock: TurnClock) -> bool:
        """Score candidates until the turn is over; True when all are scored."""
        sids = self._sids
        rows = self._rows
        n = len(sids)
        top = self._top
        q = self._q
        by_path = self._by_path
        recent = self._source.recent_objects()
        # resolved again at each turn: the tree may have rebased the node between turns
        last_sid = -1
        res: _Resolved | None = None
        while self._i < n:
            start = self._i
            stop = min(n, start + _SCORE_BATCH)
            batch_s = sids[start:stop].tolist()
            batch_r = rows[start:stop].tolist()
            for k in range(len(batch_s)):
                sid = batch_s[k]
                if sid != last_sid:
                    res = self._resolve(sid)
                    last_sid = sid
                self.scored += 1
                if res is not None:
                    row = batch_r[k]
                    names = res.names
                    if row < len(names):
                        name = names[row]
                        if by_path:
                            score = path_score(res.tail, name, q)
                        else:
                            folded, original = name_text(name)
                            score = fuzzy_score(folded, q, original)
                        if score is not None:
                            self.matches += 1
                            rec = 0
                            if res.recent:
                                rec = recent.get((res.file_id, res.parent, name), 0)
                            key = (score, -len(name), rec)
                            if top.would_enter(key):
                                node = res.node
                                kind = node.kinds[row] if row < len(node.kinds) else 0
                                entry = ObjectEntry(res.file_id, node.id, row, name, res.parent)
                                top.push(Ranked(key, ObjectHit(entry, int(kind))))
                if clock.tick():
                    self._i = start + k + 1
                    return False
            self._i = stop
        return True


class ObjectSource:
    """The tree's loaded names in one :class:`~tinyh5.services.fuzzy.MaskArena` (3.4 #2, 3.8):
    built in time-bounded turns, ranked in time-bounded turns. UI thread.

    ``clock`` (an addition) is the turns' time source (``time.perf_counter``)."""

    def __init__(
        self,
        model: FlatTreeModel,
        budget: MemoryBudget,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.model = model
        self._budget = budget
        self._lease: BudgetLease | None = None
        self.arena = MaskArena(self._reserve)
        self.clock = TurnClock(PALETTE_TURN_MS, clock)
        self.builder = _Builder(self)
        self.closed = False
        self._files: set[int] = set()
        self._recent: dict[tuple[int, str, str], int] = {}
        self._recent_parents: set[tuple[int, str]] = set()
        model.rowsRemoved.connect(self._on_rows_removed)
        model.modelReset.connect(self._sync_files)

    # -- memory ------------------------------------------------------------------------------------
    def _reserve(self, total: int) -> bool:
        """The arena's whole reservation, in ``decoded_strings`` with ``force`` (3.8)."""
        total = operator.index(total)
        lease = self._lease
        if total <= 0:
            if lease is not None:
                lease.release()
                self._lease = None
            return True
        if lease is None or lease.released:
            lease = self._budget.reserve(DECODED_STRINGS, 0)
            self._lease = lease
        lease.resize(total, force=True)
        return True

    @property
    def lease_bytes(self) -> int:
        """Bytes the arena holds in ``decoded_strings`` now."""
        lease = self._lease
        return 0 if lease is None or lease.released else lease.nbytes

    # -- files -------------------------------------------------------------------------------------
    def note_file(self, file_id: int) -> None:
        self._files.add(file_id)

    def _on_rows_removed(self, _parent: QModelIndex | QPersistentModelIndex, *_rows: int) -> None:
        self._sync_files()

    def _sync_files(self) -> None:
        """Drop the segments of files the tree no longer shows; give the whole reservation
        back when no file is open."""
        if self.closed or not self._files:
            return
        try:
            open_ids = {fid for fid, _name in self.model.files()}
        except RuntimeError:  # the model is being deleted
            return
        gone = self._files - open_ids
        if not gone:
            return
        if not open_ids:
            self.arena.release()
            self._files.clear()
            self.builder.reset()
            return
        for fid in gone:
            self.arena.drop_file(fid)
        self._files -= gone

    def live(self, key: tuple[int, int, int]) -> bool:
        """Whether segment ``key`` still names a loaded node's current names list."""
        node = self.model.node_by_id(key[0])
        return node is not None and bool(node.names) and _node_key(node) == key

    # -- figures -----------------------------------------------------------------------------------
    def total_names(self) -> int:
        """Names the tree has loaded now (the footer's "Searching {n:,} loaded names…")."""
        return self.model.loaded_rows

    @property
    def complete(self) -> bool:
        """Every name the tree holds now is masked."""
        return self.builder.up_to_date()

    # -- recent picks ------------------------------------------------------------------------------
    def set_recent(self, picks: Sequence[ObjectEntry]) -> None:
        """The session's recent object picks, most recent first: they rank first among equal
        scores (``Ranked`` key's recency)."""
        self._recent = {}
        for i, entry in enumerate(picks):
            key = (entry.file_id, entry.parent_path, entry.name)
            self._recent.setdefault(key, len(picks) - i)
        self._recent_parents = {(k[0], k[1]) for k in self._recent}

    def recent_objects(self) -> Mapping[tuple[int, str, str], int]:
        return self._recent

    def recent_parents(self) -> set[tuple[int, str]]:
        return self._recent_parents

    # -- work --------------------------------------------------------------------------------------
    def build(self) -> Iterator[None]:
        """Mask the loaded names: one turn per ``next()``; ``StopIteration`` once every name
        the tree holds is masked (a later call masks only what was loaded since)."""
        return _BuildIterator(self)

    def scan(self, query: PaletteQuery, top: TopK) -> ObjectScan:
        """Rank the loaded names for ``query`` into ``top``: one turn per ``next()`` (rule
        69); masks still missing are built inside the scan's turns (3.4 #2)."""
        return ObjectScan(self, query, top)

    def entry_text(self, entry: ObjectEntry) -> tuple[str, str, str]:
        """``(name, parent path, file name)`` of ``entry`` as shown (``display_text``)."""
        file_name = ""
        for fid, name in self.model.files():
            if fid == entry.file_id:
                file_name = name
                break
        return display_text(entry.name), display_text(entry.parent_path), display_text(file_name)

    def file_count(self) -> int:
        return len(self.model.files())

    def release(self) -> None:
        """Give the arena's memory back and stop following the tree (the window closes)."""
        if self.closed:
            return
        self.closed = True
        for signal, slot in (
            (self.model.rowsRemoved, self._on_rows_removed),
            (self.model.modelReset, self._sync_files),
        ):
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        self.arena.release()
        if self._lease is not None:
            self._lease.release()
            self._lease = None
        self._files.clear()


# -- one query ------------------------------------------------------------------------------------
class PaletteScan:
    """One query's ranking (3.4 #3): commands scored in one call, objects in turns. UI thread.

    :meth:`step` runs one turn; :meth:`results` lists the best entries so far (``CommandEntry``
    or :class:`ObjectHit`); :attr:`done` once complete. The empty query lists the recent picks
    (``recent``, most recent first) and then every command in menu order."""

    def __init__(
        self,
        query: PaletteQuery,
        commands: Sequence[CommandEntry],
        objects: ObjectSource | None,
        *,
        recent: Sequence[CommandEntry | ObjectHit] = (),
        top_k: int = PALETTE_MAX_RESULTS,
    ) -> None:
        self.query = query
        self._commands = list(commands)
        self._objects = objects
        self._recent = list(recent)
        self.top = TopK(top_k)
        self.command_matches = 0
        self._object_scan: ObjectScan | None = None
        self._started = False
        self.done = False
        self._static: list[CommandEntry | ObjectHit] | None = None
        self.searched = objects.total_names() if objects is not None else 0

    @property
    def matches(self) -> int:
        scan = self._object_scan
        return self.command_matches + (scan.matches if scan is not None else 0)

    @property
    def searches_objects(self) -> bool:
        return self.query.scope != "commands" and not self.query.empty

    def _recency(self) -> dict[str, int]:
        out: dict[str, int] = {}
        n = len(self._recent)
        for i, item in enumerate(self._recent):
            if isinstance(item, CommandEntry):
                out.setdefault(item.action_id, n - i)
        return out

    def _start(self) -> None:
        self._started = True
        query = self.query
        if query.empty:
            self._static = self._listing()
            self.done = True
            return
        if query.scope != "objects":
            recency = self._recency()
            q = query.folded
            for entry in self._commands:
                folded, original = name_text(entry.text)
                score = fuzzy_score(folded, q, original)
                if score is None and entry.menu:
                    combined = f"{entry.menu} {entry.text}".casefold()
                    alt = fuzzy_score(combined, q)
                    score = None if alt is None else alt - COMMAND_BONUS
                if score is None:
                    continue
                self.command_matches += 1
                key = (score + COMMAND_BONUS, -len(entry.text), recency.get(entry.action_id, 0))
                self.top.push(Ranked(key, entry))
        if query.scope != "commands" and self._objects is not None:
            self._object_scan = self._objects.scan(query, self.top)

    def _listing(self) -> list[CommandEntry | ObjectHit]:
        out: list[CommandEntry | ObjectHit] = []
        enabled = {e.action_id: e for e in self._commands}
        seen: set[str] = set()
        for item in self._recent:
            if isinstance(item, CommandEntry):
                current = enabled.get(item.action_id)
                if current is None or current.action_id in seen:
                    continue  # disabled now (5.2: enabled commands only)
                seen.add(current.action_id)
                out.append(current)
            elif self.query.scope != "commands":
                out.append(item)
        out.extend(e for e in self._commands if e.action_id not in seen)
        return out

    def step(self) -> bool:
        """One turn of work; True once the ranking is complete."""
        if not self._started:
            self._start()
            if self.done:
                return True
        if self.done:
            return True
        scan = self._object_scan
        if scan is None:
            self.done = True
            return True
        try:
            next(scan)
        except StopIteration:
            self.done = True
        return self.done

    def abandon(self) -> None:
        """Stop the scan (a newer keystroke)."""
        if self._object_scan is not None:
            self._object_scan.close()
        self.done = True

    def results(self) -> list[CommandEntry | ObjectHit]:
        """The best entries so far, best first (the empty query: its listing)."""
        if self._static is not None:
            return list(self._static)
        out: list[CommandEntry | ObjectHit] = []
        for r in self.top.best():
            item = r.item
            if isinstance(item, CommandEntry | ObjectHit):
                out.append(item)
        return out

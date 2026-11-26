"""Milestone 5b gate 1 (c): ``fuzzy.MaskArena`` fed from a real ``FlatTreeModel`` (contract 3.4 #2,
3.8, rule 69; critic M11).

The model is driven by the real ``BrowseService`` of the ``services`` fixture (thread-mode I/O,
real worker) on wide_group.h5, whose ``/wide`` has 20,004 links: ``c0000000`` ...
``c0019999`` and, last in name order, a 1,000-character name, ``"name with spaces"``, ``"ü-c"``
and ``"日本語"``. ``NODE_ROW_CAP`` is patched to 2,000 (as ``test_tree_model.py`` does), so
"Show links" and :meth:`FlatTreeModel.rebase` move a node between windows.

The feeding code below is the wiring W1-C's notes give for wave 2's ``ObjectSource``: one segment
per ``loaded_names()`` node keyed ``(node.id, node.gen, id(node.names))``, ``extend`` with the
turn's ``TurnClock``, ``drop_missing`` with the key check as ``live``; name mode scores
``fuzzy_score(*name_text(name))``, path mode ``path_score(path_tail(node.path()), name, q)``.
A :class:`StepClock` advances 1 ms per read, so an 8 ms turn ends after 8 clock reads (512 masks)
and every build really runs in several turns, with pages and rebases landing between them.

After every complete build the arena's candidates equal a brute-force prefilter over the names
the model holds *now* (no stale row, no missing name), and the ranked results find a name only in
the new window and none only in the old one.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import shiboken6
from pytestqt.qtbot import QtBot

from tests.timing import ui_limit
from tinyh5.core.budget import DECODED_STRINGS, BudgetLease, MemoryBudget
from tinyh5.services.fuzzy import (
    FUZZY_NAME_MAX,
    PALETTE_MAX_RESULTS,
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
from tinyh5.services.palette_types import ObjectEntry, PaletteQuery
from tinyh5.services.requests import Priority
from tinyh5.services.types import Kind
from tinyh5.ui.tree import model as model_mod
from tinyh5.ui.tree.model import KIND_ROLE, FlatTreeModel, FNode, connect_browse

pytestmark = pytest.mark.gui

WAIT_MS = 30_000
#: Rows per window (``NODE_ROW_CAP`` patched as in ``test_tree_model.py``).
CAP = 2_000
LONG = "long-name-" * 100  # the 1,000-character name of /wide
SPECIAL = (LONG, "name with spaces", "ü-c", "日本語")
#: Queries whose arena candidates are compared with the brute-force prefilter after each build.
PROBES = (
    "c0001500",
    "c001",
    "0",
    "日本語",
    "語",
    "Ü-C",
    "name with",
    LONG[:40],
    "/wide/c00195",
    "/wide/日本",
    "/deep/l",
    "/",
    "zzz",
)


class StepClock:
    """A clock that advances 1 ms per read: a turn of ``TurnClock(8.0)`` ends after its eighth
    check (512 items), whatever the machine's load."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 0.001
        return self.now


def node_key(node: FNode) -> tuple[int, int, int]:
    return (node.id, node.gen, id(node.names))


class ArenaFeed:
    """The palette's object source as W1-C's notes describe it, on the real model."""

    def __init__(self, model: FlatTreeModel, budget: MemoryBudget, *, step_clock: bool) -> None:
        self.model = model
        self.lease: BudgetLease = budget.reserve(DECODED_STRINGS, 0)
        self.arena = MaskArena(self._reserve)
        self.clock = TurnClock(8.0, StepClock()) if step_clock else TurnClock(8.0)
        self.turn_ms: list[float] = []

    def _reserve(self, total: int) -> bool:
        self.lease.resize(total, force=True)
        return True

    def live(self, key: tuple[int, int, int]) -> bool:
        node = self.model.node_by_id(key[0])
        return node is not None and node_key(node) == key

    def segment_of(self, node: FNode) -> int:
        return self.arena.segment(node_key(node), node.file_id, node.path())

    def turn(self) -> bool:
        """One event-loop turn of mask work; True when every loaded name is masked and every
        stale segment dropped."""
        t0 = time.perf_counter()
        clock = self.clock
        clock.start()
        complete = True
        for node, names in self.model.loaded_names():
            seg = self.arena.segment(node_key(node), node.file_id, node.path())
            if not self.arena.extend(seg, names, clock):
                complete = False
                break
        else:
            complete = self.arena.drop_missing(self.live, clock)
        self.turn_ms.append((time.perf_counter() - t0) * 1000.0)
        return complete

    def build(self, max_turns: int = 1_000) -> int:
        for turns in range(1, max_turns + 1):
            if self.turn():
                return turns
        raise AssertionError(f"the mask build did not finish in {max_turns} turns")

    # -- queries ----------------------------------------------------------------------------
    def raw(self, text: str) -> list[tuple[int, int]]:
        """``(node id, row)`` of every arena candidate whose segment key is live (stale ones
        are what a palette must skip, see :meth:`stale`)."""
        q = PaletteQuery.parse(text)
        sids, rows = self.arena.candidates(char_mask(q.folded), q.by_path)
        out: list[tuple[int, int]] = []
        for sid, row in zip(sids.tolist(), rows.tolist(), strict=True):
            seg = self.arena.info(sid)
            assert seg is not None, f"candidates() returned the dropped segment {sid}"
            if self.live(seg.key):
                out.append((seg.key[0], row))
        return out

    def stale(self, text: str) -> int:
        q = PaletteQuery.parse(text)
        sids, _rows = self.arena.candidates(char_mask(q.folded), q.by_path)
        count = 0
        for sid in sids.tolist():
            seg = self.arena.info(sid)
            assert seg is not None
            if not self.live(seg.key):
                count += 1
        return count

    def brute(self, text: str) -> list[tuple[int, int]]:
        """The prefilter of 3.4 #3 applied name by name to what the model holds now."""
        q = PaletteQuery.parse(text)
        qm = char_mask(q.folded)
        out: list[tuple[int, int]] = []
        for node, names in self.model.loaded_names():
            pm = char_mask(path_tail(node.path())) if q.by_path else 0
            for row, name in enumerate(names):
                m = char_mask(name[:FUZZY_NAME_MAX]) | pm
                if m & qm == qm:
                    out.append((node.id, row))
        return out

    def query(self, text: str) -> list[ObjectEntry]:
        """The ranked object results of the palette for ``text`` (3.4 #3)."""
        q = PaletteQuery.parse(text)
        top = TopK(PALETTE_MAX_RESULTS)
        for node_id, row in self.raw(text):
            node = self.model.node_by_id(node_id)
            assert node is not None
            name = node.names[row]
            if q.by_path:
                score = path_score(path_tail(node.path()), name, q.folded)
            else:
                folded, original = name_text(name)
                score = fuzzy_score(folded, q.folded, original)
            if score is None:
                continue
            key = (score, -len(name), 0)
            if top.would_enter(key):
                top.push(Ranked(key, ObjectEntry(node.file_id, node.id, row, name, node.path())))
        return [r.item for r in top.best() if isinstance(r.item, ObjectEntry)]

    def names(self, text: str) -> list[str]:
        return [e.name for e in self.query(text)]

    def assert_exact(self) -> None:
        """Candidates equal the brute-force prefilter; every live segment is a loaded node."""
        loaded = list(self.model.loaded_names())
        assert self.arena.live_segments == len(loaded)
        assert self.arena.masked_names == sum(len(names) for _node, names in loaded)
        for text in PROBES:
            got = sorted(self.raw(text))
            assert self.stale(text) == 0, text
            assert got == self.brute(text), text

    def close(self) -> None:
        self.arena.release()
        assert self.lease.nbytes == 0
        self.lease.release()


# ---------------------------------------------------------------------------- model helpers
class Tree:
    def __init__(self, qtbot: QtBot, services: Any) -> None:
        self.qtbot = qtbot
        self.browse = services.browse
        self.budget: MemoryBudget = services.budget
        self.model = FlatTreeModel(self.browse, self.budget)
        connect_browse(self.model, self.browse)

    def open(self, path: Path) -> int:
        fid: int = self.browse.open_file(str(path))
        self.qtbot.waitUntil(
            lambda: self.model.file_kind(fid) in (Kind.FILE, Kind.FILE_ERROR), timeout=WAIT_MS
        )
        assert self.model.file_kind(fid) == Kind.FILE
        return fid

    def expand(self, fid: int, path: str) -> FNode:
        flat = self.model.flat_row_of(fid, path)
        assert flat is not None, path
        self.model.expand_row(flat)
        node = self.model.node_for(fid, path)
        assert node is not None, path
        self.wait_rows(node, 1)
        return node

    def wait_rows(self, node: FNode, rows: int) -> None:
        self.qtbot.waitUntil(
            lambda: (
                len(node.names) >= rows
                or node.exhausted
                or node.error is not None
                or node.budget_stopped
            ),
            timeout=WAIT_MS,
        )
        assert node.error is None, node.error
        assert not node.budget_stopped

    def more(self, node: FNode) -> None:
        """Request the node's next page and wait for it (no view: nothing else asks)."""
        loaded = len(node.names)
        assert self.model.request_more(node, Priority.PREFETCH) or node.pending
        self.wait_rows(node, loaded + 1)

    def page_all(self, node: FNode) -> None:
        while not node.exhausted and len(node.names) < CAP:
            self.more(node)

    def window(self, node: FNode, base: int) -> None:
        """Rebase ``node`` to the window that starts at link ``base`` and load all of it."""
        self.model.rebase(node, base)
        self.wait_rows(node, 1)
        self.page_all(node)
        assert node.base == base

    def flat_of_kind(self, fid: int, path: str, kind: Kind) -> int:
        start = self.model.flat_row_of(fid, path)
        assert start is not None
        for flat in range(start + 1, self.model.rowCount()):
            if self.model.index(flat, 0).data(KIND_ROLE) == kind:
                return flat
        raise AssertionError(f"no {kind!r} row under {path}")

    def close(self) -> None:
        self.model.close()
        if shiboken6.isValid(self.model):
            shiboken6.delete(self.model)


@pytest.fixture
def tree(qtbot: QtBot, services: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Tree]:
    monkeypatch.setattr(model_mod, "NODE_ROW_CAP", CAP)
    t = Tree(qtbot, services)
    yield t
    t.close()


def window_names(base: int, stop: int) -> list[str]:
    return [f"c{i:07d}" for i in range(base, stop)]


def last_window(tree: Tree, wide: FNode) -> tuple[int, int]:
    """``(base, c-names)`` of the window that ends /wide: its last 1,000 ``c`` names and the four
    special names (the link count comes from the profile: 20,004 at ci)."""
    tree.qtbot.waitUntil(lambda: wide.total is not None, timeout=WAIT_MS)
    assert wide.total is not None
    plain = wide.total - len(SPECIAL)
    assert plain >= 12_000, wide.total
    return plain - 1_000, plain


# ------------------------------------------------------------------------------------- tests
def test_a_name_only_in_the_rebased_window_is_found(tree: Tree, ci_fixture_path: Any) -> None:
    """Gate 1 (c): masks of window 0 of ``/wide``, a rebase to its last window (links
    19,000-20,003 at ci), the arena fed again: the names only in the new window (``日本語``,
    ``ü-c``, the 1,000-character name, ``c0019500``) are found by name and by path, the names
    only in the old window are not, and rebasing back finds them again."""
    fid = tree.open(ci_fixture_path("wide_group.h5"))
    wide = tree.expand(fid, "/wide")
    tree.page_all(wide)
    assert wide.base == 0
    assert wide.names == window_names(0, CAP)
    base, plain = last_window(tree, wide)
    late = f"c{base + 500:07d}"
    feed = ArenaFeed(tree.model, tree.budget, step_clock=True)
    try:
        turns = feed.build()
        assert turns >= 4, turns  # 2,000+ masks at 512 per turn: really built in turns
        feed.assert_exact()
        first = feed.query("c0001500")
        assert first[0].name == "c0001500"
        assert first[0].path == "/wide/c0001500"
        assert first[0].row == 1_500
        assert feed.query("日本語") == []
        assert feed.query("/wide/日本") == []
        old_seg = feed.segment_of(wide)
        old_key = node_key(wide)

        tree.model.rebase(wide, base)
        # Before the palette's next turn the old masks are still in the arena: every candidate
        # they give is recognisable as stale by its segment key (what ObjectSource must check;
        # the new names list is empty or shorter, so its rows would index the wrong names).
        assert node_key(wide) != old_key
        assert feed.stale("c0001500") >= 1
        assert feed.raw("c0001500") == []
        sids, rows = feed.arena.candidates(char_mask("c0001500"), False)
        stale_rows = [
            r
            for s, r in zip(sids.tolist(), rows.tolist(), strict=True)
            if (seg := feed.arena.info(s)) is not None and seg.key == old_key
        ]
        assert stale_rows
        assert max(stale_rows) >= len(wide.names)  # wide.names[row] would raise IndexError
        tree.wait_rows(wide, 1)
        tree.page_all(wide)
        assert wide.base == base
        assert wide.names == [*window_names(base, plain), *SPECIAL]
        assert wide.exhausted

        feed.build()
        assert feed.arena.info(old_seg) is None  # the stale segment was dropped, not reused
        feed.assert_exact()
        for text, name in (
            ("日本語", "日本語"),
            ("語", "日本語"),
            ("Ü-C", "ü-c"),
            ("name with", "name with spaces"),
            (late, late),
            (LONG[:40], LONG),
        ):
            hits = feed.query(text)
            assert hits, text
            assert hits[0].name == name, (text, [h.name for h in hits[:5]])
            assert hits[0].path == f"/wide/{name}"
            assert wide.names[hits[0].row] == name
        by_path = feed.query("/wide/日本")
        assert [h.name for h in by_path] == ["日本語"]
        assert by_path[0].parent_path == "/wide"
        assert feed.query("/deep/日本") == []
        for gone in ("c0001500", "c0000000", "c0001999"):
            assert gone not in feed.names(gone), gone

        tree.window(wide, 0)
        feed.build()
        feed.assert_exact()
        assert feed.query("c0001500")[0].name == "c0001500"
        assert feed.query("日本語") == []
        assert "ü-c" not in feed.names("Ü-C")
    finally:
        feed.close()


def test_rebases_and_pages_between_turns_never_leave_a_stale_or_missing_name(
    tree: Tree, ci_fixture_path: Any
) -> None:
    """Rebases (Show links and ``rebase``) and pages land between build turns: a half-masked
    window is dropped for the new one, a growing segment is extended in place and relocated
    behind a later node, and after each complete build the candidates are exact."""
    fid = tree.open(ci_fixture_path("wide_group.h5"))
    wide = tree.expand(fid, "/wide")
    tree.page_all(wide)
    feed = ArenaFeed(tree.model, tree.budget, step_clock=True)
    try:
        assert not feed.turn()  # one turn: 512 of the 2,003 loaded names
        half = feed.segment_of(wide)
        partial = feed.arena.info(half)
        assert partial is not None
        assert 0 < partial.count < CAP
        # what is masked is right: a subset of the brute force, never a wrong row
        for text in PROBES:
            assert set(feed.raw(text)) <= set(feed.brute(text)), text

        # "Show links 2,001-4,000" while /wide is half masked
        more = tree.flat_of_kind(fid, "/wide", Kind.MORE_AFTER)
        tree.model.activate_row(more)
        tree.wait_rows(wide, 1)
        assert wide.base == CAP
        assert len(wide.names) == 1_000  # only the first page of the new window so far
        assert not feed.turn()
        assert feed.arena.info(half) is None
        assert "c0002100" in feed.names("c0002100")  # masked in that turn
        assert "c0003500" not in feed.names("c0003500")
        feed.build()
        feed.assert_exact()
        assert "c0003500" not in feed.names("c0003500")  # its page is not loaded yet
        tree.more(wide)
        assert len(wide.names) == CAP
        feed.build()
        feed.assert_exact()
        assert feed.query("c0003500")[0].name == "c0003500"
        assert "c0000100" not in feed.names("c0000100")

        # a node added behind /wide, then /wide grows: its segment must move behind it
        tree.model.rebase(wide, 10_000)
        tree.wait_rows(wide, 1)
        assert len(wide.names) == 1_000
        feed.build()
        grown = feed.segment_of(wide)
        before = feed.arena.info(grown)
        assert before is not None
        deep = tree.expand(fid, "/deep")
        pool = tree.expand(fid, "/_pool")
        feed.build()
        feed.assert_exact()
        tree.more(wide)
        assert wide.names == window_names(10_000, 10_000 + CAP)
        feed.build()
        after = feed.arena.info(grown)
        assert after is not None
        assert after.count == CAP
        assert after.start > before.start  # relocated behind /deep's and /_pool's segments
        feed.assert_exact()
        assert feed.query("c0011999")[0].name == "c0011999"
        assert feed.query("c0010000")[0].name == "c0010000"
        assert "c0003500" not in feed.names("c0003500")
        assert feed.query("/deep/l0")[0].path == "/deep/l0"
        assert feed.query("d63")[0].path == "/_pool/d63"
        assert deep.names == ["l0"]
        assert len(pool.names) == 64
        assert max(feed.turn_ms) <= ui_limit(16.0), feed.turn_ms
    finally:
        feed.close()


def test_refresh_and_close_drop_the_old_segments(
    tree: Tree,
    services: Any,
    ci_fixture_path: Any,
    record_property: Callable[[str, object], None],
) -> None:
    """Refresh replaces every node of the file (the file root's names list and gen, new nodes for
    the re-expanded groups at their first window): ``drop_missing`` removes the old segments,
    the window the refresh left (the last one) is no longer found, window 0 is. Closing the
    file and ``drop_file`` leave no mask; ``release`` gives every byte back. The build runs on
    the real clock here: its turns are reported (noisy: shared machine)."""
    fid = tree.open(ci_fixture_path("wide_group.h5"))
    wide = tree.expand(fid, "/wide")
    tree.window(wide, last_window(tree, wide)[0])
    deep = tree.expand(fid, "/deep")
    feed = ArenaFeed(tree.model, tree.budget, step_clock=False)
    try:
        feed.build()
        feed.assert_exact()
        assert feed.query("日本語")[0].path == "/wide/日本語"
        root = tree.model.node_for(fid, "/")
        assert root is not None
        old = {node_key(n) for n in (root, wide, deep)}

        services.browse.refresh_file(fid)

        def re_expanded() -> bool:
            node = tree.model.node_for(fid, "/wide")
            return node is not None and node is not wide and len(node.names) >= 1

        tree.qtbot.waitUntil(re_expanded, timeout=WAIT_MS)
        new_wide = tree.model.node_for(fid, "/wide")
        assert new_wide is not None
        assert new_wide.base == 0
        tree.page_all(new_wide)
        tree.qtbot.waitUntil(
            lambda: (n := tree.model.node_for(fid, "/deep")) is not None and bool(n.names),
            timeout=WAIT_MS,
        )
        feed.build()
        feed.assert_exact()
        assert all(not feed.live(k) for k in old)
        assert feed.query("日本語") == []
        assert feed.query("c0000500")[0].path == "/wide/c0000500"
        assert feed.query("/deep/l0")[0].path == "/deep/l0"

        # a second file: closing the first must leave the second's masks exactly
        zoo = tree.open(ci_fixture_path("zoo.h5"))
        root_zoo = tree.model.node_for(zoo, "/")
        assert root_zoo is not None
        assert root_zoo.names
        feed.build()
        feed.assert_exact()
        zoo_names = len(root_zoo.names)

        services.browse.close_file(fid)
        tree.qtbot.waitUntil(lambda: tree.model.file_kind(fid) is None, timeout=WAIT_MS)
        assert {n.file_id for n, _ in tree.model.loaded_names()} == {zoo}
        feed.build()  # drop_missing alone removes the closed file's segments
        feed.assert_exact()
        assert feed.arena.masked_names == zoo_names
        assert feed.query("日本語") == []
        assert feed.query("c0000500") == []
        feed.arena.drop_file(fid)  # nothing left of it: a no-op
        feed.assert_exact()

        services.browse.close_file(zoo)
        tree.qtbot.waitUntil(lambda: tree.model.file_kind(zoo) is None, timeout=WAIT_MS)
        assert list(tree.model.loaded_names()) == []
        feed.arena.drop_file(zoo)
        assert feed.arena.live_segments == 0
        assert feed.arena.masked_names == 0
        for text in PROBES:
            assert feed.raw(text) == [], text
            assert feed.stale(text) == 0, text
        assert feed.build() == 1
        record_property("turns", len(feed.turn_ms))
        record_property("turn_median_ms", round(statistics.median(feed.turn_ms), 3))
        record_property("turn_max_ms", round(max(feed.turn_ms), 3))
        assert max(feed.turn_ms) <= ui_limit(16.0), feed.turn_ms
    finally:
        feed.close()

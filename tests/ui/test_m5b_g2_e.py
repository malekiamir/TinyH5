"""Milestone 5b gate 2 (e): the command palette's ``ObjectSource`` and ``CommandPalette`` (W2-D)
on a real ``FlatTreeModel`` fed by the real ``BrowseService`` and worker, with 200,000 loaded
names plus 2,000 names of 1,000 characters (contract 3.4, 8.2, 8.4, rule 69).

W2-D measured its palette on a ``FlatTreeModel`` fed by ``FakeBrowse``. Here everything below
the palette is the product's: ``app.build_services`` (thread-mode I/O, the real
``WorkerClient`` and its spawned child, ``BrowseService``), a ``FlatTreeModel`` connected to that
service first (``connect_browse``), and the palette built as the window builds it (one
``ObjectSource`` before any file is open). The tree's pages are the real ones: a group's first
page of 1,000 links on the I/O thread, every later page of 10,000 links from the worker
(``PageRouter(max_hold_ms=0)``, as ``build_services`` documents for tests).

The file (written once per module under ``tmp_path``): ``/d`` (one int8), the old-style groups
``/g1`` (100,500 hard links to ``/d``) and ``/g2`` (100,000), named by PL1's generator, and
``/long`` (2,000 names of 1,000 characters, "long-name-" × 100). ``/g1`` holds 500 links more
than one tree window (``NODE_ROW_CAP``, 100,000), so ``FlatTreeModel.rebase(g1, 500)`` shows 500
names that were never loaded before and unloads 500 that were: the rebase in between.

Limits (8.4; ``ui_limit``, strict with ``TINYH5_STRICT_TIMING=1``): masks complete ≤ 500 ms
after the first open; with the masks built, first results ≤ 50 ms after each keystroke and "t"
fully ranked ≤ 250 ms; typed at once after the first open (masks not built), first results
≤ 50 ms and fully ranked ≤ 750 ms; no turn of palette work over 16 ms (median ≤ 10 ms), also
with 1,000-character names and ``/`` queries. Every ranking's match count is compared with a
brute-force count over the names the tree holds at that moment (nothing missed, nothing stale),
and every object row the palette lists must name the row it points to in its live node.
"""

from __future__ import annotations

import gc
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit, QMainWindow, QToolBar, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from tests.services.palette_names import realistic_names
from tests.timing import ui_limit
from tinyh5.core.budget import (
    DECODED_STRINGS,
    HDF5_CACHES,
    PLOT_BUFFERS,
    READ_SCRATCH,
    MemoryBudget,
)
from tinyh5.core.util import GiB
from tinyh5.services.fuzzy import fuzzy_score, name_text, path_score, path_tail
from tinyh5.services.page_cost import PageRouter
from tinyh5.services.palette_types import PaletteQuery
from tinyh5.services.paths import AppPaths
from tinyh5.services.types import Kind
from tinyh5.ui.actions import ActionRegistry
from tinyh5.ui.palette.popup import CommandPalette
from tinyh5.ui.palette.sources import CommandSource, ObjectHit, ObjectSource
from tinyh5.ui.tree.model import NODE_ROW_CAP, FlatTreeModel, FNode, connect_browse

pytestmark = pytest.mark.gui

WAIT_MS = 60_000
G1_LINKS = 100_500
G2_LINKS = 100_000
LONG_LINKS = 2_000
LONG_UNIT = "long-name-" * 100
#: Where ``/g1``'s window moves: 500 names leave it, 500 never loaded before enter it.
REBASE_TO = 500
#: Loaded rows once everything is loaded: the root's 4 links, 100,000 + 100,000 + 2,000.
LOADED = 4 + NODE_ROW_CAP + G2_LINKS + LONG_LINKS


# ---------------------------------------------------------------------------------- the file
def _unique(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for i, name in enumerate(names):
        n = name if name not in seen else f"{name}_{i}"
        seen.add(n)
        out.append(n)
    return out


@dataclass(frozen=True)
class BigFile:
    path: Path
    g1: frozenset[str]
    g2: frozenset[str]
    long: tuple[str, ...]


@pytest.fixture(scope="module")
def big_file(tmp_path_factory: pytest.TempPathFactory) -> Iterator[BigFile]:
    names = _unique(realistic_names(G1_LINKS + G2_LINKS))
    long = tuple(LONG_UNIT[:996] + f"{i:04d}" for i in range(LONG_LINKS))
    path = tmp_path_factory.mktemp("g2e") / "big.h5"
    with h5py.File(path, "w") as f:  # libver earliest: symbol-table (old-style) groups
        f.create_dataset("d", data=np.zeros(1, np.int8))
        for gname, chunk in (
            ("g1", names[:G1_LINKS]),
            ("g2", names[G1_LINKS:]),
            ("long", list(long)),
        ):
            gid = f.create_group(gname).id
            for name in chunk:
                gid.links.create_hard(name.encode("utf-8"), f.id, b"/d")
    yield BigFile(path, frozenset(names[:G1_LINKS]), frozenset(names[G1_LINKS:]), long)
    path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------- rig
class Rig:
    """Real services, a real tree, and the palette over a shown main window."""

    def __init__(self, qtbot: QtBot, icons: Any, app_paths: AppPaths) -> None:
        from tinyh5.app import build_services

        self.qtbot = qtbot
        # 1 GiB as W2-D's 200,000-name tests: the tree's names (about 20 MB) stay well inside
        # decoded_strings' share, so no node stops for memory
        self.budget = MemoryBudget(GiB)
        self.router = PageRouter(max_hold_ms=0)
        self.services: Any = build_services(
            self.budget, app_paths, start_worker=True, check_payloads=True, router=self.router
        )
        self.browse: Any = self.services.browse
        self.tree = FlatTreeModel(self.browse, self.budget, router=self.router)
        connect_browse(self.tree, self.browse)
        window = QMainWindow()
        qtbot.addWidget(window)
        self.window = window
        toolbar = QToolBar("Main toolbar", window)
        toolbar.setObjectName("mainToolbar")
        window.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        central = QWidget(window)
        layout = QVBoxLayout(central)
        self.other = QLineEdit(central)
        layout.addWidget(self.other)
        layout.addStretch(1)
        window.setCentralWidget(central)
        self.registry = ActionRegistry(icons, window)
        self.registry.build_menu_bar(window)
        window.addActions(self.registry.window_actions())
        self.commands = CommandSource(self.registry, list)
        # as the window: one ObjectSource, built before any file is open
        self.objects = ObjectSource(self.tree, self.budget)
        self.palette = CommandPalette(self.commands, self.objects, icons, window)
        window.resize(1200, 800)
        window.show()
        qtbot.waitExposed(window)
        window.activateWindow()
        # Draw CJK and accented text once before anything is timed: the first CJK text a
        # process draws pays Qt's font-fallback lookup (25-55 ms measured here, the known
        # "CJK fallback-font stall" that 13 L-6 leaves to the user), and the names of /g1's
        # rebased window are CJK ones (old-style groups list names in byte order).
        self.other.setText("日本語 Grüße ü")
        self.other.grab()
        self.other.clear()
        self.other.setFocus(Qt.FocusReason.OtherFocusReason)
        qtbot.waitUntil(lambda: self.services.worker.state == "ready", timeout=WAIT_MS)
        # stamps: the results list's resets (first results, end of a ranking), the end of the
        # mask build (checked after every turn of the palette's timer)
        self.resets: list[tuple[float, bool]] = []
        self.palette.results_view().model().modelReset.connect(self._on_reset)
        self.complete_at: float | None = None
        self.palette._timer.timeout.connect(self._after_turn)
        self.fid = -1

    def _on_reset(self) -> None:
        self.resets.append((time.perf_counter(), not self.palette.scanning()))

    def _after_turn(self) -> None:
        if self.complete_at is None and self.objects.complete:
            self.complete_at = time.perf_counter()

    # -- the tree ----------------------------------------------------------------------------------
    def open(self, path: Path) -> int:
        fid: int = self.browse.open_file(str(path))
        self.qtbot.waitUntil(lambda: self.tree.file_kind(fid) == Kind.FILE, timeout=WAIT_MS)
        self.fid = fid
        return fid

    def node(self, path: str) -> FNode:
        node = self.tree.node_for(self.fid, path)
        assert node is not None, path
        return node

    def expand(self, path: str) -> FNode:
        flat = self.tree.flat_row_of(self.fid, path)
        assert flat is not None, path
        self.tree.expand_row(flat)
        return self.node(path)

    def load(self, node: FNode) -> None:
        """Page ``node`` in until its window is full or its links end (real pages: the first
        from the I/O thread, the others from the worker)."""
        while True:
            assert node.error is None, node.error
            assert not node.budget_stopped, "the tree stopped for memory"
            if node.exhausted or len(node.names) >= NODE_ROW_CAP:
                return
            if not node.pending:
                assert self.tree.request_more(node)
            self.qtbot.waitUntil(lambda: not node.pending, timeout=WAIT_MS)

    def load_all(self, path: Path) -> None:
        self.open(path)
        self.load(self.expand("/"))
        for group in ("/g1", "/g2", "/long"):
            self.load(self.expand(group))
        assert self.tree.loaded_rows == LOADED, self.tree.loaded_rows

    def rebase(self, path: str, base: int) -> FNode:
        node = self.node(path)
        self.tree.rebase(node, base)
        self.load(node)
        assert node.base == base
        return node

    # -- the palette -------------------------------------------------------------------------------
    def open_palette(self) -> float:
        self.complete_at = None
        t0 = time.perf_counter()
        self.palette.open_palette()
        return t0

    def wait_complete(self, t0: float) -> float:
        """ms from ``t0`` to the end of the turn that completed the masks."""
        self.qtbot.waitUntil(lambda: self.complete_at is not None, timeout=WAIT_MS)
        assert self.complete_at is not None
        return (self.complete_at - t0) * 1000.0

    def key(self, text: str) -> tuple[float, float]:
        """Type ``text`` into the field (``QTest.keyClicks``, one key per character; text that
        is not ASCII is committed at once, as an input method commits it);
        ``(ms to the first results shown, ms to the ranking's end)``."""
        start = len(self.resets)
        t0 = time.perf_counter()
        if text.isascii():
            QTest.keyClicks(self.palette.field(), text)
        else:
            self.palette.field().insert(text)
        self.qtbot.waitUntil(lambda: any(done for _t, done in self.resets[start:]), timeout=WAIT_MS)
        stamps = self.resets[start:]
        first = stamps[0][0]
        end = next(t for t, done in stamps if done)
        return (first - t0) * 1000.0, (end - t0) * 1000.0

    def retype(self, text: str) -> tuple[float, float]:
        """Clear the field (its empty listing is shown at once) and type ``text`` in one go."""
        self.palette.field().clear()
        return self.key(text)

    def masks_complete(self) -> bool:
        """Every name the tree holds now is masked (a call, so mypy never narrows it)."""
        return self.objects.complete

    def object_matches(self) -> int:
        scan = self.palette._scan
        assert scan is not None
        assert scan.done
        return scan.matches - scan.command_matches

    def object_hits(self) -> list[ObjectHit]:
        return [r for r in self.palette.results() if isinstance(r, ObjectHit)]

    def oracle(self, text: str) -> int:
        """Brute force: how many names the tree holds now match ``text`` (3.4 #3's texts)."""
        query = PaletteQuery.parse(text)
        q = query.folded
        count = 0
        for node, names in self.tree.loaded_names():
            if node.parent is None:
                continue
            if query.by_path:
                tail = path_tail(node.path())
                count += sum(1 for name in names if path_score(tail, name, q) is not None)
            else:
                for name in names:
                    folded, original = name_text(name)
                    if fuzzy_score(folded, q, original) is not None:
                        count += 1
        return count

    def assert_rows_live(self) -> None:
        """Every object row names the row it points to in its live node (no stale segment)."""
        for hit in self.object_hits():
            entry = hit.entry
            node = self.tree.node_by_id(entry.node_id)
            assert node is not None, entry
            assert entry.row < len(node.names), entry
            assert node.names[entry.row] == entry.name, (entry, node.names[entry.row])
            assert node.path() == entry.parent_path, entry

    def turns(self, since: int = 0) -> tuple[float, float, int]:
        trace = self.palette.turn_trace()[since:]
        assert trace
        return max(trace), statistics.median(trace), len(trace)

    def close(self) -> None:
        self.palette.release()
        self.objects.release()
        assert self.objects.lease_bytes == 0
        bar = self.registry.menu_bar()
        if bar is not None and bar.parent() is None and shiboken6.isValid(bar):
            shiboken6.delete(bar)
        self.tree.close()
        clean = self.services.shutdown(2.0)
        assert clean, "the I/O thread did not stop within 2 s"
        for account in (HDF5_CACHES, READ_SCRATCH, PLOT_BUFFERS, DECODED_STRINGS):
            assert self.budget.used(account) == 0, (account, self.budget.snapshot())
        if shiboken6.isValid(self.tree):
            shiboken6.delete(self.tree)


@pytest.fixture
def rig(qtbot: QtBot, icons_theme: Any, app_paths: AppPaths, app_runtime: None) -> Iterator[Rig]:
    """The rig, with the objects earlier tests left in this pytest process collected and the
    rest frozen first, as ``app.main`` freezes its start-up objects (``freeze_gc``) and the
    responsiveness scenarios freeze theirs: a full collection during a measured turn then
    walks what this test allocates, not the heap of the hundreds of tests before it (about
    100 ms over 1.5 million tracked objects here, the size of CI run 1's one slow turn on
    Linux, 110.8 ms against a turn median of 8.07 ms, in the refresh test that frees and
    rebuilds the tree's nodes)."""
    del app_runtime
    gc.collect()
    gc.freeze()
    try:
        r = Rig(qtbot, icons_theme.icons, app_paths)
        try:
            yield r
        finally:
            r.close()
    finally:
        gc.unfreeze()


def report(record: Callable[[str, object], None], label: str, **numbers: float) -> None:
    for key, value in numbers.items():
        record(f"{label}:{key}", round(value, 2))
    text = ", ".join(f"{k} {v:.1f}" for k, v in numbers.items())
    sys.stderr.write(f"\n[g2e timing] {label}: {text}\n")


# ---------------------------------------------------------------------------------- tests
def test_typed_at_once_after_the_first_open(
    rig: Rig, big_file: BigFile, record_property: Callable[[str, object], None]
) -> None:
    """Masks not built: "t" typed right after the first open shows first results ≤ 50 ms and
    is fully ranked ≤ 750 ms; no turn over 16 ms (median ≤ 10 ms); the masks are complete when
    the ranking ends; nothing is missed: the match count equals a brute-force count and a
    second ranking on built masks."""
    rig.load_all(big_file.path)
    rig.open_palette()
    assert not rig.masks_complete()
    first, complete = rig.key("t")
    worst, median, turns = rig.turns()
    report(
        record_property,
        "200k real tree, masks not built",
        first_ms=first,
        complete_ms=complete,
        turn_max_ms=worst,
        turn_median_ms=median,
        turns=turns,
    )
    assert rig.masks_complete(), "the ranking ended before every loaded name was masked"
    assert rig.objects.arena.masked_names == LOADED
    matches = rig.object_matches()
    assert matches == rig.oracle("t")
    rig.assert_rows_live()
    assert first <= ui_limit(50.0)
    assert complete <= ui_limit(750.0)
    assert worst <= ui_limit(16.0)
    assert median <= ui_limit(10.0)
    rig.retype("t")
    assert rig.object_matches() == matches


def test_masks_built_then_keystrokes(
    rig: Rig, big_file: BigFile, record_property: Callable[[str, object], None]
) -> None:
    """Masks complete ≤ 500 ms after the first open; then first results ≤ 50 ms after each
    keystroke ("temp", then "c00012" key by key) and "t" fully ranked ≤ 250 ms; no turn over
    16 ms (median ≤ 10 ms); the counts equal the brute force."""
    rig.load_all(big_file.path)
    t0 = rig.open_palette()
    masks_ms = rig.wait_complete(t0)
    assert rig.objects.arena.masked_names == LOADED
    firsts: list[float] = []
    t_complete = 0.0
    for ch in "temp":
        first, complete = rig.key(ch)
        firsts.append(first)
        if ch == "t":
            t_complete = complete
            assert rig.object_matches() == rig.oracle("t")
    assert rig.object_matches() == rig.oracle("temp")
    rig.assert_rows_live()
    rig.palette.field().clear()
    for ch in "c00012":
        first, _complete = rig.key(ch)
        firsts.append(first)
    assert rig.object_matches() == rig.oracle("c00012")
    rig.assert_rows_live()
    worst, median, turns = rig.turns()
    report(
        record_property,
        "200k real tree, masks built",
        masks_ms=masks_ms,
        first_max_ms=max(firsts),
        first_median_ms=statistics.median(firsts),
        t_complete_ms=t_complete,
        turn_max_ms=worst,
        turn_median_ms=median,
        turns=turns,
    )
    assert masks_ms <= ui_limit(500.0)
    assert max(firsts) <= ui_limit(50.0)
    assert t_complete <= ui_limit(250.0)
    assert worst <= ui_limit(16.0)
    assert median <= ui_limit(10.0)


def test_a_rebase_between_built_masks_and_the_next_query(
    rig: Rig, big_file: BigFile, record_property: Callable[[str, object], None]
) -> None:
    """Masks built, palette closed; ``/g1``'s window moves to 500 and is paged in again (real
    worker pages). Reopened, a name that only the new window holds, typed at once (its masks
    not built), is listed: first results ≤ 50 ms, fully ranked ≤ 750 ms; a name only the old
    window held is never listed; every listed row is live; counts equal the brute force; the
    arena holds no dead row's mask among its masked names."""
    rig.load_all(big_file.path)
    g1 = rig.node("/g1")
    old_window = list(g1.names)
    t0 = rig.open_palette()
    rig.wait_complete(t0)
    rig.key("c0")
    rig.palette.close_palette()
    lease_before = rig.objects.lease_bytes

    rig.rebase("/g1", REBASE_TO)
    assert len(g1.names) == NODE_ROW_CAP
    new_window = list(g1.names)
    gone = sorted(set(old_window) - set(new_window))
    came = sorted(set(new_window) - set(old_window))
    assert len(gone) == REBASE_TO
    assert len(came) == REBASE_TO
    assert set(came) <= big_file.g1
    assert rig.tree.loaded_rows == LOADED
    assert not rig.masks_complete()  # the tree moved since the masks were built

    since = len(rig.palette.turn_trace())
    rig.open_palette()
    target = came[len(came) // 2]
    first, complete = rig.key(target)
    worst, median, turns = rig.turns(since)
    report(
        record_property,
        "200k real tree, after a rebase",
        first_ms=first,
        complete_ms=complete,
        turn_max_ms=worst,
        turn_median_ms=median,
        turns=turns,
        lease_before=lease_before,
        lease_after=rig.objects.lease_bytes,
    )
    names = [(h.entry.parent_path, h.entry.name) for h in rig.object_hits()]
    assert ("/g1", target) in names, f"{target!r} of the new window was not listed"
    assert rig.object_matches() == rig.oracle(target)
    rig.assert_rows_live()
    assert rig.masks_complete()
    assert rig.objects.arena.masked_names == LOADED
    assert first <= ui_limit(50.0)
    assert complete <= ui_limit(750.0)
    assert worst <= ui_limit(16.0)
    assert median <= ui_limit(10.0)
    # names that left the window are gone from every ranking
    for old in (gone[0], gone[len(gone) // 2], gone[-1]):
        rig.retype(old)
        listed = [(h.entry.parent_path, h.entry.name) for h in rig.object_hits()]
        assert ("/g1", old) not in listed, f"{old!r} left the window but is still listed"
        assert rig.object_matches() == rig.oracle(old)
        rig.assert_rows_live()
    # ...and come back with the window
    rig.palette.close_palette()
    rig.rebase("/g1", 0)
    rig.open_palette()
    rig.key(gone[0])
    listed = [(h.entry.parent_path, h.entry.name) for h in rig.object_hits()]
    assert ("/g1", gone[0]) in listed
    rig.assert_rows_live()


def test_a_rebase_during_a_ranking(rig: Rig, big_file: BigFile) -> None:
    """``/g1`` rebased while a ranking runs (between two turns, masks not built yet): the
    ranking ends without an error and never reads the old window's rows (every listed row is
    live, or an entry captured before the rebase); once the window is paged in again, the next
    keystroke counts exactly the names the tree holds."""
    rig.load_all(big_file.path)
    g1 = rig.node("/g1")
    old_window = set(g1.names)
    rig.open_palette()
    start = len(rig.resets)
    QTest.keyClicks(rig.palette.field(), "t")
    rig.qtbot.waitUntil(lambda: len(rig.resets) > start, timeout=WAIT_MS)
    assert rig.palette.scanning(), "the ranking ended in its first turn"
    rig.tree.rebase(g1, REBASE_TO)  # names unloaded now, the first page in flight
    rig.qtbot.waitUntil(lambda: not rig.palette.scanning(), timeout=WAIT_MS)
    rig.load(g1)
    came = sorted(set(g1.names) - old_window)
    assert len(came) == REBASE_TO
    rig.key("e")  # "te": a new ranking over the new window
    assert rig.object_matches() == rig.oracle("te")
    rig.assert_rows_live()
    target = came[0]
    rig.retype(target)
    assert ("/g1", target) in [(h.entry.parent_path, h.entry.name) for h in rig.object_hits()]
    rig.assert_rows_live()


def test_long_names_and_path_queries(
    rig: Rig, big_file: BigFile, record_property: Callable[[str, object], None]
) -> None:
    """With the 2,000 names of 1,000 characters and ``/`` queries: no turn over 16 ms (median
    ≤ 10 ms), from the first open (masks not built) on; counts equal the brute force;
    "/long/long-name" lists exactly the 2,000 names of ``/long``."""
    rig.load_all(big_file.path)
    rig.open_palette()
    measured: dict[str, float] = {}
    for query in ("long", "/long/long-name", "/g", "/g2/c00", "aaaaaa"):
        _first, complete = rig.retype(query)
        measured[query] = complete
        assert rig.object_matches() == rig.oracle(query), query
        rig.assert_rows_live()
    worst, median, turns = rig.turns()
    report(
        record_property,
        "200k real tree, long names and paths",
        turn_max_ms=worst,
        turn_median_ms=median,
        turns=turns,
        **{f"{q}_complete_ms": v for q, v in measured.items()},
    )
    rig.retype("long")
    assert rig.object_matches() >= LONG_LINKS
    rig.retype("/long/long-name")  # only /long's paths hold a "/" after "long"
    assert rig.object_matches() == LONG_LINKS
    hits = rig.object_hits()
    assert hits
    assert all(h.entry.parent_path == "/long" for h in hits)
    assert worst <= ui_limit(16.0)
    assert median <= ui_limit(10.0)


def test_closing_the_file_gives_the_masks_back(rig: Rig, big_file: BigFile) -> None:
    """The arena's lease (``decoded_strings``, force) holds at least 8 B per loaded name while
    the file is open; closing the file through the browse service (the tree's real
    ``rowsRemoved``) gives it back at once, and an object query then finds nothing."""
    rig.load_all(big_file.path)
    t0 = rig.open_palette()
    rig.wait_complete(t0)
    held = rig.objects.lease_bytes
    assert held >= 8 * LOADED
    rig.palette.close_palette()
    rig.browse.close_file(rig.fid)
    rig.qtbot.waitUntil(lambda: not rig.tree.files(), timeout=WAIT_MS)
    assert rig.objects.lease_bytes == 0
    rig.open_palette()
    rig.key("/g")
    assert rig.object_hits() == []
    assert rig.object_matches() == 0


def test_a_refresh_while_the_palette_is_open(
    rig: Rig, big_file: BigFile, record_property: Callable[[str, object], None]
) -> None:
    """Refresh (the real ``BrowseService.refresh_file``) while the palette is open with built
    masks: the tree drops every node and expands its groups again as their pages arrive, while
    the palette's turns keep running. Once the tree holds its 202,004 names again, the next
    ranking counts exactly them, lists only live rows, and the arena masks exactly the loaded
    names (the dropped nodes' segments are gone); no turn over 16 ms meanwhile."""
    rig.load_all(big_file.path)
    t0 = rig.open_palette()
    rig.wait_complete(t0)
    rig.key("c00")
    before = rig.object_matches()
    since = len(rig.palette.turn_trace())
    refreshed: list[object] = []
    rig.browse.fileRefreshed.connect(refreshed.append)
    rig.browse.refresh_file(rig.fid)
    rig.qtbot.waitUntil(lambda: bool(refreshed), timeout=WAIT_MS)
    rig.retype("c00")  # a ranking while the tree pages its groups in again
    for group in ("/", "/g1", "/g2", "/long"):
        rig.qtbot.waitUntil(
            lambda g=group: rig.tree.node_for(rig.fid, g) is not None,  # type: ignore[misc]
            timeout=WAIT_MS,
        )
        rig.load(rig.node(group))
    assert rig.tree.loaded_rows == LOADED
    first, complete = rig.retype("c00")
    worst, median, turns = rig.turns(since)
    report(
        record_property,
        "200k real tree, after a refresh",
        first_ms=first,
        complete_ms=complete,
        turn_max_ms=worst,
        turn_median_ms=median,
        turns=turns,
    )
    assert rig.object_matches() == rig.oracle("c00") == before
    rig.assert_rows_live()
    assert rig.masks_complete()
    assert rig.objects.arena.masked_names == LOADED
    assert rig.objects.arena.live_segments == len(
        [n for n, _names in rig.tree.loaded_names() if n.parent is not None]
    )
    assert worst <= ui_limit(16.0)

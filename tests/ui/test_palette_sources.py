# The tests change palette and tree state through Qt calls between assertions, which mypy's
# narrowing of attributes cannot see.
# mypy: disable-error-code="unreachable, redundant-expr"
"""The command palette's sources (Milestone 5b contract 4.4.2, 3.4 #2-#5, 5.2, 8.2
"test_palette_sources.py").

``CommandSource`` on a real ``ActionRegistry`` (with and without its menu bar, for darwin, win32
and linux); ``ObjectSource`` on a real ``FlatTreeModel`` fed by ``FakeBrowse`` with synthetic
files (``delay_ms=None``: pages arrive inside the request). :class:`TreeRig` is shared with
``test_palette_popup.py``.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import shiboken6
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMainWindow
from pytestqt.qtbot import QtBot

from tests.fakes.browse import FakeBrowse, SDataset, SGroup, SLink, SWide
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.util import GiB
from tinyh5.services.fuzzy import (
    COMMAND_BONUS,
    PALETTE_MAX_RESULTS,
    TopK,
    char_mask,
    fuzzy_score,
    name_text,
    path_score,
    path_tail,
)
from tinyh5.services.palette_types import CommandEntry, ObjectEntry, PaletteQuery, join_path
from tinyh5.services.types import Kind
from tinyh5.ui.actions import ACTION_IDS, ActionRegistry
from tinyh5.ui.palette.sources import (
    MENU_SEP,
    RECENT_PREFIX,
    CommandSource,
    ObjectHit,
    ObjectSource,
    PaletteScan,
    highlight_spans,
    key_at,
    match_positions,
    shortcut_text,
    strip_mnemonics,
)
from tinyh5.ui.tree import model as model_mod
from tinyh5.ui.tree.model import FlatTreeModel, FNode, connect_browse

pytestmark = pytest.mark.gui

WAIT_MS = 10_000
FILE = "/virtual/palette.h5"
LONG = "x" * 1_000


# ---------------------------------------------------------------------------- the tree rig
class TreeRig:
    """``FakeBrowse`` + ``FlatTreeModel`` (no view), pages delivered synchronously."""

    def __init__(self, qtbot: QtBot, *, page_size: int = 10_000, budget_bytes: int = GiB) -> None:
        self.qtbot = qtbot
        self.budget = MemoryBudget(budget_bytes)
        self.fake = FakeBrowse(self.budget, delay_ms=None, page_size=page_size)
        self.model = FlatTreeModel(self.fake, self.budget)
        connect_browse(self.model, self.fake)

    def open(self, path: str, spec: SGroup) -> int:
        self.fake.add_synthetic(path, spec)
        fid: int = self.fake.open_file(path)
        self.qtbot.waitUntil(
            lambda: self.model.file_kind(fid) in (Kind.FILE, Kind.FILE_ERROR), timeout=WAIT_MS
        )
        assert self.model.file_kind(fid) == Kind.FILE
        return fid

    def expand(self, fid: int, path: str, *, all_pages: bool = True) -> FNode:
        flat = self.model.flat_row_of(fid, path)
        assert flat is not None, path
        self.model.expand_row(flat)
        node = self.model.node_for(fid, path)
        assert node is not None, path
        self.qtbot.waitUntil(lambda: bool(node.names) or node.exhausted, timeout=WAIT_MS)
        if all_pages:
            self.page_all(node)
        return node

    def page_all(self, node: FNode) -> None:
        while not node.exhausted and node.error is None and not node.budget_stopped:
            loaded = len(node.names)
            if not node.pending and not self.model.request_more(node):
                return

            def moved(loaded: int = loaded) -> bool:
                return len(node.names) > loaded or node.exhausted or not node.pending

            self.qtbot.waitUntil(moved, timeout=WAIT_MS)

    def close(self) -> None:
        self.fake.close()
        self.model.close()
        for obj in (self.model, self.fake):
            if shiboken6.isValid(obj):
                shiboken6.delete(obj)


def demo_spec() -> SGroup:
    return SGroup(
        {
            "alpha": SWide(3_000, prefix="c", width=7),
            "beta": SGroup(
                {
                    "temperature": SDataset("float32", (10,)),
                    "pressure": SDataset("float32", (10,)),
                    "Straße": SDataset("int8", (1,)),
                    "日本語": SDataset("int8", (1,)),
                    "TempSensor": SDataset("int8", (1,)),
                    "inner": SGroup({"leaf": SDataset("int8", (1,))}),
                }
            ),
            "long": SGroup({f"{LONG}{i:02d}": SDataset("int8", (1,)) for i in range(20)}),
            "link": SLink("/beta"),
        }
    )


@pytest.fixture
def tree(qtbot: QtBot) -> Iterator[TreeRig]:
    rig = TreeRig(qtbot)
    yield rig
    rig.close()


def drain(it: Iterator[None], limit: int = 100_000) -> int:
    """Run an iterator of turns to its end; the number of turns."""
    for turns in range(1, limit + 1):
        try:
            next(it)
        except StopIteration:
            return turns
    raise AssertionError(f"not finished after {limit} turns")


def ranked(source: ObjectSource, text: str, top_k: int = PALETTE_MAX_RESULTS) -> list[ObjectHit]:
    top = TopK(top_k)
    drain(source.scan(PaletteQuery.parse(text), top))
    return [r.item for r in top.best() if isinstance(r.item, ObjectHit)]


def names_of(hits: list[ObjectHit]) -> list[str]:
    return [h.entry.name for h in hits]


def brute(model: FlatTreeModel, text: str) -> set[tuple[int, str, str]]:
    """Every loaded name the score accepts for ``text`` (no prefilter, no turns)."""
    q = PaletteQuery.parse(text)
    out: set[tuple[int, str, str]] = set()
    for node, names in model.loaded_names():
        tail = path_tail(node.path())
        for name in names:
            if q.by_path:
                score = path_score(tail, name, q.folded)
            else:
                folded, original = name_text(name)
                score = fuzzy_score(folded, q.folded, original)
            if score is not None:
                out.add((node.file_id, node.path(), name))
    return out


# ---------------------------------------------------------------------------- helpers
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("&Open", "Open"),
        ("T&hin Space (1 000)", "Thin Space (1 000)"),
        ("A && B", "A & B"),
        ("", ""),
    ],
)
def test_strip_mnemonics(text: str, expected: str) -> None:
    assert strip_mnemonics(text) == expected


def test_darwin_text_by_hand_equals_qt_native_text(qapp: Any) -> None:
    """On a macOS host the hand-made symbols equal Qt's native text for every shortcut of the
    darwin table, so another host renders "⇧⌘F" exactly as macOS does."""
    from tinyh5.ui.actions import shortcut_table
    from tinyh5.ui.palette import sources

    if sys.platform != "darwin":
        pytest.skip("Qt's native text is macOS's only on macOS")
    checked = 0
    for sequences in shortcut_table("darwin").values():
        for text in sequences:
            seq = QKeySequence(text)
            native = seq.toString(QKeySequence.SequenceFormat.NativeText)
            assert sources._mac_text(key_at(seq, 0)) == native, text
            checked += 1
    assert checked > 80  # 94 sequences in 5b


@pytest.mark.parametrize(
    ("platform", "expected"),
    [("darwin", "⇧⌘F"), ("win32", "Ctrl+Shift+F"), ("linux", "Ctrl+Shift+F")],
)
def test_shortcut_text_per_platform(qapp: Any, platform: str, expected: str) -> None:
    assert shortcut_text(QKeySequence("Ctrl+Shift+F"), platform) == expected
    assert shortcut_text(QKeySequence(), platform) == ""


def test_shortcut_text_on_another_host(qapp: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A darwin registry built on Linux or Windows still shows macOS's symbols."""
    monkeypatch.setattr(sys, "platform", "linux")
    assert shortcut_text(QKeySequence("Ctrl+Shift+F"), "darwin") == "⇧⌘F"
    assert shortcut_text(QKeySequence("Ctrl+Alt+Left"), "darwin") == "⌥⌘←"
    assert shortcut_text(QKeySequence("Meta+Ctrl+F"), "darwin") == "⌃⌘F"
    assert shortcut_text(QKeySequence("Shift+F6"), "darwin") == "⇧F6"
    assert shortcut_text(QKeySequence("Ctrl+Alt+Return"), "darwin") == "⌥⌘↵"
    assert shortcut_text(QKeySequence("Ctrl+K"), "win32") == "Ctrl+K"


def test_match_positions_are_the_scored_subsequence() -> None:
    for text, query in [
        ("temperature", "tem"),
        ("my_temp_sensor", "ts"),
        ("TempSensor", "ts"),
        ("a" * 50, "aaa"),
        ("xyz", "q"),
        ("long-name-" * 30, "long"),
    ]:
        folded, original = name_text(text)
        found = match_positions(folded, query, original)
        score = fuzzy_score(folded, query, original)
        assert (found is None) == (score is None)
        if found is not None:
            assert "".join(folded[p] for p in found) == query
            assert list(found) == sorted(set(found))
    assert match_positions("abc", "") == ()
    # the boundary start wins, as in the score: "s" after "_" rather than the first "s"
    assert match_positions("is_sensor", "se") == (3, 4)


def test_highlight_spans_follow_the_trees_rule() -> None:
    """Located on casefold, or on lower() when casefold changes the length (model.py)."""
    assert highlight_spans("Temperature", "tem") == (0, 1, 2)
    assert highlight_spans("Straße", "str") == (0, 1, 2)  # casefold "strasse": lower() used
    assert highlight_spans("Straße", "ss") == ()  # "ss" is not in "straße"
    assert highlight_spans("İstanbul", "i") == ()  # both change the length: no highlight
    assert highlight_spans("日本語", "本") == (1,)
    assert highlight_spans("x", "") == ()


# ---------------------------------------------------------------------------- commands
@pytest.fixture
def host(qtbot: QtBot) -> QMainWindow:
    window = QMainWindow()
    qtbot.addWidget(window)
    return window


@pytest.fixture
def registry_for(host: QMainWindow, icons_theme: Any) -> Iterator[Callable[..., ActionRegistry]]:
    made: list[ActionRegistry] = []

    def make(platform: str = sys.platform, *, menus: bool = True) -> ActionRegistry:
        registry = ActionRegistry(icons_theme.icons, host, platform=platform)
        if menus:
            registry.build_menu_bar(host)
        made.append(registry)
        return registry

    yield make
    for registry in made:
        bar = registry.menu_bar()
        if bar is not None and bar.parent() is None and shiboken6.isValid(bar):
            shiboken6.delete(bar)


def by_id(entries: list[CommandEntry]) -> dict[str, CommandEntry]:
    return {e.action_id: e for e in entries}


def test_commands_are_the_enabled_actions_in_menu_order(
    registry_for: Callable[..., ActionRegistry],
) -> None:
    registry = registry_for()
    source = CommandSource(registry, list)
    t0 = time.perf_counter()
    entries = source.entries()
    elapsed = (time.perf_counter() - t0) * 1000.0
    ids = [e.action_id for e in entries]
    actions = registry.all()
    enabled = {i for i, a in actions.items() if a.isEnabled() and a.isVisible()}
    assert set(ids) == {i for i in enabled if not i.startswith("tree.")}
    assert not any(i.startswith("tree.") for i in ids)
    assert len(ids) == len(set(ids))
    # menu order: the menu bar's order (File first, Help last)
    assert ids[0] == "file.open"
    assert ids[-1] == "help.about"
    assert ids.index("view.command_palette") < ids.index("view.sidebar")
    e = by_id(entries)
    assert e["view.command_palette"].menu == "View"
    assert e["view.command_palette"].text == "Command Palette…"
    assert e["edit.settings"].menu == "Edit"
    assert e["view.theme_dark"].menu == f"View{MENU_SEP}Theme"
    assert e["view.theme_system"].checked is True
    assert e["view.theme_dark"].checked is False
    assert e["view.command_palette"].checked is None
    # a disabled action is left out (5.2): disabling one removes it
    actions["view.memory"].setEnabled(False)
    assert "view.memory" not in {x.action_id for x in source.entries()}
    actions["view.memory"].setVisible(False)
    actions["view.memory"].setEnabled(True)
    assert "view.memory" not in {x.action_id for x in source.entries()}
    assert elapsed < 50.0  # well under 1 ms in practice; a loose bound for a loaded machine


def test_mnemonics_stripped_and_submenus_named(registry_for: Callable[..., ActionRegistry]) -> None:
    registry = registry_for()
    for action_id in ("data.int_plain", "data.sep_thin_space"):
        registry.action(action_id).setEnabled(True)
    e = by_id(CommandSource(registry, list).entries())
    assert e["data.int_plain"].text == "Plain"
    assert e["data.int_plain"].menu == MENU_SEP.join(("Data", "Number Format", "Integers"))
    assert e["data.sep_thin_space"].text.startswith("Thin Space")
    assert "&" not in "".join(x.text for x in e.values() if not x.action_id.startswith("file.r"))


@pytest.mark.parametrize(
    ("platform", "search", "palette"),
    [
        ("darwin", "⇧⌘F", "⌘K"),
        ("win32", "Ctrl+Shift+F", "Ctrl+K"),
        ("linux", "Ctrl+Shift+F", "Ctrl+K"),
    ],
)
def test_native_shortcut_text_per_platform(
    registry_for: Callable[..., ActionRegistry], platform: str, search: str, palette: str
) -> None:
    registry = registry_for(platform)
    registry.action("edit.search_file").setEnabled(True)
    e = by_id(CommandSource(registry, list).entries())
    assert e["edit.search_file"].shortcut == search
    assert e["view.command_palette"].shortcut == palette
    assert e["help.about"].shortcut == ""


def test_menus_without_a_menu_bar(registry_for: Callable[..., ActionRegistry]) -> None:
    """Before the menu bar exists the menus come from the ids' prefixes, in ACTION_IDS order."""
    registry = registry_for(menus=False)
    entries = CommandSource(registry, list).entries()
    ids = [x.action_id for x in entries]
    assert ids == [i for i in ACTION_IDS if i in set(ids)]
    e = by_id(entries)
    assert e["view.command_palette"].menu == "View"
    assert e["file.open"].menu == "File"


def test_open_recent_entries(registry_for: Callable[..., ActionRegistry], tmp_path: Any) -> None:
    registry = registry_for()
    paths = [str(tmp_path / "a.h5"), str(tmp_path / "sub" / "b file.h5"), str(tmp_path / "a.h5")]
    registry.set_recent(paths[:2])
    source = CommandSource(registry, lambda: paths)
    entries = source.entries()
    recents = [x for x in entries if x.action_id.startswith(RECENT_PREFIX)]
    assert [x.text for x in recents] == ["Open Recent: a.h5", "Open Recent: b file.h5"]
    assert all(x.menu == "File" and x.shortcut == "" and x.checked is None for x in recents)
    ids = [x.action_id for x in entries]
    assert ids.index(recents[0].action_id) == ids.index("file.open") + 1
    assert source.action(recents[0]) is None


def test_a_broken_recent_list_lists_none(registry_for: Callable[..., ActionRegistry]) -> None:
    def broken() -> list[str]:
        raise OSError("gone")

    entries = CommandSource(registry_for(), broken).entries()
    assert not any(x.action_id.startswith(RECENT_PREFIX) for x in entries)


def test_run_triggers_on_the_next_turn(
    qtbot: QtBot, registry_for: Callable[..., ActionRegistry]
) -> None:
    registry = registry_for()
    source = CommandSource(registry, list)
    fired: list[str] = []
    registry.action("view.memory").triggered.connect(lambda: fired.append("memory"))
    entry = by_id(source.entries())["view.memory"]
    source.run(entry)
    assert fired == []  # not inside the call: the palette closes first
    qtbot.waitUntil(lambda: fired == ["memory"], timeout=WAIT_MS)


def test_run_a_recent_entry(
    qtbot: QtBot, registry_for: Callable[..., ActionRegistry], tmp_path: Any
) -> None:
    path = str(tmp_path / "x.h5")
    opened: list[str] = []
    with_menu = registry_for()
    with_menu.set_recent([path])
    with_menu.recentTriggered.connect(opened.append)
    source = CommandSource(with_menu, lambda: [path])
    entry = next(x for x in source.entries() if x.action_id.startswith(RECENT_PREFIX))
    source.run(entry)
    qtbot.waitUntil(lambda: opened == [path], timeout=WAIT_MS)
    # without the menu bar the registry's signal is emitted directly
    bare = registry_for(menus=False)
    bare.recentTriggered.connect(opened.append)
    source = CommandSource(bare, lambda: [path])
    entry = next(x for x in source.entries() if x.action_id.startswith(RECENT_PREFIX))
    source.run(entry)
    qtbot.waitUntil(lambda: opened == [path, path], timeout=WAIT_MS)


# ---------------------------------------------------------------------------- PaletteScan
def entries_for(texts: list[str]) -> list[CommandEntry]:
    return [CommandEntry(f"cmd.{i}", t, "View", "", None) for i, t in enumerate(texts)]


def test_prefixes_and_command_bonus(tree: TreeRig) -> None:
    fid = tree.open(
        FILE, SGroup({"Plot": SDataset("int8", (1,)), "plotter": SDataset("int8", (1,))})
    )
    tree.expand(fid, "/")
    objects = ObjectSource(tree.model, tree.budget)
    commands = entries_for(["Plot", "Show Plot", "Zoom In"])
    try:
        scan = PaletteScan(PaletteQuery.parse("plot"), commands, objects)
        drain_scan(scan)
        results = scan.results()
        # an equally matching command ranks above the object (COMMAND_BONUS)
        assert isinstance(results[0], CommandEntry)
        assert results[0].text == "Plot"
        kinds = [type(r).__name__ for r in results]
        assert "ObjectHit" in kinds
        assert "CommandEntry" in kinds
        assert scan.matches == len(results)
        scan = PaletteScan(PaletteQuery.parse(">plot"), commands, objects)
        drain_scan(scan)
        assert all(isinstance(r, CommandEntry) for r in scan.results())
        assert [r.text for r in scan.results() if isinstance(r, CommandEntry)] == [
            "Plot",
            "Show Plot",
        ]
        scan = PaletteScan(PaletteQuery.parse("/plot"), commands, objects)
        drain_scan(scan)
        assert scan.results()
        assert all(isinstance(r, ObjectHit) for r in scan.results())
    finally:
        objects.release()
    assert COMMAND_BONUS == 24


def drain_scan(scan: PaletteScan, limit: int = 100_000) -> int:
    for turns in range(1, limit + 1):
        if scan.step():
            return turns
    raise AssertionError("the scan did not end")


def test_the_empty_query_lists_recent_picks_then_commands() -> None:
    commands = entries_for(["A", "B", "C", "D"])
    hit = ObjectHit(ObjectEntry(1, 7, 0, "temp", "/g"), int(Kind.DATASET))
    disabled = CommandEntry("cmd.gone", "Gone", "View", "", None)
    scan = PaletteScan(
        PaletteQuery.parse(""), commands, None, recent=[commands[2], hit, disabled, commands[0]]
    )
    assert scan.step()
    assert scan.results() == [commands[2], hit, commands[0], commands[1], commands[3]]
    # ">" alone: commands only (the object pick is left out)
    scan = PaletteScan(PaletteQuery.parse(">"), commands, None, recent=[hit, commands[3]])
    assert scan.step()
    assert scan.results() == [commands[3], commands[0], commands[1], commands[2]]


def test_recent_picks_rank_first_among_equal_scores() -> None:
    commands = entries_for(["Zoom In", "Zoom Up"])  # equal scores and lengths
    scan = PaletteScan(PaletteQuery.parse("zoom"), commands, None, recent=[commands[1]])
    drain_scan(scan)
    assert scan.results()[0] == commands[1]


# ---------------------------------------------------------------------------- ObjectSource
def test_build_and_scan_find_loaded_names(tree: TreeRig) -> None:
    fid = tree.open(FILE, demo_spec())
    tree.expand(fid, "/")
    tree.expand(fid, "/alpha")
    tree.expand(fid, "/beta")
    source = ObjectSource(tree.model, tree.budget)
    try:
        assert not source.complete
        assert source.total_names() == tree.model.loaded_rows == 4 + 3_000 + 6
        drain(source.build())
        assert source.complete
        assert source.arena.masked_names == tree.model.loaded_rows
        assert source.lease_bytes > 0
        assert tree.budget.used(DECODED_STRINGS) >= source.lease_bytes
        hits = ranked(source, "temp")
        assert names_of(hits)[:2] == ["temperature", "TempSensor"] or set(names_of(hits)[:2]) == {
            "temperature",
            "TempSensor",
        }
        assert hits[0].entry.parent_path == "/beta"
        assert hits[0].entry.path == "/beta/" + hits[0].entry.name
        assert hits[0].kind == int(Kind.DATASET)
        assert names_of(ranked(source, "c0002999")) == ["c0002999"]
        assert "alpha" in names_of(ranked(source, "alp"))
        # a soft link is a loaded name too, with its kind
        link = [h for h in ranked(source, "link") if h.entry.name == "link"]
        assert link
        assert link[0].kind == int(Kind.SOFT)
        # path mode: "/beta/p" matches names under /beta by their whole path
        hits = ranked(source, "/beta/pres")
        assert names_of(hits)[0] == "pressure"
        # a name outside the loaded groups is not found (the tree has not loaded /long)
        assert not ranked(source, LONG[:30])
    finally:
        source.release()
    assert source.lease_bytes == 0
    assert (
        tree.budget.used(DECODED_STRINGS)
        == sum(n.lease.nbytes for n in tree.model._nodes.values() if n.lease is not None)
        + tree.model._badge_lease.nbytes
    )


def test_matches_equal_a_brute_force_score(tree: TreeRig) -> None:
    fid = tree.open(FILE, demo_spec())
    for path in ("/", "/alpha", "/beta", "/long", "/beta/inner"):
        tree.expand(fid, path)
    source = ObjectSource(tree.model, tree.budget)
    try:
        drain(source.build())
        for text in ("c00012", "t", "temp", "/beta/in", "/", "日本", "ß", "ss", LONG[:300], "zzz"):
            top = TopK(10_000)
            scan = source.scan(PaletteQuery.parse(text), top)
            drain(scan)
            got = {
                (r.item.entry.file_id, r.item.entry.parent_path, r.item.entry.name)
                for r in top.best()
                if isinstance(r.item, ObjectHit)
            }
            expected = brute(tree.model, text)
            assert got == expected, text
            assert scan.matches == len(expected), text
    finally:
        source.release()


def test_a_query_typed_before_the_masks_are_built_misses_nothing(tree: TreeRig) -> None:
    """3.4 #2: the masked part first, the rest as it is masked; nothing scored twice."""
    fid = tree.open(FILE, demo_spec())
    for path in ("/", "/alpha", "/beta", "/long"):
        tree.expand(fid, path)
    expected = brute(tree.model, "c00")
    ticks = iter(range(10**9))
    # a clock that advances 1 ms per read: every turn ends after 8 checks (512 items)
    source = ObjectSource(tree.model, tree.budget, clock=lambda: next(ticks) / 1000.0)
    try:
        build = source.build()
        next(build)  # one turn of masks only
        assert not source.complete
        top = TopK(10_000)
        scan = source.scan(PaletteQuery.parse("c00"), top)
        turns = drain(scan)
        assert turns > 3
        assert source.complete
        got = [
            (r.item.entry.file_id, r.item.entry.parent_path, r.item.entry.name)
            for r in top.best()
            if isinstance(r.item, ObjectHit)
        ]
        assert len(got) == len(set(got))  # never scored twice
        assert set(got) == expected
        assert scan.matches == len(expected)
    finally:
        source.release()


def test_new_pages_are_masked_by_the_next_build(tree: TreeRig) -> None:
    tree.fake.page_size = 500
    fid = tree.open(FILE, demo_spec())
    tree.expand(fid, "/")
    node = tree.expand(fid, "/alpha", all_pages=False)
    source = ObjectSource(tree.model, tree.budget)
    try:
        drain(source.build())
        assert not ranked(source, "c0002999")
        version = tree.model.store_version
        tree.page_all(node)
        assert tree.model.store_version != version
        assert not source.complete
        drain(source.build())
        assert names_of(ranked(source, "c0002999")) == ["c0002999"]
        assert source.arena.masked_names == tree.model.loaded_rows
    finally:
        source.release()


def test_a_rebased_node_feeds_no_stale_row(tree: TreeRig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Critic M11, gate 1 (c): after FlatTreeModel.rebase the old window's names are gone and
    the new window's are found, also before the next build turn."""
    monkeypatch.setattr(model_mod, "NODE_ROW_CAP", 1_000)
    fid = tree.open(FILE, demo_spec())
    tree.expand(fid, "/")
    node = tree.expand(fid, "/alpha")
    assert node.names[-1] == "c0000999"
    source = ObjectSource(tree.model, tree.budget)
    try:
        drain(source.build())
        assert names_of(ranked(source, "c0000500")) == ["c0000500"]
        tree.model.rebase(node, 2_000)
        tree.qtbot.waitUntil(lambda: bool(node.names), timeout=WAIT_MS)
        tree.page_all(node)
        assert node.names[0] == "c0002000"
        # before any build turn: the stale segment's rows are never read
        for text in ("c0000500", "c0002500"):
            hits = ranked(source, text)
            for hit in hits:
                live = tree.model.node_by_id(hit.entry.node_id)
                assert live is not None
                assert live.names[hit.entry.row] == hit.entry.name
        assert "c0000500" not in names_of(ranked(source, "c0000500"))
        drain(source.build())
        assert names_of(ranked(source, "c0002500")) == ["c0002500"]
        assert names_of(ranked(source, "c0000500")) == []
        assert source.arena.masked_names == tree.model.loaded_rows
    finally:
        source.release()


def test_an_entry_stays_navigable_after_its_node_is_unloaded(tree: TreeRig) -> None:
    fid = tree.open(FILE, demo_spec())
    tree.expand(fid, "/")
    tree.expand(fid, "/beta")
    inner = tree.expand(fid, "/beta/inner")
    source = ObjectSource(tree.model, tree.budget)
    try:
        drain(source.build())
        hit = ranked(source, "leaf")[0]
        assert hit.entry.path == "/beta/inner/leaf"
        flat = tree.model.flat_row_of(fid, "/beta")
        assert flat is not None
        tree.fake.refresh_file(fid)  # the tree reloads the file: every node is replaced
        tree.qtbot.waitUntil(lambda: tree.model.node_by_id(inner.id) is None, timeout=WAIT_MS)
        assert hit.entry.path == "/beta/inner/leaf"
        assert hit.entry.parent_path == "/beta/inner"
        assert source.entry_text(hit.entry) == ("leaf", "/beta/inner", "palette.h5")
        drain(source.build())
        assert not ranked(source, "leaf")  # not loaded any more
    finally:
        source.release()


def test_closing_files_drops_their_masks_and_the_lease(tree: TreeRig) -> None:
    a = tree.open(FILE, demo_spec())
    b = tree.open("/virtual/other.h5", SGroup({"temp_b": SDataset("int8", (1,))}))
    tree.expand(a, "/")
    tree.expand(a, "/alpha")
    tree.expand(b, "/")
    source = ObjectSource(tree.model, tree.budget)
    try:
        drain(source.build())
        assert source.file_count() == 2
        hit = next(h for h in ranked(source, "temp_b"))
        assert source.entry_text(hit.entry)[2] == "other.h5"
        before = source.lease_bytes
        tree.fake.close_file(a)
        tree.qtbot.waitUntil(lambda: tree.model.file_kind(a) is None, timeout=WAIT_MS)
        assert source.arena.masked_names == 1  # only /temp_b of the other file
        assert source.lease_bytes <= before
        assert not ranked(source, "c0000001")
        tree.fake.close_file(b)
        tree.qtbot.waitUntil(lambda: tree.model.file_kind(b) is None, timeout=WAIT_MS)
        assert source.lease_bytes == 0  # no file open: the whole reservation is back
        assert source.arena.live_segments == 0
        # files opened later are masked again
        c = tree.open("/virtual/third.h5", SGroup({"gamma": SDataset("int8", (1,))}))
        tree.expand(c, "/")
        drain(source.build())
        assert names_of(ranked(source, "gamma")) == ["gamma"]
        assert source.lease_bytes > 0
    finally:
        source.release()
    assert source.lease_bytes == 0


def test_recent_objects_rank_first_among_equal_scores(tree: TreeRig) -> None:
    fid = tree.open(
        FILE,
        SGroup(
            {
                "ga": SGroup({"x1": SDataset("int8", (1,))}),
                "gb": SGroup({"x1": SDataset("int8", (1,))}),
            }
        ),
    )
    for path in ("/", "/ga", "/gb"):
        tree.expand(fid, path)
    source = ObjectSource(tree.model, tree.budget)
    try:
        drain(source.build())
        first = ranked(source, "x1")
        assert [h.entry.parent_path for h in first] == ["/ga", "/gb"]
        source.set_recent([first[1].entry])
        again = ranked(source, "x1")
        assert [h.entry.parent_path for h in again] == ["/gb", "/ga"]
    finally:
        source.release()


def test_scan_and_build_after_release_do_nothing(tree: TreeRig) -> None:
    fid = tree.open(FILE, demo_spec())
    tree.expand(fid, "/")
    source = ObjectSource(tree.model, tree.budget)
    drain(source.build())
    source.release()
    source.release()  # idempotent
    assert drain(source.build()) == 1
    assert ranked(source, "alpha") == []
    assert source.lease_bytes == 0


def test_masks_cover_long_names_by_their_first_256_characters(tree: TreeRig) -> None:
    fid = tree.open(FILE, demo_spec())
    tree.expand(fid, "/")
    tree.expand(fid, "/long")
    source = ObjectSource(tree.model, tree.budget)
    try:
        drain(source.build())
        assert len(ranked(source, "x" * 200, top_k=100)) == 20
        # the distinguishing digits lie past the 256 masked and scored characters (11.2)
        assert char_mask("x07") & ~char_mask(LONG[:256]) != 0
        assert ranked(source, "x07") == []
    finally:
        source.release()


def test_join_path_matches_object_entry_path() -> None:
    entry = ObjectEntry(1, 2, 3, "n", "/")
    assert entry.path == join_path("/", "n") == "/n"

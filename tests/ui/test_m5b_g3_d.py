"""Milestone 5b gate 3 (d): W3-A's manual-check report, re-checked offscreen (contract 9, W3-A's
row: "a manual cocoa run under a minute").

W3-A's run was scripted on the cocoa platform (Qt key sequences through Qt's shortcut map, no
person typing, no CJK input method installed). Its report claims, in order:

1. ⌘K from the tree opened the palette with its field focused; "toggle inspector" + Return hid
   the Inspector and closed the palette; ⌘K from the focused tree filter opened it and ⌘K in its
   field closed it, giving the focus back to the filter.
2. ⇧⌘F "temp" on zoo.h5 found 2 matches in 5,156 links (112 ms).
3. "c0019577" on wide_group.h5 found ``/wide/c0019577`` and Return selected it in the tree with
   the focus kept in the list.
4. ⌘, showed a non-modal Settings dialog (Qt: text "Settings…", ``PreferencesRole``, ⌘,); what
   macOS names the item in the TinyH5 menu was not read (11.3 #5).
5. Budget 2,147,483,648 → 402,653,184 applied in 0.5 ms with the gauge following.
6. The ``/fixed`` table's first tiles in 117 ms (tabs Data, Plot, Summary); its plot ready in
   125 ms (ys ``block0_values`` "id", x ``axis1`` "index").
7. Not done: typing CJK text through an input method (CJK text was inserted directly, since
   ``QTest.keyClicks`` with non-ASCII text aborts in Qt's ``qasciikey``).

Each claim is a test here, driven through the window's own key sequences where the claim used
them, its counts compared with an h5py oracle (``tests/core/walk_oracle.py``), its facts with
h5py, and the input-method path of claim 7 driven with ``QInputMethodEvent`` (preedit, then
commit), which needs no installed input method. Timings are recorded as JUnit properties; they
are taken offscreen on a busy machine, so only the 8.4 limits (``ui_limit``) are asserted.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import h5py
import pytest
from PySide6.QtCore import QModelIndex, Qt
from PySide6.QtGui import QAction, QInputMethodEvent, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QSpinBox, QWidget
from pytestqt.qtbot import QtBot

from tests.conftest import ZOO_LONGDOUBLE
from tests.core.walk_oracle import oracle_walk
from tests.guard import allow_direct_reads
from tests.timing import ui_limit
from tinyh5.core.adapters import table_target

pytestmark = pytest.mark.gui

WAIT_MS = 30_000


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def trigger(window: Any, action_id: str) -> None:
    action = window.registry.action(action_id)
    assert action.isEnabled(), action_id
    action.trigger()


def focus_on(qtbot: QtBot, widget: QWidget) -> None:
    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    qtbot.waitUntil(widget.hasFocus, timeout=10_000)


def wait_current(qtbot: QtBot, window: Any, file_id: int, path: str) -> None:
    def there() -> bool:
        ref = window.tree_view().current_ref()
        return ref is not None and (ref.file_id, ref.path) == (file_id, path)

    qtbot.waitUntil(there, timeout=WAIT_MS)


def keys(window: Any, action_id: str) -> QKeySequence:
    sequence = window.registry.action(action_id).shortcut()
    assert not sequence.isEmpty(), action_id
    return sequence


def menu_ids(window: Any, menu: QMenu) -> list[str]:
    """The registry ids of ``menu``'s actions in order (``"|"`` for a separator, ``"?"`` for an
    action the registry does not own)."""
    owned = {id(action): action_id for action_id, action in window.registry.all().items()}
    out: list[str] = []
    for action in menu.actions():
        if action.isSeparator():
            out.append("|")
        else:
            out.append(owned.get(id(action), "?"))
    return out


def oracle_names(path: Path, text: str) -> tuple[list[str], int, int]:
    """Paths whose link name contains ``text`` (casefolded), links and groups walked: the walk's
    rule as a plain recursion with h5py (``oracle_walk``)."""
    walk = oracle_walk(path)
    q = text.casefold()
    hits = sorted(link.path for link in walk.links if q in link.name.casefold())
    return hits, len(walk.links), walk.groups


# ---------------------------------------------------------------------------------------------
# claim 1: the palette from the tree and the filter
# ---------------------------------------------------------------------------------------------
def test_claim_1_palette_from_the_tree_and_the_filter(search_window: Any) -> None:
    """⌘K in the tree opens the palette with its field focused; "toggle inspector" and Return
    hide the Inspector after the palette closed; ⌘K in the focused tree filter opens it and ⌘K
    in its field closes it, the focus back in the filter."""
    from tinyh5.services.palette_types import CommandEntry

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    zoo = sw.open("zoo.h5")
    sw.go(zoo, "/dtypes")
    palette = w.command_palette()
    sequence = keys(w, "view.command_palette")
    if sys.platform == "darwin":
        assert sequence.toString(QKeySequence.SequenceFormat.NativeText) == "⌘K"
    focus_on(qtbot, w.tree_view())
    QTest.keySequence(w.tree_view(), sequence)
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    qtbot.waitUntil(palette.field().hasFocus, timeout=WAIT_MS)
    assert w.pane_visible("inspector")
    QTest.keyClicks(palette.field(), "toggle inspector")

    def first_is_toggle() -> bool:
        results = palette.results()
        return (
            not palette.scanning()
            and bool(results)
            and isinstance(results[0], CommandEntry)
            and results[0].action_id == "view.inspector"
        )

    qtbot.waitUntil(first_is_toggle, timeout=WAIT_MS)
    QTest.keyClick(palette.field(), Qt.Key.Key_Return)
    assert not palette.is_open()
    qtbot.waitUntil(lambda: not w.pane_visible("inspector"), timeout=WAIT_MS)
    edit = w.tree_panel().filter_edit
    focus_on(qtbot, edit)
    QTest.keySequence(edit, sequence)
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    qtbot.waitUntil(palette.field().hasFocus, timeout=WAIT_MS)
    QTest.keySequence(palette.field(), sequence)
    qtbot.waitUntil(lambda: not palette.is_open(), timeout=WAIT_MS)
    qtbot.waitUntil(edit.hasFocus, timeout=WAIT_MS)


# ---------------------------------------------------------------------------------------------
# claims 2 and 3: the search numbers against an oracle
# ---------------------------------------------------------------------------------------------
def test_claim_2_temp_on_zoo_matches_the_oracle(
    search_window: Any, ci_fixture_path: Any, record_property: Any
) -> None:
    """⇧⌘F with "temp" in the tree filter searches zoo.h5: 2 matches in 5,156 links, as the
    report says, and exactly the h5py oracle's matches, links and groups."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    path = ci_fixture_path("zoo.h5")
    expected, links, groups = oracle_names(path, "temp")
    zoo = sw.open(path)
    sw.go(zoo, "/dtypes")
    edit = w.tree_panel().filter_edit
    focus_on(qtbot, edit)
    QTest.keyClicks(edit, "temp")
    sequence = keys(w, "edit.search_file")
    if sys.platform == "darwin":
        assert sequence.toString(QKeySequence.SequenceFormat.NativeText) == "⇧⌘F"
    QTest.keySequence(edit, sequence)
    qtbot.waitUntil(sw.search_pane.isVisible, timeout=WAIT_MS)
    state = sw.wait_search()
    record_property("zoo_temp_elapsed_ms", round(state.elapsed_ms, 1))
    assert state.phase == "done", state
    assert state.query == "temp"
    assert sorted(hit.path for hit in sw.results.hits()) == expected
    assert (state.matches, state.links, state.groups) == (len(expected), links, groups)
    # the report's numbers (macOS); x86_64 Linux's zoo.h5 has /dtypes/longdouble too
    assert (state.matches, state.links) == (2, 5_156 + ZOO_LONGDOUBLE), "the report's numbers"
    assert state.errors == 0


def test_claim_3_a_wide_child_found_and_selected_with_the_focus_kept(
    search_window: Any, ci_fixture_path: Any
) -> None:
    """ "c0019577" on wide_group.h5 finds ``/wide/c0019577`` only (the oracle's one match), far
    past the tree's first page; Return in the list selects it in the tree and the list keeps the
    focus."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    path = ci_fixture_path("wide_group.h5")
    expected, _links, _groups = oracle_names(path, "c0019577")
    assert expected == ["/wide/c0019577"]
    wide = sw.open(path)
    sw.start_search("c0019577")
    state = sw.wait_search()
    assert state.phase == "done", state
    assert [hit.path for hit in sw.results.hits()] == expected
    view = sw.search_pane.list
    focus_on(qtbot, view)
    view.setCurrentIndex(sw.results.index(0))
    QTest.keyClick(view, Qt.Key.Key_Return)
    wait_current(qtbot, w, wide, "/wide/c0019577")
    assert view.hasFocus()


# ---------------------------------------------------------------------------------------------
# claims 4 and 5: Settings… and the budget
# ---------------------------------------------------------------------------------------------
def test_claim_4_the_settings_item_its_keys_menus_and_dialog(search_window: Any) -> None:
    """6.1-6.2: Settings… is ⌘, (``PreferencesRole`` on darwin, ``NoRole`` elsewhere), last in
    the Edit menu after a separator; Search Whole File… follows Filter Tree there and Copy Path
    in the tree's context menu; View starts with Command Palette… and a separator, Show Search
    Results follows Show Inspector. ⌘, sent to the window shows one non-modal dialog, and a
    second ⌘, raises the same one."""
    from tinyh5.ui.settings.dialog import SettingsDialog

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    action = w.registry.action("edit.settings")
    assert action.text().replace("&", "") == "Settings…"
    sequence = keys(w, "edit.settings")
    if sys.platform == "darwin":
        assert action.menuRole() == QAction.MenuRole.PreferencesRole
        assert sequence.toString(QKeySequence.SequenceFormat.NativeText) == "⌘,"
    else:
        assert action.menuRole() == QAction.MenuRole.NoRole
    bar = w.registry.menu_bar()
    assert bar is not None
    menus = {m.objectName(): m for m in bar.findChildren(QMenu)}
    edit_ids = menu_ids(w, menus["menuEdit"])
    assert edit_ids[-2:] == ["|", "edit.settings"], edit_ids
    i = edit_ids.index("edit.filter")
    assert edit_ids[i : i + 3] == ["edit.filter", "edit.search_file", "edit.goto_path"], edit_ids
    view_ids = menu_ids(w, menus["menuView"])
    assert view_ids[:2] == ["view.command_palette", "|"], view_ids
    j = view_ids.index("view.inspector")
    assert view_ids[j + 1] == "view.search_results", view_ids
    zoo = sw.open("zoo.h5")
    sw.go(zoo, "/dtypes")
    ref = w.tree_view().current_ref()
    assert ref is not None
    context = w.registry.context_menu(ref, w)
    try:
        ids = [x for x in menu_ids(w, context) if x != "|"]
        assert ids[ids.index("edit.copy_path") + 1] == "edit.search_file", ids
    finally:
        context.deleteLater()
    # ⌘, through the window's shortcut map
    w.activateWindow()
    qtbot.waitUntil(w.isActiveWindow, timeout=WAIT_MS)
    focus_on(qtbot, w.tree_view())
    QTest.keySequence(w.tree_view(), sequence)
    qtbot.waitUntil(lambda: w.settings_dialog() is not None, timeout=WAIT_MS)
    dialog = w.settings_dialog()
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    assert not dialog.isModal()
    assert dialog.windowTitle() == "Settings"
    w.activateWindow()
    qtbot.waitUntil(w.isActiveWindow, timeout=WAIT_MS)
    focus_on(qtbot, w.tree_view())
    QTest.keySequence(w.tree_view(), sequence)
    qtbot.waitUntil(dialog.isActiveWindow, timeout=WAIT_MS)
    assert w.settings_dialog() is dialog
    assert len(w.findChildren(SettingsDialog)) == 1


def test_claim_5_a_budget_typed_in_the_dialog_reaches_the_gauge_and_the_worker(
    search_window: Any, settings: Any, monkeypatch: pytest.MonkeyPatch, record_property: Any
) -> None:
    """3.5.2, rule 73: from 2 GiB, 384 typed in the Memory page's field and Return is one
    ``MemoryBudget.set_total(402,653,184)`` on the UI thread (timed: 8.4's limit is 50 ms with a
    full block cache; the report's 0.5 ms had an empty one), stored, shown by the gauge and sent
    to the worker as its share (PING)."""
    from tinyh5.core.budget import WORKER
    from tinyh5.core.util import GiB, MiB
    from tinyh5.services.worker_protocol import WOp, WReply
    from tinyh5.ui.settings.apply import KEY_BUDGET

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    budget = w.services.budget
    applier = w.settings_applier()
    assert applier.apply(KEY_BUDGET, 2 * GiB) is None
    assert budget.total == 2 * GiB
    calls: list[tuple[int, float]] = []
    real = budget.set_total

    def timed(total: int) -> None:
        t0 = time.perf_counter()
        real(total)
        calls.append((int(total), (time.perf_counter() - t0) * 1000))

    monkeypatch.setattr(budget, "set_total", timed)
    trigger(w, "edit.settings")
    dialog = w.settings_dialog()
    qtbot.waitUntil(dialog.isVisible, timeout=WAIT_MS)
    dialog.show_page("memory")
    spin = dialog.findChild(QSpinBox, "budgetSpin")
    focus_on(qtbot, spin)
    spin.lineEdit().selectAll()
    QTest.keyClicks(spin, "384")
    QTest.keyClick(spin, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: budget.total == 402_653_184, timeout=WAIT_MS)
    assert [total for total, _ms in calls] == [384 * MiB], calls
    record_property("set_total_2GiB_to_384MiB_ms", round(calls[0][1], 3))
    assert calls[0][1] <= ui_limit(50), calls
    assert settings.budget_bytes() == 384 * MiB
    gauge = w.status().gauge()
    qtbot.waitUntil(
        lambda: (snap := gauge.snapshot()) is not None and snap.total == 384 * MiB,
        timeout=WAIT_MS,
    )
    worker = w.services.worker
    qtbot.waitUntil(lambda: getattr(worker, "state", "ready") == "ready", timeout=WAIT_MS)

    def worker_total() -> int:
        got: list[WReply] = []
        worker.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=got.append)
        qtbot.waitUntil(lambda: bool(got), timeout=WAIT_MS)
        value = got[-1].value
        assert isinstance(value, dict)
        return int(value["budget_total"])

    qtbot.waitUntil(lambda: worker_total() == budget.limit(WORKER), timeout=WAIT_MS)


# ---------------------------------------------------------------------------------------------
# claim 6: the /fixed table and its default plot
# ---------------------------------------------------------------------------------------------
def test_claim_6_the_fixed_table_and_its_default_plot(
    search_window: Any, ci_fixture_path: Any, record_property: Any
) -> None:
    """Selecting ``/fixed`` shows its table's first tiles (8.4: ≤ 300 ms) on Data | Plot |
    Summary; its Plot tab plots ``id`` (``/fixed/block0_values`` column 0, as h5py's
    ``block0_items`` says) against ``axis1`` titled "index" (pandas wrote no index name)."""
    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    path = ci_fixture_path("pandas_store.h5")
    with h5py.File(path, "r") as f, allow_direct_reads():
        items = [bytes(x).decode() for x in f["/fixed/block0_items"][()]]
        index_name = f["/fixed/axis1"].attrs.get("name")
    assert items == ["id"]
    assert index_name in (b"N.", "N.", None)
    fid = sw.open(path)
    target = table_target("/fixed")
    nav = w.navigation()
    t0 = time.perf_counter()
    nav.go(fid, "/fixed")
    qtbot.waitUntil(lambda: w.table_shown() == (fid, "/fixed"), timeout=WAIT_MS)
    panel = sw.wait_shown(fid, target)
    first_tiles = (time.perf_counter() - t0) * 1000
    record_property("fixed_first_tiles_ms", round(first_tiles, 1))
    assert first_tiles <= ui_limit(300), first_tiles
    assert panel.controller.filled
    assert w.center_tabs().tabs() == ("data", "plot", "summary")
    t1 = time.perf_counter()
    trigger(w, "view.center_plot")
    sw.wait_plotted(fid, target)
    record_property("fixed_plot_ready_ms", round((time.perf_counter() - t1) * 1000, 1))
    spec = sw.plot.spec
    assert spec is not None
    (y,) = spec.ys
    assert (y.path, y.name) == ("/fixed/block0_values", "id"), y
    assert spec.x is not None
    assert (spec.x.path, spec.x.name) == ("/fixed/axis1", "index"), spec.x


# ---------------------------------------------------------------------------------------------
# claim 7: CJK text through an input method
# ---------------------------------------------------------------------------------------------
def test_claim_7_cjk_text_through_an_input_method_in_the_palette(search_window: Any) -> None:
    """3.4 #1 and 7 #8 (an in-window overlay, so an input method's candidate window cannot
    close it): a composition (preedit "にほんご") keeps the palette open and does not run a
    query; the committed "日本語" finds the loaded group ``/groups/unicode/日本語のグループ``,
    and Return on it navigates there and gives the tree the focus."""
    from tinyh5.ui.palette.sources import ObjectHit

    sw = search_window
    w, qtbot = sw.window, sw.qtbot
    zoo = sw.open("zoo.h5")
    group = "/groups/unicode/日本語のグループ"
    sw.go(zoo, group)  # loads /groups/unicode's names into the tree
    sw.go(zoo, "/dtypes")
    palette = w.command_palette()
    focus_on(qtbot, w.tree_view())
    QTest.keySequence(w.tree_view(), keys(w, "view.command_palette"))
    qtbot.waitUntil(palette.is_open, timeout=WAIT_MS)
    field = palette.field()
    qtbot.waitUntil(field.hasFocus, timeout=WAIT_MS)
    preedit = QInputMethodEvent("にほんご", [])
    QApplication.sendEvent(field, preedit)
    qtbot.wait(100)
    assert palette.is_open()
    assert field.text() == ""  # a composition is not text yet
    commit = QInputMethodEvent("", [])
    commit.setCommitString("日本語")
    QApplication.sendEvent(field, commit)
    assert field.text() == "日本語"

    def row_of() -> int | None:
        if palette.scanning():
            return None
        for i, item in enumerate(palette.results()):
            if isinstance(item, ObjectHit) and item.entry.path == group:
                return i
        return None

    qtbot.waitUntil(lambda: row_of() is not None, timeout=WAIT_MS)
    assert palette.is_open()
    row = row_of()
    assert row is not None
    view = palette.results_view()
    view.setCurrentIndex(view.model().index(row, 0, QModelIndex()))
    QTest.keyClick(field, Qt.Key.Key_Return)
    wait_current(qtbot, w, zoo, group)
    qtbot.waitUntil(w.tree_view().hasFocus, timeout=WAIT_MS)
    assert not palette.is_open()

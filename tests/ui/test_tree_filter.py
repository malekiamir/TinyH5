# The tests change model state through Qt calls between assertions, which mypy's narrowing
# of attributes cannot see.
# mypy: disable-error-code="unreachable"
"""Tree filter (contract 4.6 filter rules, 8.2 "test_tree_filter.py", 8.4 filter slices):
matches plus ancestors, incremental narrowing, 50,000-name slices, abandoning a scan on a newer
keystroke, re-filtering when pages arrive, Escape restoring the selection, the footer text."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit
from pytestqt.qtbot import QtBot

from tests.fakes.browse import SDataset, SGroup, SWide
from tests.timing import limit
from tests.ui.test_tree_model import WAIT_MS, Rig
from tinyh5.core.budget import DECODED_STRINGS, MemoryBudget
from tinyh5.core.util import MiB
from tinyh5.services.types import Kind
from tinyh5.ui.tree import filter as filter_mod
from tinyh5.ui.tree.filter import FILTER_SLICE_ROWS, FilterController, FilterResult, TreeFilter
from tinyh5.ui.tree.model import KIND_ROLE, MATCH_ROLE, STATE_ROLE, RowState
from tinyh5.ui.tree.panel import FILTER_INCOMPLETE_NOTE, TreePanel, no_match_title

pytestmark = pytest.mark.gui


def nested_spec() -> SGroup:
    return SGroup(
        {
            "a": {"b": {"target1": SDataset(), "noise": SDataset()}},
            "c": {"target2": SDataset(), "x": SDataset()},
            "zzz": SDataset(),
            "wide": SWide(3_000),
        }
    )


@pytest.fixture
def rig(qtbot: QtBot, icons_theme: Any) -> Iterator[Rig]:
    r = Rig(qtbot, theme=icons_theme, delay_ms=None)
    yield r
    r.close()


@pytest.fixture
def panel_rig(qtbot: QtBot, icons_theme: Any) -> Iterator[tuple[Rig, TreePanel]]:
    r = Rig(qtbot, theme=icons_theme, delay_ms=None)
    assert r.view is not None
    panel = TreePanel(r.model, r.view, icons_theme.theme)
    panel.resize(640, 520)
    panel.show()
    qtbot.waitExposed(panel)
    yield r, panel
    panel.close()
    r.close()


def run_filter(model: Any, query: str, previous: FilterResult | None = None) -> FilterResult:
    flt = TreeFilter(model)
    for _ in flt.start(query, previous):
        pass
    assert flt.result is not None
    return flt.result


def expand_nested(rig: Rig) -> int:
    rig.fake.add_synthetic("/virtual/n.h5", nested_spec())
    fid = rig.open("/virtual/n.h5")
    rig.expand(fid, "/a")
    rig.expand(fid, "/a/b")
    rig.expand(fid, "/c")
    rig.model.collapse_row(rig.flat(fid, "/c"))  # loaded but collapsed: still searched
    rig.expand(fid, "/wide")
    return fid


def visible(rig: Rig) -> list[str]:
    m = rig.model
    out = []
    for i in range(m.rowCount()):
        ref = m.ref_at(i)
        assert ref is not None
        out.append(ref.path if ref.kind != Kind.FILE else "<file>")
    return out


def flat_of(model: Any, fid: int, path: str) -> int:
    flat = model.flat_row_of(fid, path)
    assert flat is not None, path
    return int(flat)


# ---------------------------------------------------------------------------- matching
def test_matches_plus_ancestors(rig: Rig) -> None:
    fid = expand_nested(rig)
    m = rig.model
    resets: list[int] = []
    m.modelReset.connect(lambda: resets.append(1))
    result = run_filter(m, "TARGET")  # case-insensitive
    m.apply_filter(result)
    assert resets == [1]  # one reset per applied result
    assert visible(rig) == ["<file>", "/a", "/a/b", "/a/b/target1", "/c", "/c/target2"]
    assert result.matched == 2
    assert result.total == 6
    assert result.scanned_rows == m.loaded_rows
    assert m.filtering
    for path, state in (("/a", RowState.EXPANDED), ("/c", RowState.EXPANDED)):
        assert m.index(flat_of(m, fid, path), 0).data(STATE_ROLE) == state
    target = flat_of(m, fid, "/a/b/target1")
    assert m.index(target, 0).data(MATCH_ROLE) == (0, 6)
    assert m.index(flat_of(m, fid, "/a"), 0).data(MATCH_ROLE) is None  # ancestor only
    # expand / collapse are disabled while filtering
    rows = m.rowCount()
    m.collapse_row(flat_of(m, fid, "/a"))
    m.toggle_row(flat_of(m, fid, "/c"))
    assert m.rowCount() == rows
    m.apply_filter(None)
    assert not m.filtering
    assert m.flat_row_of(fid, "/c/target2") is None  # /c is collapsed in the tree


def test_more_rows_hidden_while_filtering(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from tinyh5.ui.tree import model as model_mod

    monkeypatch.setattr(model_mod, "NODE_ROW_CAP", 1_000)
    rig.fake.add_synthetic("/virtual/w.h5", SGroup({"wide": SWide(5_000)}))
    fid = rig.open("/virtual/w.h5")
    wide = rig.expand(fid, "/wide")
    assert wide.post == 1
    m = rig.model
    m.apply_filter(run_filter(m, "c"))
    kinds = {m.index(i, 0).data(KIND_ROLE) for i in range(m.rowCount())}
    assert Kind.MORE_AFTER not in kinds
    assert m.rowCount() == 1 + 1 + 1_000
    result = run_filter(m, "c")
    assert result.incomplete_nodes == 1


def test_incremental_narrowing_uses_previous_matches(
    rig: Rig, ci_fixture_path: Callable[[str], Path]
) -> None:
    fid = rig.open(ci_fixture_path("wide_group.h5"))
    wide = rig.expand(fid, "/wide")
    rig.page_all(wide)
    m = rig.model
    first = run_filter(m, "c001")
    m.apply_filter(first)
    assert first.matched == 10_000
    assert first.tested_rows == m.loaded_rows
    narrowed = run_filter(m, "c0012", first)
    assert narrowed.tested_rows == first.matched  # only the previous matches were tested
    full = run_filter(m, "c0012")
    assert narrowed.matches.keys() == full.matches.keys()
    assert all(list(narrowed.matches[k]) == list(full.matches[k]) for k in full.matches)
    assert narrowed.matched == 1_000
    # a shorter query, or names loaded since, scan everything again
    wider = run_filter(m, "c00", narrowed)
    assert wider.tested_rows == m.loaded_rows
    stale = FilterResult(**{**_fields(first), "version": first.version - 1})
    again = run_filter(m, "c0012", stale)
    assert again.tested_rows == m.loaded_rows


def _fields(result: FilterResult) -> dict[str, Any]:
    return {name: getattr(result, name) for name in FilterResult.__dataclass_fields__}


def test_slices_of_300k_names(qtbot: QtBot) -> None:
    """Each slice tests at most 50,000 names and stays under 20 ms (strict; 100 ms relaxed)
    on a synthetic 300,000-row store [T14] (8.4)."""
    budget = MemoryBudget(1024 * MiB, shares={DECODED_STRINGS: 0.9})
    r = Rig(qtbot, view=False, delay_ms=None, page_size=100_000, budget=budget)
    try:
        r.fake.add_synthetic("/virtual/big.h5", SGroup({f"g{i}": SWide(100_000) for i in range(3)}))
        fid = r.open("/virtual/big.h5")
        for i in range(3):
            r.expand(fid, f"/g{i}")
        m = r.model
        assert m.loaded_rows >= 300_000
        flt = TreeFilter(m)
        gen = flt.start("c00999", None)
        slices: list[float] = []
        while True:
            t0 = time.perf_counter()
            try:
                next(gen)
            except StopIteration:
                slices.append((time.perf_counter() - t0) * 1000.0)
                break
            slices.append((time.perf_counter() - t0) * 1000.0)
        assert flt.result is not None
        assert flt.result.matched == 300  # c0099900..c0099999 in each group
        assert flt.result.tested_rows == m.loaded_rows
        assert len(slices) >= m.loaded_rows // FILTER_SLICE_ROWS
        assert max(slices) <= limit(20, 100), slices
    finally:
        r.close()


# ---------------------------------------------------------------------------- controller
def test_debounce_and_new_keystroke_abandons_the_scan(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(filter_mod, "FILTER_SLICE_ROWS", 1_000)  # 300 slices: a long scan
    budget = MemoryBudget(1024 * MiB, shares={DECODED_STRINGS: 0.9})
    r = Rig(qtbot, view=False, delay_ms=None, page_size=100_000, budget=budget)
    edit = QLineEdit()
    try:
        r.fake.add_synthetic("/virtual/big.h5", SGroup({f"g{i}": SWide(100_000) for i in range(3)}))
        fid = r.open("/virtual/big.h5")
        for i in range(3):
            r.expand(fid, f"/g{i}")
        controller = FilterController(r.model, edit)
        applied: list[str | None] = []
        controller.resultReady.connect(lambda res: applied.append(res.query if res else None))
        edit.setText("c0")
        assert controller.running
        qtbot.wait(40)
        assert applied == []  # still inside the 150 ms debounce
        qtbot.waitUntil(lambda: controller.slice_ms != [], timeout=WAIT_MS)  # scan started
        assert controller.running
        edit.setText("c00001")  # newer keystroke: the running scan is dropped
        qtbot.waitUntil(lambda: bool(applied), timeout=WAIT_MS)
        assert applied == ["c00001"]
        assert controller.result is not None
        assert controller.result.matched == 300
        assert r.model.filtering
        edit.setText("")  # cleared at once
        assert applied == ["c00001", None]
        assert not r.model.filtering
    finally:
        edit.deleteLater()
        r.close()


def test_pages_during_filtering_refilter(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(filter_mod, "FILTER_DEBOUNCE_MS", 30)
    r = Rig(qtbot, view=False, delay_ms=0)
    edit = QLineEdit()
    try:
        r.fake.add_synthetic(
            "/virtual/p.h5", SGroup({"late": SWide(500, prefix="hit"), "early": SDataset()})
        )
        fid = r.open("/virtual/p.h5")
        controller = FilterController(r.model, edit)
        r.fake.op_delays["request_page"] = 400
        r.model.expand_row(r.flat(fid, "/late"))  # its page arrives while filtering
        late = r.node(fid, "/late")
        edit.setText("hit")
        qtbot.waitUntil(lambda: controller.result is not None, timeout=WAIT_MS)
        assert controller.result is not None
        assert controller.result.matched == 0
        qtbot.waitUntil(lambda: bool(late.names), timeout=WAIT_MS)  # stored, no flat insert
        qtbot.waitUntil(
            lambda: controller.result is not None and controller.result.matched == 500,
            timeout=WAIT_MS,
        )
        assert r.model.rowCount() == 1 + 1 + 500
    finally:
        edit.deleteLater()
        r.close()


def test_escape_restores_the_selection(panel_rig: tuple[Rig, TreePanel], qtbot: QtBot) -> None:
    rig, panel = panel_rig
    fid = expand_nested(rig)
    view = panel.view
    view.select_flat(rig.flat(fid, "/zzz"))
    panel.focus_filter()
    qtbot.keyClicks(panel.filter_edit, "target")
    qtbot.waitUntil(lambda: rig.model.filtering, timeout=WAIT_MS)
    assert view.current_ref() is None  # /zzz is not shown while filtering
    qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Escape)
    assert panel.filter_edit.text() == ""
    assert not rig.model.filtering
    ref = view.current_ref()
    assert ref is not None
    assert ref.path == "/zzz"
    # a match selected while filtering stays selected when the filter is cleared
    qtbot.keyClicks(panel.filter_edit, "target2")
    qtbot.waitUntil(lambda: rig.model.filtering, timeout=WAIT_MS)
    view.select_flat(flat_of(rig.model, fid, "/c/target2"))
    qtbot.keyClick(panel.filter_edit, Qt.Key.Key_Escape)
    ref = view.current_ref()
    assert ref is not None
    assert ref.path == "/c"  # /c is collapsed in the tree: its nearest visible group


def test_footer_texts_and_zero_matches(panel_rig: tuple[Rig, TreePanel], qtbot: QtBot) -> None:
    rig, panel = panel_rig
    expand_nested(rig)
    loaded = rig.model.loaded_rows
    panel.filter_edit.setText("target")
    qtbot.waitUntil(lambda: rig.model.filtering, timeout=WAIT_MS)
    footer = panel.footer_text()
    assert f"2 matches in {loaded:,} loaded names" in footer
    assert FILTER_INCOMPLETE_NOTE in footer  # /wide holds 1,000 of 3,000 links
    assert panel.state_page.state() == "content"
    panel.filter_edit.setText("nothing-like-this")
    qtbot.waitUntil(lambda: panel.state_page.state() == "empty", timeout=WAIT_MS)
    assert panel.empty_state.title() == no_match_title("nothing-like-this")
    assert panel.empty_state.message() == "Only loaded groups are searched."
    assert not panel.open_button.isVisible()
    panel.filter_edit.clear()
    assert panel.state_page.state() == "content"
    assert panel.footer_text() == "1,000 of 3,000 links loaded in /wide"

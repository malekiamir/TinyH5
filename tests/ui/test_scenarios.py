"""End-to-end targets of contract 8.4 and the large-file scenario L1 of 8.3 (Milestone 2), and
the data grid's cold targets of M3 8.4.

* Every ci fixture file opens and its root rows are painted within 1 s of the request
  (``ui_limit(1000)``: 1 s with ``TINYH5_STRICT_TIMING=1``, 5 s otherwise). "Painted" means
  the tree view's paint reported the rows (``FlatTreeView.paintEvent`` calls
  ``FlatTreeModel.rows_painted`` after the base paint; the test wraps that call).
* **L1** (``large_fixtures``) on the 2,000,004-link file named by ``TINYH5_WIDE_2M`` (skipped
  when unset): open, expand ``/wide`` (first page painted), the badges of one screen, scroll 20
  pages, the worker's count, Go to ``/wide/c1500000`` (worker locate, then the window rebased
  around it), filter "c19" over the loaded names. Run 1 uses the default metadata-cache ceiling
  (the cap is raised for the 44 MiB local heap and badges stay on the I/O thread); run 2 uses
  ``mdc_ceiling=32 MiB`` so the heap cannot be kept (``huge_heap``): badges go to the worker and
  no badge job of ``/wide`` runs on the I/O thread [Q4][Q4b]. Both runs pass the 8.3 criteria.
  Contract 11.3 #9 asked for a 50 ms max-gap assertion on run 2 if three local runs stayed at
  or below 40 ms; they did not (48.3, 41.7 and 68.8 ms on 2026-11-03, swap 1,576 MB used of
  3,072 MB), so run 2 keeps the 8.3 limits. Its largest gaps come from the Inspector's
  ``inspect``/``attrs`` of ``/wide/c1500000`` after Go to: they run on the I/O thread and reload
  the 44 MiB heap that the 32 MiB cache cannot keep [G7]. The 8.4 targets: root painted < 1 s,
  first page painted < 300 ms, the badges of one screen < 150 ms after the cap raise.

M3 8.4 (``/grid_1e10x1e6``: stored data and fill; ``/contig_200g``: unallocated, served as
fill), each **cold**: the file closed and opened again, then ``GridService.clear_caches`` (its
BlockCache entries and chunk caches) and ``GridController.drop_tiles`` before the action:

* Go to Row "1e10" (⌘G, typed, Return) and Ctrl/⌘+End: request to the first paint with every
  visible cell filled within ``ui_limit(300)`` ms (31-34 ms and 5.4-5.7 ms measured [TS6]).
* The scroll stop of G2 (the thumb dragged at random, the caches dropped before the last
  move): filled within ``ui_limit(150)`` ms of the last move, its read uncached.
* Down from row 10^10 - 2 shows 10^10 - 1 and stops; every grid signal that carries a row
  delivers 10^10 - 1 unchanged as a Python int (rule 0.12).

The large-fixture marker keeps L1 out of CI (``-m "not large_fixtures"``); ``tests/conftest.py``
also skips such tests unless ``TINYH5_FIXTURE_PROFILE=full``, so run it as::

    TINYH5_FIXTURE_PROFILE=full TINYH5_WIDE_2M=/path/to/wide_group.h5 \\
        uv run pytest -p no:cacheprovider tests/ui/test_scenarios.py -k l1 -s
"""

from __future__ import annotations

import os
import random
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtTest import QTest

from tests.conftest import FixtureStore
from tests.timing import ui_limit
from tests.ui.test_responsiveness import (
    FILLED_AFTER_STOP_MS,
    JUMP_FILLED_MS,
    WAIT_MS,
    GridDriver,
    Rig,
    ci_file,
    ci_files,
    join,
    make_rig,
)
from tinyh5.core.scrollmap import thumb_travel
from tinyh5.core.util import MiB
from tinyh5.services.goto import GotoTarget
from tinyh5.services.io_context import IoContext
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import WOp
from tinyh5.ui.tree.filter import FilterResult
from tinyh5.ui.tree.model import FlatTreeModel

pytestmark = pytest.mark.gui

__all__ = ["make_rig"]  # the fixture, re-exported so pytest finds it in this module

WIDE_2M_ENV: Final = "TINYH5_WIDE_2M"
WIDE_2M_LINKS: Final = 2_000_004
L1_SCROLL_PAGES: Final = 20
L1_TARGET: Final = "/wide/c1500000"


class PaintSpy:
    """Records every ``rows_painted(first, last)`` the tree view reports, with its time."""

    def __init__(self, model: FlatTreeModel) -> None:
        self.events: list[tuple[int, int, int]] = []
        original = model.rows_painted

        def spy(first: int, last: int) -> None:
            self.events.append((time.perf_counter_ns(), first, last))
            original(first, last)

        model.rows_painted = spy  # type: ignore[method-assign]

    def first_after(self, since_ns: int, first: int, last: int) -> int | None:
        """Time of the first paint at or after ``since_ns`` covering rows ``first..last``."""
        for t, a, b in self.events:
            if t >= since_ns and a <= first and last <= b:
                return t
        return None


def _wait_painted(rig: Rig, spy: PaintSpy, since_ns: int, first: int, last: int) -> int:
    found: list[int] = []

    def painted() -> bool:
        t = spy.first_after(since_ns, first, last)
        if t is not None:
            found.append(t)
        return bool(found)

    rig.qtbot.waitUntil(painted, timeout=WAIT_MS)
    return found[0]


def _root_rows(rig: Rig, fid: int) -> tuple[int, int]:
    """Flat rows of the file row and of its last root link that fits on the screen."""
    flat = rig.flat(fid, "/")
    node = rig.model.node_for(fid, "/")
    children = len(node.names) if node is not None and node.expanded else 0
    visible = max(1, rig.view.viewport().height() // 24 - 1)
    return flat, flat + min(children, visible)


# =============================================================================================
# 8.4: open any file and show the root in under 1 s
# =============================================================================================
def test_every_ci_fixture_shows_its_root_within_1_s(
    make_rig: Callable[..., Rig], fixtures: FixtureStore
) -> None:
    """Request to root rows painted, one file at a time (each closed afterwards): a FILE row
    with its root links, or the FILE_ERROR row of a file that cannot be opened."""
    paths = ci_files(fixtures)
    rig = make_rig()
    model = rig.model
    spy = PaintSpy(model)
    settled: dict[int, int] = {}
    for signal in (model.fileReady, model.fileFailed):
        signal.connect(lambda fid: settled.setdefault(fid, time.perf_counter_ns()))
    times: dict[str, float] = {}
    kinds: dict[str, Kind | None] = {}
    for path in paths:
        t0 = time.perf_counter_ns()
        fid = rig.open(path)

        def known(fid: int = fid) -> bool:
            return fid in settled

        def gone(fid: int = fid) -> bool:
            return model.file_kind(fid) is None

        rig.qtbot.waitUntil(known, timeout=WAIT_MS)
        first, last = _root_rows(rig, fid)
        t_paint = _wait_painted(rig, spy, settled[fid], first, last)
        times[path.name] = (t_paint - t0) / 1e6
        kinds[path.name] = model.file_kind(fid)
        rig.browse.close_file(fid)
        rig.qtbot.waitUntil(gone, timeout=WAIT_MS)
    report = ", ".join(f"{name} {ms:.0f} ms" for name, ms in sorted(times.items()))
    rig.watch.record("open_root_painted_ms", report)
    sys.stdout.write(f"open -> root rows painted: {report}\n")
    worst = max(times.values())
    assert worst < ui_limit(1000), report
    assert set(kinds.values()) <= {Kind.FILE, Kind.FILE_ERROR}, kinds
    assert rig.internal_errors() == []


# =============================================================================================
# L1: the 2,000,004-link group
# =============================================================================================
def _wide_2m() -> Path:
    raw = os.environ.get(WIDE_2M_ENV, "").strip()
    if not raw:
        pytest.skip(f"{WIDE_2M_ENV} is not set (path of the full-profile wide_group.h5)")
    path = Path(raw)
    if not path.is_file():
        pytest.skip(f"{WIDE_2M_ENV}={raw} does not exist")
    return path


def _mdc_huge_heap(ctx: IoContext, _token: object, *, file_id: int) -> bool:
    return ctx.huge_heap(file_id)


@pytest.mark.large_fixtures
@pytest.mark.slow
@pytest.mark.parametrize("ceiling", ["default", "32MiB"])
def test_l1_wide_2m(make_rig: Callable[..., Rig], ceiling: str) -> None:
    """Open, expand, badges of a screen, 20 pages, worker count, Go to c1500000, filter."""
    path = _wide_2m()
    huge = ceiling == "32MiB"
    rig = make_rig(
        io_context=(lambda b, s: IoContext(b, stat_probe=s, mdc_ceiling=32 * MiB)) if huge else None
    )
    ops = rig.spy_worker()
    model = rig.model
    view = rig.view
    spy = PaintSpy(model)
    settled: dict[int, int] = {}
    model.fileReady.connect(lambda fid: settled.setdefault(fid, time.perf_counter_ns()))
    panel = rig.window.tree_panel()
    results: list[FilterResult | None] = []
    panel.filter_controller.resultReady.connect(results.append)
    name = f"L1 2M links, {'32 MiB ceiling (huge heap)' if huge else 'default ceiling'}"
    with rig.measure(name) as m:
        # open: request -> root rows painted
        t0 = time.perf_counter_ns()
        fid = rig.open(path)
        rig.qtbot.waitUntil(lambda: fid in settled, timeout=WAIT_MS)
        first, last = _root_rows(rig, fid)
        open_ms = (_wait_painted(rig, spy, settled[fid], first, last) - t0) / 1e6
        # expand /wide: first page painted
        t1 = time.perf_counter_ns()
        model.expand_row(rig.flat(fid, "/wide"))
        node = rig.node(fid, "/wide")
        rig.qtbot.waitUntil(lambda: len(node.names) >= 1_000, timeout=WAIT_MS)
        top = rig.flat(fid, join("/wide", node.names[0]))
        page_painted = _wait_painted(rig, spy, t1, top, top)
        first_page_ms = (page_painted - t1) / 1e6
        # the badges of one screen
        rig.wait_visible_badges(timeout=WAIT_MS * 2)
        badges_ms = (time.perf_counter_ns() - page_painted) / 1e6
        # scroll 20 pages (tail-paint paging)
        timer = QTimer()
        timer.setInterval(20)
        timer.timeout.connect(view.scrollToBottom)
        timer.start()
        try:
            rig.qtbot.waitUntil(
                lambda: len(node.names) >= (1 + L1_SCROLL_PAGES) * 1_000, timeout=WAIT_MS * 2
            )
        finally:
            timer.stop()
        # the worker's count
        rig.qtbot.waitUntil(lambda: node.total == WIDE_2M_LINKS, timeout=WAIT_MS)
        # Go to /wide/c1500000: worker locate, window rebased around it
        t2 = time.perf_counter()
        rig.window.navigation().go(fid, L1_TARGET)

        def at_target() -> bool:
            ref = view.current_ref()
            return ref is not None and (ref.file_id, ref.path) == (fid, L1_TARGET)

        rig.qtbot.waitUntil(at_target, timeout=WAIT_MS * 2)
        go_ms = (time.perf_counter() - t2) * 1000
        # filter "c19" over the loaded names, then clear it
        t3 = time.perf_counter()
        QTest.keyClicks(panel.filter_edit, "c19")
        rig.qtbot.waitUntil(
            lambda: bool(results) and results[-1] is not None and results[-1].query == "c19",
            timeout=WAIT_MS,
        )
        filter_ms = (time.perf_counter() - t3) * 1000
        result = results[-1]
        QTest.keyClick(panel.filter_edit, Qt.Key.Key_Escape)
        rig.qtbot.waitUntil(lambda: not model.filtering, timeout=WAIT_MS)
        m.notes.update(
            {
                "open (root painted)": f"{open_ms:.0f} ms",
                "first page painted": f"{first_page_ms:.1f} ms",
                "badges of one screen": f"{badges_ms:.0f} ms",
                "Go to c1500000": f"{go_ms:.0f} ms (window base {node.base:,})",
                "filter c19": f"{filter_ms:.0f} ms incl. 150 ms debounce, "
                f"{result.matched if result else 0:,} matches in "
                f"{result.scanned_rows if result else 0:,} names",
            }
        )
    rig.check(m)
    for key, value in m.notes.items():
        rig.watch.record(f"l1_{ceiling}_{key}", value)
    assert open_ms < ui_limit(1000), m.notes
    assert first_page_ms < ui_limit(300), m.notes
    assert node.base <= 1_500_000 < node.base + len(node.names)
    assert any(op == WOp.COUNT and group == "/wide" for op, group, _n in ops)
    assert any(op == WOp.LOCATE and n == "c1500000" for op, _g, n in ops)
    labels = rig.io_labels()
    if huge:
        assert rig.io_call(_mdc_huge_heap, file_id=fid) is True
        assert any(op == WOp.BADGES and group == "/wide" for op, group, _n in ops)
        assert not [label for label in labels if label.startswith("badges /wide")]
    else:
        assert badges_ms < ui_limit(150), m.notes
        assert any(label.startswith("badges /wide") for label in labels)
        assert not any(op == WOp.BADGES for op, _g, _n in ops)
    assert rig.internal_errors() == []


# =============================================================================================
# M3 8.4: cold jumps to row 10^10 - 1, the scroll stop, the last of 10^10 rows
# =============================================================================================
#: (fixture file, dataset): stored data (12 written chunks, the rest fill) and an unallocated
#: contiguous dataset served as fill [TS6].
COLD_DATASETS: Final = (
    ("huge_sparse.h5", "/grid_1e10x1e6"),
    ("huge_contig.h5", "/contig_200g"),
)
TEN_E10: Final = 10**10
#: Go to Row's text: 0-based, so "1e10" is row 10^10, clamped to the last row (10^10 - 1) with
#: a note on /grid_1e10x1e6 (10^10 rows); /contig_200g has 26,843,545,600 rows.
GOTO_TEXT: Final = "1e10"


def _cold_grid(rig: Rig, file_path: Path, path: str) -> tuple[int, GridDriver]:
    """Open ``file_path`` and show ``path``, close the file, open it again and show ``path``,
    then drop its caches and the view's tiles: the next read of the viewport is cold."""
    g = rig.grid()
    fid = rig.open(file_path)
    g.show(fid, path)
    rig.browse.close_file(fid)
    rig.wait(lambda: rig.model.file_kind(fid) is None)
    fid = rig.open(file_path)
    g.show(fid, path)
    g.cold(fid)
    g.grid.focus_cells()
    return fid, g


def _row_shown(g: GridDriver, row: int) -> bool:
    """``row`` is the current row and fully inside the viewport."""
    rows = g.controller.rows
    top = row * rows.item_px - rows.offset
    return g.controller.selection.current[0] == row and 0 <= top <= rows.view_px - rows.item_px


@pytest.mark.parametrize("how", ["goto", "ctrl_end"])
@pytest.mark.parametrize(("file_name", "path"), COLD_DATASETS, ids=[p for _f, p in COLD_DATASETS])
def test_cold_jump_to_the_end_region(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, file_name: str, path: str, how: str
) -> None:
    """Cold (the file reopened, ``clear_caches`` and ``drop_tiles`` first): Go to Row "1e10"
    (⌘G, typed, Return) and Ctrl/⌘+End each fill and paint every visible cell within 300 ms of
    the key (31-34 ms and 5.4-5.7 ms measured [TS6]), and the target row is current and fully
    visible: 10^10 - 1 on ``/grid_1e10x1e6`` both ways; on ``/contig_200g`` row 10^10, and
    26,843,545,599 for Ctrl+End."""
    rig = make_rig()
    _fid, g = _cold_grid(rig, ci_file(fixtures, file_name), path)
    c = g.controller
    nrows = c.rows.count
    clock = g.clock()
    if how == "goto":
        action = rig.window.registry.action("data.goto_row")
        rig.wait(action.isEnabled)
        action.trigger()
        field = g.panel.gobar.field
        rig.wait(field.isVisible)
        QTest.keyClicks(field, GOTO_TEXT)
        expected = min(TEN_E10, nrows - 1)
        t0 = time.perf_counter_ns()
        QTest.keyClick(field, Qt.Key.Key_Return)
    else:
        expected = nrows - 1
        t0 = time.perf_counter_ns()
        g.key(Qt.Key.Key_End, Qt.KeyboardModifier.ControlModifier)
    clock.start(t0)
    rig.wait(clock.ready)
    ms = clock.ms
    clock.close()
    rig.watch.record(f"cold_{how}_{path.strip('/')}_ms", round(ms, 2))
    sys.stdout.write(f"cold {how} on {path}: row {expected:,} filled and painted in {ms:.1f} ms\n")
    assert _row_shown(g, expected), (c.selection.current, c.rows.first_item)
    if how == "ctrl_end":
        assert c.selection.current[1] == c.layout.visual_count - 1
    assert ms <= ui_limit(JUMP_FILLED_MS)
    assert rig.internal_errors() == []


@pytest.mark.parametrize(("file_name", "path"), COLD_DATASETS, ids=[p for _f, p in COLD_DATASETS])
def test_cold_scroll_stop(
    make_rig: Callable[..., Rig], fixtures: FixtureStore, file_name: str, path: str
) -> None:
    """G2's measure on the 10^10-row datasets: the thumb dragged to random places for 1 s,
    then the caches and tiles dropped, then one last move: filled and painted within 150 ms of
    it, the last read uncached (fill values are no cache: ``cache_hits == 0``)."""
    rig = make_rig()
    fid, g = _cold_grid(rig, ci_file(fixtures, file_name), path)
    c, bar = g.controller, g.grid.vbar
    rng = random.Random(4)
    x = bar.width() // 2
    grab = bar.thumb_rect().height() / 2
    travel = thumb_travel(bar.groove_px(), c.rows)

    def at(pos: int) -> QPoint:
        return QPoint(x, round(pos + grab))

    clock = g.clock()
    log = g.tile_log()
    saved = QCursor.pos()
    QTest.mousePress(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(0))
    try:
        assert bar.pressed
        deadline = time.perf_counter() + 1.0
        moves = 0
        last = 0

        def storm() -> Iterator[Callable[[], bool]]:
            nonlocal moves, last
            while time.perf_counter() < deadline:
                last = rng.randint(0, travel)
                QTest.mouseMove(bar, at(last))
                moves += 1
                yield lambda: True

        g.script(storm())
        g.cold(fid)
        final = last
        while final == last:  # the last move must move the thumb
            final = rng.randint(0, travel)
        since = len(log.tiles)
        t0 = time.perf_counter_ns()
        QTest.mouseMove(bar, at(final))
        clock.start(t0)
        rig.wait(clock.ready)
        ms = clock.ms
        read = [t for t in log.tiles[since:] if t.key.source == 0]
    finally:
        QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QCursor.setPos(saved)
        clock.close()
        log.close()
    rig.watch.record(f"cold_scroll_stop_{path.strip('/')}_ms", round(ms, 2))
    sys.stdout.write(
        f"cold scroll stop on {path}: {moves} moves, filled and painted {ms:.1f} ms after the "
        f"last; last read {[(t.cache_hits, t.fill_blocks, t.plan_blocks) for t in read]}\n"
    )
    assert moves >= 100
    assert read, "the last move read nothing"
    assert all(t.cache_hits == 0 for t in read), read
    assert ms <= ui_limit(FILLED_AFTER_STOP_MS)
    assert rig.internal_errors() == []


def test_the_last_of_1e10_rows(make_rig: Callable[..., Rig], fixtures: FixtureStore) -> None:
    """On ``/grid_1e10x1e6``: Go to "1e10" lands on row 9,999,999,999 (clamped, with the note);
    every grid signal and text carrying that row gives it unchanged as a Python int (rule
    0.12); Down from row 10^10 - 2 shows 10^10 - 1 fully and stops there."""
    rig = make_rig()
    fid = rig.open(ci_file(fixtures, "huge_sparse.h5"))
    g = rig.grid()
    g.show(fid, "/grid_1e10x1e6")
    c, panel, grid = g.controller, g.panel, g.grid
    last = TEN_E10 - 1
    rows: dict[str, list[object]] = {}

    def keep(name: str, value: object) -> None:
        rows.setdefault(name, []).append(value)

    c.currentChanged.connect(lambda cur: keep("GridController.currentChanged", cur[0]))
    c.selectionChanged.connect(
        lambda sel: keep("GridController.selectionChanged", sel.rows[0]) if sel else None
    )
    panel.selectionChanged.connect(
        lambda sel: keep("GridPanel.selectionChanged", sel.rows[0]) if sel else None
    )
    panel.gobar.goRequested.connect(lambda target: keep("GoBar.goRequested", target.row))
    grid.valueRequested.connect(lambda cell: keep("DataGrid.valueRequested", cell[0]))
    action = rig.window.registry.action("data.goto_row")
    rig.wait(action.isEnabled)
    action.trigger()
    field = panel.gobar.field
    rig.wait(field.isVisible)
    QTest.keyClicks(field, GOTO_TEXT)
    note = panel.gobar.preview_label.text()
    QTest.keyClick(field, Qt.Key.Key_Return)
    rig.wait(lambda: _row_shown(g, last) and g.filled())
    rig.wait(grid.cells.hasFocus)
    QTest.keyClick(grid.cells, Qt.Key.Key_Space)  # the popover of row 10^10 - 1
    rig.wait(lambda: "DataGrid.valueRequested" in rows)
    for name in (
        "GridController.currentChanged",
        "GridController.selectionChanged",
        "GridPanel.selectionChanged",
        "GoBar.goRequested",
        "DataGrid.valueRequested",
    ):
        assert rows.get(name), f"{name} was not emitted"
        value = rows[name][-1]
        assert type(value) is int, (name, type(value))
        assert value == last, (name, value)
    assert "9,999,999,999" in note, note
    assert panel.position_text().startswith(f"Row {last:,} of 0–{last:,}")
    assert grid.vbar.accessibleDescription() == f"Row {last:,} of 0–{last:,}"
    panel.popup.close()

    # Down from 10^10 - 2 shows 10^10 - 1 and stops
    c.goto(GotoTarget(last - 1, None))
    rig.wait(lambda: _row_shown(g, last - 1))
    QTest.keyClick(grid.cells, Qt.Key.Key_Down)
    assert _row_shown(g, last)
    assert c.rows.offset == c.rows.max_offset
    offset = c.rows.offset
    QTest.keyClick(grid.cells, Qt.Key.Key_Down)
    assert c.selection.current[0] == last
    assert c.rows.offset == offset
    g.settle()
    assert c.cell_flags(last, 0) is not None  # the last row's cells are loaded
    assert rig.internal_errors() == []

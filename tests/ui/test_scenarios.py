"""End-to-end targets of contract 8.4 and the large-file scenario L1 of 8.3.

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

The large-fixture marker keeps L1 out of CI (``-m "not large_fixtures"``); ``tests/conftest.py``
also skips such tests unless ``TINYH5_FIXTURE_PROFILE=full``, so run it as::

    TINYH5_FIXTURE_PROFILE=full TINYH5_WIDE_2M=/path/to/wide_group.h5 \\
        uv run pytest -p no:cacheprovider tests/ui/test_scenarios.py -k l1 -s
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest

from tests.conftest import FixtureStore
from tests.timing import ui_limit
from tests.ui.test_responsiveness import (
    WAIT_MS,
    Rig,
    ci_files,
    join,
    make_rig,
)
from tinyh5.core.util import MiB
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

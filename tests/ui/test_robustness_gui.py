"""Robustness walk through the real window (M2 contract 8.5; the data grid's steps: M3 8.7).

For each ci fixture file (parametrized, so a failure names its file) one window on the real
services opens **every** ci fixture file (the bad ones, ``mat73.mat``, ``userblock.h5``, the VDS
sources, ``zoo_external.h5`` and its raw file too), then walks the file under test:

1. Expand everything reachable breadth first, with no per-group or total cap and every group
   paged to exhaustion (``FlatTreeModel.request_more``). Hard-link cycle rows are not
   expandable; links are never followed.
2. Select every visited row (and the file row), waiting each time until the Inspector's
   overview and attributes and the center summary have loaded it, and open "Show more" for every
   truncated attribute (waiting for its value or its error, then closing the popup). The only
   sampling: ci ``wide_group.h5`` ``/wide`` is paged to exhaustion but only every 100th of its
   20,004 children is selected (contract 11.1 #8).
3. For every DATASET row selected (M3 8.7): its Data tab (the default for a fresh INI) waits
   for the first viewport filled, or for its designed state (null, zero-size, a value card,
   the error state); then Ctrl/⌘+End (the last row **and** the last column: ``/sparse``'s
   131,372 and ``/grid_1e10x1e6``'s 10^6 columns) and every slider of the slice bar moved to
   its last index, and the walk waits again (the current cell must be the last one and every
   slider at its end).
4. Then (M4 8.7) its Plot tab (View > Show Plot): the walk waits for the first painted curve
   (a plot frame after the chart first had something to draw: a line, scatter points, a
   histogram or a density), the designed empty state of 4.6 or the error state; then the Data
   tab again. It never waits for a plot's full refinement (``/grid_1e10x1e6``,
   ``/contig_200g``, ``/series_1e9``): the plot's scans are cancelled when the walk leaves
   the dataset.
5. Close every file.

Pass: the visited links equal a core walk's (``child_entries`` breadth first, pages of 1,000,
hard-link cycles counted once and not entered, as the tree detects them from ancestor
addresses); the file row is FILE exactly when core opens the file; no unhandled exception
(pytest-qt's capture is on; the crash handler is not installed [S11]); no ``ERROR`` record from a
``tinyh5.*`` logger (rule 0.11) and no Qt warning beyond the ignore list
(``qt_log_level_fail = WARNING``); every error the service delivered is a ``TinyH5Error``
presentation (``ErrorInfo.internal`` False), the grid's included; one grid view (a
``GridService.open``) per DATASET row the walk selected; the grid meets exactly the designed
refusals of ``EXPECTED_REFUSALS`` at the rig's 512 MiB (where ``/bigchunk_128m`` reads and only
the 2 GiB chunk is refused), each shown as that dataset's error state; one plot shown
(``PlotPanel.show_dataset``) per DATASET row selected, each ending in a painted curve, an empty
state or an error state, and the plot meets exactly the refusals of ``EXPECTED_PLOT_REFUSALS``
(``PlotService.failed`` and the error states while the walk waits for the plot), which no longer
depend on how many files the worker holds (it closes idle files before a scan plans, M4 3.7);
the worker's pid is the one it started with and its PING reports no Qt module loaded; after
closing, every handle is closed and ``hdf5_caches`` is back to 0. The walk's runtime per file
is printed and attached to the JUnit XML (``robustness_walk_s``).

The walk runs from a 1 ms ``PreciseTimer`` inside one ``qtbot.waitUntil``: each step starts as
soon as the previous one has loaded (a 10 ms poll per row would cost over a minute for zoo.h5).
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pytest
from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtTest import QTest
from pytestqt.qtbot import QtBot

from tests.conftest import FixtureStore, _load_fixturegen_common
from tests.ui.test_responsiveness import (
    CI_FILES,
    WAIT_MS,
    Rig,
    ci_files,
    join,
    make_rig,
    selection_loaded,
    viewport_filled,
)
from tinyh5.core.budget import HDF5_CACHES, MemoryBudget
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import ENTRY_GROUP, child_entries, inspect_node
from tinyh5.core.util import MiB
from tinyh5.services.page_cost import PAGE_SIZE
from tinyh5.services.requests import Priority
from tinyh5.services.types import Kind
from tinyh5.services.worker_protocol import WOp
from tinyh5.ui.main_window import MainWindow
from tinyh5.ui.tree.model import FNode

pytestmark = [pytest.mark.gui, pytest.mark.slow]

__all__ = ["make_rig"]  # the fixture, re-exported so pytest finds it in this module

#: (file, group) -> select every n-th child only (contract 11.1 #8).
SAMPLED: Final = {("wide_group.h5", "/wide"): 100}
#: Groups expanding at the same time.
MAX_ACTIVE: Final = 64
#: Longest wait for one step (a page, a selection, a Show more value).
STEP_S: Final = 30.0
#: Longest whole walk of one file. Locally zoo.h5 takes 82-95 s (5,133 selections) and
#: wide_group.h5 53 s (1,294 selections, 1,025 of them in its 1,024-level chain at about 45 ms
#: each; 145-161 s before the wave-4 integration shortened the displayed 5,000-character
#: paths), so the walk gets its own pytest timeout with room for a slower CI runner.
WALK_MS: Final = 840_000
WALK_TIMEOUT_S: Final = 900
#: The designed refusals the grid steps meet at the rig's 512 MiB, per file: (dataset, viewport,
#: error kind). Nothing else may fail. Each is a first viewport, after which the grid shows the
#: dataset's error state (4.6) in place of the cells, so the walk has no last viewport to go
#: to: CorruptFileError x4 as in 8.7, FilterUnavailableError and ChunkTooLargeError x1 each
#: where the core walk of 8.7 counted first and last viewports (x2 each) [TS13].
EXPECTED_REFUSALS: Final[dict[str, frozenset[tuple[str, str, str]]]] = {
    "bad_corrupt.h5": frozenset(
        {
            ("/corrupt/fl", "first", "CorruptFileError"),
            ("/corrupt/gz", "first", "CorruptFileError"),
        }
    ),
    "bad_truncated.h5": frozenset(
        {
            ("/tail/late", "first", "CorruptFileError"),
            ("/tail/partial", "first", "CorruptFileError"),
        }
    ),
    "bad_filter.h5": frozenset({("/gz", "first", "FilterUnavailableError")}),
    "huge_sparse.h5": frozenset({("/bigchunk_2g", "first", "ChunkTooLargeError")}),
}
#: The designed refusals the plot steps meet at the rig's 512 MiB (worker share 76.8 MiB), per
#: file: (dataset, error kind), from ``PlotService.failed`` and the plot's error state while the
#: walk waits for the first painted curve (M4 8.7). Nothing else may fail.
EXPECTED_PLOT_REFUSALS: Final[dict[str, frozenset[tuple[str, str]]]] = {
    "bad_corrupt.h5": frozenset(
        {("/corrupt/fl", "CorruptFileError"), ("/corrupt/gz", "CorruptFileError")}
    ),
    "bad_truncated.h5": frozenset(
        {("/tail/late", "CorruptFileError"), ("/tail/partial", "CorruptFileError")}
    ),
    "bad_filter.h5": frozenset({("/gz", "FilterUnavailableError")}),
    "huge_sparse.h5": frozenset({("/bigchunk_2g", "ChunkTooLargeError")}),
}
#: The chart phases in which a plot draws (the content page).
PLOT_ACTIVE: Final = frozenset({"coarse", "scanning", "ready"})


# ---------------------------------------------------------------------------------------------
# the core walk
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CoreWalk:
    opens: bool
    links: tuple[str, ...]  # every link reached, breadth first


def core_walk(path: Path) -> CoreWalk:
    """Open ``path`` as ``IoContext.open`` does, then list every group breadth first in pages
    of 1,000; a group whose listing fails keeps the links listed before (the tree's ERROR row).
    A child group whose address is the address of its group or of an ancestor is a hard-link
    cycle: counted once, not entered. Run before any window opens the file (HDF5 shares one
    file object per process between handles)."""
    handle = LocalH5File(str(path), MemoryBudget(256 * MiB))
    try:
        try:
            handle.open()
            root = inspect_node(handle, "/")
            child_entries(handle, "/", 0, PAGE_SIZE)
        except TinyH5Error:
            return CoreWalk(False, ())
        root_addr = root.address.addr if root.address is not None else -1
        links: list[str] = []
        queue: deque[tuple[str, frozenset[int]]] = deque(
            [("/", frozenset({root_addr}) if root_addr >= 0 else frozenset())]
        )
        while queue:
            group, ancestors = queue.popleft()
            start = 0
            while True:
                try:
                    entries = child_entries(handle, group, start, PAGE_SIZE)
                except TinyH5Error:
                    break
                for name, kind, addr in zip(
                    entries.names, entries.kinds, entries.addrs, strict=True
                ):
                    child = join(group, name)
                    links.append(child)
                    if kind == ENTRY_GROUP and not (addr >= 0 and addr in ancestors):
                        queue.append((child, ancestors | {addr} if addr >= 0 else ancestors))
                start += len(entries.names)
                if entries.exhausted or not entries.names:
                    break
        return CoreWalk(True, tuple(links))
    finally:
        handle.close()


# ---------------------------------------------------------------------------------------------
# the UI walk
# ---------------------------------------------------------------------------------------------
class Walker(QObject):
    """Expands, then selects, from a 1 ms timer (UI thread); see the module docstring."""

    def __init__(self, rig: Rig, fid: int, file_name: str) -> None:
        # a Qt child of the window: destroyed with it on the UI thread (rule [C3]), never left
        # to a cyclic GC pass that an I/O thread might run (the wave-3b deadlock)
        super().__init__(rig.window)
        self.rig = rig
        self.fid = fid
        self.file_name = file_name
        self.visited: list[str] = []
        self.to_select: list[str] = ["/"]
        self.kinds: dict[str, Kind] = {"/": Kind.FILE}
        self.selected = 0
        self.shown_more = 0
        self.attr_errors: list[str] = []
        self.failure: str | None = None
        self.phase = "expand"
        self.todo: deque[str] = deque()
        self.active: list[tuple[str, FNode]] = []
        #: The data grid (M3 8.7): every DATASET row selected, the grid steps run for it, the
        #: outcome of each viewport ("first" and "end") and the error kinds each one met.
        self.datasets_selected: list[str] = []
        self.grid_outcomes: list[GridOutcome] = []
        self._grid_stage: str | None = None
        self._stage_kinds: set[str] = set()
        #: The plot (M4 8.7): the outcome of each DATASET row's Plot tab and the error kinds
        #: it met while the walk waited for it.
        self.plot_outcomes: list[PlotOutcome] = []
        self._plot_stage: str | None = None
        self._plot_kinds: set[str] = set()
        self._plot_data_ns: int | None = None
        self._grid_done = False
        self._next = 0
        self._current: str | None = None
        self._attrs: list[str] | None = None
        self._popup: str | None = None
        self._deadline = 0.0
        self._what = ""
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(1)
        self.timer.timeout.connect(self._tick)
        grid = rig.services.grid
        plot = rig.services.plot
        self._signals = (
            (grid.tilesReady, self._on_tiles),
            (grid.failed, self._on_failed),
            (plot.failed, self._on_plot_failed),
            (rig.window.plot_panel().controller.pointsChanged, self._on_plot_points),
        )
        for signal, slot in self._signals:
            signal.connect(slot)

    def close(self) -> None:
        for signal, slot in self._signals:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)

    # The grid opens when the row is selected, while the walk still waits for the Inspector:
    # its failures are recorded from the selection on (the first viewport's kinds), and from
    # Ctrl/⌘+End on for the end's.
    def _on_tiles(self, delivery: Any) -> None:
        if delivery.path == self._current:
            self._stage_kinds.update(f.error.kind for f in delivery.failed)

    def _on_failed(self, failed: Any) -> None:
        if failed.path == self._current and failed.error.kind != "Cancelled":
            self._stage_kinds.add(failed.error.kind)

    def _on_plot_points(self, _series: object) -> None:
        # after the panel's own slot, which hands the arrays to the view: a frame that starts
        # from now on draws them
        controller = self.rig.window.plot_panel().controller
        if self._plot_stage == "show" and self._plot_data_ns is None and _plot_has_data(controller):
            self._plot_data_ns = time.perf_counter_ns()

    def _on_plot_failed(self, failed: Any) -> None:
        if self._plot_stage == "show" and failed.error.kind != "Cancelled":
            self._plot_kinds.add(failed.error.kind)

    @property
    def done(self) -> bool:
        return self.phase == "done" or self.failure is not None

    def run(self, qtbot: QtBot) -> None:
        model = self.rig.model
        if model.file_kind(self.fid) == Kind.FILE:
            root = model.node_for(self.fid, "/")
            assert root is not None
            self.active.append(("/", root))
        else:
            self.phase = "select"
        self._wait_for("first pages")
        self.timer.start()
        try:
            qtbot.waitUntil(lambda: self.done, timeout=WALK_MS)
        finally:
            self.timer.stop()

    # -- steps -------------------------------------------------------------------------------
    def _fail(self, message: str) -> None:
        self.failure = f"{self.file_name}: {message}"
        self.timer.stop()

    def _wait_for(self, what: str) -> None:
        self._what = what
        self._deadline = time.monotonic() + STEP_S

    def _overdue(self) -> bool:
        if time.monotonic() > self._deadline:
            self._fail(f"waited more than {STEP_S:.0f} s for {self._what}")
            return True
        return False

    def _tick(self) -> None:
        try:
            if self.phase == "expand":
                self._expand_step()
            elif self.phase == "select":
                self._select_step()
        except Exception as exc:  # reported as the test's failure, never into Qt
            self._fail(f"{type(exc).__name__}: {exc}")

    def _expand_step(self) -> None:
        model = self.rig.model
        still: list[tuple[str, FNode]] = []
        progressed = False
        for path, node in self.active:
            if node.error is not None or node.exhausted:
                self._record(path, node)
                progressed = True
            elif node.budget_stopped:
                self._fail(f"the memory budget stopped paging {path}")
                return
            else:
                if not node.pending and not model.request_more(node, Priority.PREFETCH):
                    self._fail(f"{path}: no next page could be requested")
                    return
                still.append((path, node))
        self.active = still
        while self.todo and len(self.active) < MAX_ACTIVE:
            path = self.todo.popleft()
            flat = model.flat_row_of(self.fid, path)
            if flat is None:
                self._fail(f"{path} is not a visible row")
                return
            model.expand_row(flat)
            expanded = model.node_for(self.fid, path)
            if expanded is None:
                self._fail(f"{path} did not expand")
                return
            self.active.append((path, expanded))
            progressed = True
        if progressed:
            self._wait_for(f"pages of {len(self.active)} groups")
        elif self._overdue():
            return
        if not self.active and not self.todo:
            self.phase = "select"
            self._wait_for("the first selection")

    def _record(self, path: str, node: FNode) -> None:
        if node.base != 0:
            self._fail(f"{path} was rebased to {node.base}")
            return
        every = SAMPLED.get((self.file_name, path), 1)
        kinds = node.kinds
        for row, name in enumerate(node.names):
            child = join(path, name)
            self.visited.append(child)
            if kinds[row] == Kind.GROUP:
                self.todo.append(child)
            if row % every == 0:
                self.to_select.append(child)
                self.kinds[child] = Kind(kinds[row])

    def _select_step(self) -> None:
        rig = self.rig
        window = rig.window
        current = self._current
        if current is not None:
            if not selection_loaded(window, self.fid, current):
                self._what = f"the inspector and summary of {current} ({_panes(window)})"
                self._overdue()
                return
            if not self._show_more_step():
                return
            if self.kinds.get(current) == Kind.DATASET:
                if not self._grid_done:
                    if not self._grid_step(current):
                        return
                    self._grid_done = True
                if not self._plot_step(current):
                    return
            self.selected += 1
            self._current = None
        if self._next >= len(self.to_select):
            self.phase = "done"
            return
        path = self.to_select[self._next]
        self._next += 1
        flat = rig.model.flat_row_of(self.fid, path)
        if flat is None:
            self._fail(f"{path} is not a visible row to select")
            return
        self._current = path
        self._grid_done = False
        self._stage_kinds = set()
        rig.view.select_flat(flat)
        self._attrs = None
        self._wait_for(f"the inspector and summary of {path}")

    def _show_more_step(self) -> bool:
        """Show more for every truncated attribute of the current row; True when done."""
        inspector = self.rig.window.inspector()
        popup = inspector.popup
        if self._popup is not None:
            if popup.value() is None and popup.error() is None:
                self._overdue()
                return False
            error = popup.error()
            if error is not None:
                self.attr_errors.append(f"{self._current}:{self._popup}: {error.kind}")
            popup.close()
            self.shown_more += 1
            self._popup = None
            return False
        if self._attrs is None:
            model = inspector.attributes_model
            rows = (model.row(i) for i in range(model.rowCount()))
            self._attrs = [row.name for row in rows if row.truncated and row.error is None]
        if self._attrs:
            name = self._attrs.pop(0)
            inspector.attributes_view.showMoreRequested.emit(name)
            self._popup = name
            self._wait_for(f"Show more of {self._current}:{name}")
            return False
        return True

    def _grid_step(self, path: str) -> bool:
        """The Data tab of the selected dataset (M3 8.7): wait for its first viewport filled
        (or its designed state); then Ctrl/⌘+End (the last row and the last column) and every
        slider at its last index, and wait again. True when done."""
        window = self.rig.window
        panel = window.grid_panel()
        c = panel.controller
        if self._grid_stage is None:
            self._grid_stage = "first"
            self.datasets_selected.append(path)
            self._wait_for(f"the first viewport of {path}")
        if self._grid_stage == "first":
            if not (
                window.center().page() == "data"
                and panel.current() == (self.fid, path)
                and c.phase not in ("idle", "opening")
                and viewport_filled(c, panel.grid)
            ):
                self._what = f"the first viewport of {path} ({_grid_state(window)})"
                self._overdue()
                return False
            self._note_stage(path, "first", c.phase)
            grid = panel.grid
            if c.phase != "ready" or grid.isHidden() or c.rows.count == 0:
                self._grid_stage = None
                return True  # a designed state, a value card or no rows: no end to go to
            QTest.keyClick(grid.cells, Qt.Key.Key_End, Qt.KeyboardModifier.ControlModifier)
            bar = panel.slicebar
            if bar is not None:
                for row in list(bar.rows.values()):
                    row.move_to(row.extent - 1)
            self._grid_stage = "end"
            self._stage_kinds = set()
            self._wait_for(f"the end of {path}")
            return False
        bar = panel.slicebar
        settled = c.phase != "ready" or (
            viewport_filled(c, panel.grid)
            and (bar is None or (not bar.throttle.busy() and c.spec == bar.spec))
        )
        if not settled:
            self._what = f"the end of {path} ({_grid_state(window)})"
            self._overdue()
            return False
        if c.phase == "ready":
            last = (c.rows.count - 1, c.layout.visual_count - 1)
            if c.selection.current != last:
                self._fail(f"{path}: Ctrl+End made {c.selection.current} current, not {last}")
                return False
            spec = c.spec
            if bar is not None and spec is not None:
                ends = {d: row.extent - 1 for d, row in bar.rows.items()}
                if any(spec.index[d] != end for d, end in ends.items()):
                    self._fail(f"{path}: the sliders did not reach {ends} ({spec.index})")
                    return False
        self._note_stage(path, "end", c.phase)
        self._grid_stage = None
        return True

    def _plot_step(self, path: str) -> bool:
        """The Plot tab of the selected dataset (M4 8.7): View > Show Plot, wait for the first
        painted curve, the empty state or the error state (:meth:`_plot_outcome`), then the
        Data tab again. True when done."""
        window = self.rig.window
        if self._plot_stage is None:
            action = window.registry.action("view.center_plot")
            if not action.isEnabled():
                self._fail(f"{path}: View > Show Plot is disabled")
                return False
            self._plot_stage = "show"
            self._plot_kinds = set()
            self._plot_data_ns = None
            action.trigger()
            self._wait_for(f"the plot of {path}")
            return False
        panel = window.plot_panel()
        if self._plot_stage == "show":
            outcome = self._plot_outcome(path)
            if outcome is None:
                self._what = f"the plot of {path} ({_plot_state(window)})"
                self._overdue()
                return False
            kinds = set(self._plot_kinds)
            c = panel.controller
            if outcome == "error":
                error = c.error if c.error is not None else panel._inspect_error
                if error is not None:
                    kinds.add(error.kind)
            self.plot_outcomes.append(PlotOutcome(path, outcome, str(c.phase), frozenset(kinds)))
            self._plot_stage = "back"
            action = window.registry.action("view.center_data")
            if not action.isEnabled():
                self._fail(f"{path}: View > Show Data is disabled")
                return False
            action.trigger()
            self._wait_for(f"the Data tab of {path} again")
            return False
        if not (
            window.center().page() == "data" and window.grid_panel().current() == (self.fid, path)
        ):
            self._what = f"the Data tab of {path} again ({_plot_state(window)})"
            self._overdue()
            return False
        self._plot_stage = None
        return True

    def _plot_outcome(self, path: str) -> str | None:
        """``"curve"``, ``"empty"`` or ``"error"`` once the Plot tab shows ``path``'s plot
        that way (its page applied); None while it is still loading or has drawn nothing."""
        window = self.rig.window
        panel = window.plot_panel()
        c = panel.controller
        if window.center().page() != "plot" or panel.current() != (self.fid, path):
            return None
        if panel.sync_pending() or panel.state.loading_pending():
            return None
        page = panel.state.state()
        if page in ("empty", "error"):
            return page
        if page != "content" or c.phase not in PLOT_ACTIVE or panel.view is None:
            return None
        since = self._plot_data_ns
        if since is None:
            return None
        painted = any(
            part == "plot" and start >= since for part, start, _ms in panel.paint_trace.entries()
        )
        return "curve" if painted else None

    def plot_refusals(self) -> set[tuple[str, str]]:
        return {(o.path, kind) for o in self.plot_outcomes for kind in o.kinds}

    def _note_stage(self, path: str, stage: str, phase: str) -> None:
        self.grid_outcomes.append(GridOutcome(path, stage, phase, frozenset(self._stage_kinds)))

    def refusals(self) -> Counter[str]:
        """Error kinds over the viewports the walk reached (one per kind and viewport)."""
        return Counter(kind for o in self.grid_outcomes for kind in o.kinds)


@dataclass(frozen=True)
class PlotOutcome:
    """One dataset's Plot tab in the walk: ``"curve"`` (a frame painted after something to
    draw arrived), ``"empty"`` or ``"error"``, the controller's phase then and the error kinds
    met while the walk waited."""

    path: str
    outcome: str
    phase: str
    kinds: frozenset[str]


def _plot_has_data(c: Any) -> bool:
    """The plot's chart has something to draw: a line series' points, a scatter series'
    points, a histogram or a density."""
    chart = c.chart
    if chart == "histogram":
        return c.histogram() is not None
    if chart == "density":
        return c.density() is not None
    series = range(len(c.styles))
    if chart == "scatter":
        return any((pts := c.scatter(i)) is not None and pts[0].shape[0] > 0 for i in series)
    return any((d := c.drawn(i)) is not None and d.x.shape[0] > 0 for i in series)


def _plot_state(window: MainWindow) -> str:
    panel = window.plot_panel()
    c = panel.controller
    return (
        f"center {window.center().page()}; plot {panel.current()} phase {c.phase} chart "
        f"{c.chart} page {panel.state.state()} status {c.status_text()!r}"
    )


@dataclass(frozen=True)
class GridOutcome:
    """One viewport of the walk's grid steps: the dataset, ``"first"`` or ``"end"``, the grid's
    phase then, and the error kinds the reads of that viewport met."""

    path: str
    stage: str
    phase: str
    kinds: frozenset[str]


def _grid_state(window: MainWindow) -> str:
    panel = window.grid_panel()
    c = panel.controller
    return (
        f"center {window.center().page()}; grid {panel.current()} phase {c.phase} filled "
        f"{c.filled} in flight {len(c.in_flight)}"
    )


def _panes(window: MainWindow) -> str:
    """What the inspector and the summary show and wait for (failure messages)."""
    inspector = window.inspector()
    summary = window.summary()
    return (
        f"current row {window.tree_view().current_ref()}; inspector {inspector.current()} "
        f"inspect {inspector._inspect.token} attrs {inspector._attrs.token}; center "
        f"{window.center().page()}; summary {summary.current()} inspect "
        f"{summary._inspect.token}"
    )


# ---------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------
def test_ci_file_list_matches_the_manifest(fixtures: FixtureStore) -> None:
    """``CI_FILES`` (the parameters below) is every file the ci fixtures produce."""
    common = _load_fixturegen_common()
    assert common is not None
    produced = {
        (name, filename)
        for name in common.FIXTURE_NAMES
        for filename in fixtures.entry(name).get("files", [])
    }
    assert produced == set(CI_FILES)


@pytest.mark.timeout(WALK_TIMEOUT_S)
@pytest.mark.parametrize("file_name", [name for _fixture, name in CI_FILES])
def test_walk_every_object(
    make_rig: Callable[..., Rig],
    fixtures: FixtureStore,
    file_name: str,
    record_property: Callable[[str, object], None],
) -> None:
    paths = ci_files(fixtures)
    target = next(p for p in paths if p.name == file_name)
    expected = core_walk(target)  # before the window opens anything
    rig = make_rig()
    grid_opens: list[str] = []
    service = rig.services.grid
    real_open = service.open

    def spy_open(view: Any, file_id: int, path: str) -> int:
        if file_id == fid:
            grid_opens.append(path)
        return int(real_open(view, file_id, path))

    service.open = spy_open  # type: ignore[method-assign]
    plot_shows: list[str] = []
    plot_panel = rig.window.plot_panel()
    real_show = plot_panel.show_dataset

    def spy_show(file_id: int, path: str, *, spec: Any = None) -> None:
        if file_id == fid:
            plot_shows.append(path)
        real_show(file_id, path, spec=spec)

    plot_panel.show_dataset = spy_show  # type: ignore[method-assign]
    worker = rig.services.worker
    pid = worker.pid
    t0 = time.perf_counter()
    fids = rig.open_paths(paths)
    fid = fids[target]
    model = rig.model
    assert (model.file_kind(fid) == Kind.FILE) == expected.opens, model.file_kind(fid)
    walker = Walker(rig, fid, file_name)
    try:
        walker.run(rig.qtbot)
    finally:
        walker.close()
    walked_s = time.perf_counter() - t0
    refusals = walker.refusals()
    plotted = Counter(o.outcome for o in walker.plot_outcomes)
    summary = (
        f"{file_name}: {len(walker.visited):,} links visited, {walker.selected:,} rows "
        f"selected, {walker.shown_more:,} Show more ({len(walker.attr_errors)} refused or "
        f"failed), {len(walker.datasets_selected):,} datasets shown in the grid "
        f"({len(walker.grid_outcomes):,} viewports, refusals {dict(sorted(refusals.items()))}), "
        f"{len(walker.plot_outcomes):,} plots ({dict(sorted(plotted.items()))}, refusals "
        f"{sorted(walker.plot_refusals())}), {len(rig.errors):,} errors delivered, "
        f"{walked_s:.1f} s"
    )
    record_property("robustness_walk_s", round(walked_s, 2))
    record_property("robustness_walk", summary)
    sys.stdout.write(summary + "\n")  # the runtime per fixture (contract 8.5)
    assert walker.failure is None, walker.failure

    # the same links as core, each once
    missing = sorted(set(expected.links) - set(walker.visited))
    extra = sorted(set(walker.visited) - set(expected.links))
    assert not missing, f"{len(missing)} links not visited, e.g. {missing[:10]}"
    assert not extra, f"{len(extra)} links core does not list, e.g. {extra[:10]}"
    assert len(walker.visited) == len(expected.links)
    assert walker.selected == len(walker.to_select)
    internal = rig.internal_errors()
    assert not internal, [f"{e.kind}: {e.detail}" for e in internal[:10]]

    # the data grid (M3 8.7): one grid view per DATASET row the walk selected, the expected
    # designed refusals only
    assert grid_opens == walker.datasets_selected
    assert len(walker.datasets_selected) == sum(
        1 for p in walker.to_select if walker.kinds.get(p) == Kind.DATASET
    )
    met = {(o.path, o.stage, kind) for o in walker.grid_outcomes for kind in o.kinds}
    assert met == EXPECTED_REFUSALS.get(file_name, frozenset()), met
    for o in walker.grid_outcomes:  # a refusal is shown as the dataset's error state
        assert (o.phase == "error") == bool(o.kinds), o

    # the plot (M4 8.7): one plot per DATASET row the walk selected, the expected designed
    # refusals only, each shown as the plot's error state; the worker lived through the walk
    assert plot_shows == walker.datasets_selected
    assert [o.path for o in walker.plot_outcomes] == walker.datasets_selected
    assert walker.plot_refusals() == EXPECTED_PLOT_REFUSALS.get(file_name, frozenset()), [
        o for o in walker.plot_outcomes if o.kinds
    ]
    for plot_outcome in walker.plot_outcomes:  # a refusal is shown as the plot's error state
        if plot_outcome.kinds:
            assert plot_outcome.outcome == "error", plot_outcome
    assert worker.pid == pid, (pid, worker.pid)
    replies: list[Any] = []
    worker.submit(WOp.PING, file_path="", file_key=(0, 0, 0, 0), on_reply=replies.append)
    rig.qtbot.waitUntil(lambda: bool(replies), timeout=WAIT_MS)
    assert replies[0].ok, replies[0]
    assert replies[0].value["qt_modules"] == [], replies[0].value
    assert replies[0].value["pid"] == pid

    # close everything: every handle closes, the caches go back to 0
    for open_id, _name in model.files():
        rig.browse.close_file(open_id)
    rig.qtbot.waitUntil(lambda: model.files() == [], timeout=WAIT_MS)
    rig.qtbot.waitUntil(lambda: rig.budget.used(HDF5_CACHES) == 0, timeout=WAIT_MS)

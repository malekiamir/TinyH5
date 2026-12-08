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
5. Then (M5a 8.5) its Image tab when ``image_shape`` of the Inspector's ``NodeInfo`` gives one
   (View > Show Image is enabled exactly then): the walk waits for the first canvas frame after
   the overview was first drawn, the designed empty state or the error state, never for a
   build to complete or for ``/grid_1e10x1e6``'s detail; then the Data tab again. For one
   dataset with a grid in ten (the first, the 11th, ...) the Column Statistics pane is shown
   until its rows (the grid's current column) settle, then hidden. For every dataset with a
   grid (cells shown: no value card, no designed state, at least one row and column) the first
   :data:`EXPORT_ROWS` rows × :data:`EXPORT_COLS` columns are selected and exported through
   Data > Export Data… to CSV, and to NPY when the dialog allows it (``npy_refusal``), into the
   test's temp folder: the CSV is read back with ``csv.reader`` (a header line and one record
   per row, a row-number field and one per column), the NPY through
   ``np.load(mmap_mode="r")`` (its shape or fields), the numeric columns of both compared value
   by value, and both files are deleted at once.
6. Milestone 5b (8.5): every GROUP row whose ``Inspected`` NodeInfo has ``table_kind`` (a
   pandas key: the window shows its table target) gets the table steps: its Data tab (the
   first viewport filled, or the designed state of the table without rows), its Plot tab (the
   first painted curve or the empty state) and a CSV export of its first :data:`EXPORT_ROWS` ×
   :data:`EXPORT_COLS` cells, read back and compared value by value with the h5py oracle of
   ``tests.core.table_oracle`` (read before the window opens the file) for every numeric
   column, then deleted. A file with pandas keys is walked in a 1200 × 800 window (at the
   796 px default a table's row labels leave its cells no width). Then every other file is
   closed and the file is searched for "a" through the Search Results pane (names; zoo.h5 also
   with attribute names and values), waited to its end or its designed state ("No file to
   search" for a file the window could not open): the matches, links, groups, errors and stop
   reason are pinned (:data:`EXPECTED_SEARCH`) and equal the in-process search of the file.
7. Close every file.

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
the Image tab is shown once per dataset ``image_shape`` names, each ending painted, empty or
in the error state, and the image meets exactly the refusals of ``EXPECTED_IMAGE_REFUSALS``;
the statistics and the exports meet exactly those of ``EXPECTED_STATS_REFUSALS`` and
``EXPECTED_EXPORT_REFUSALS``, every other export finishing with its file in place; no
``*.tinyh5-part`` file is left; the worker's pid is the one it started with and its PING
reports no Qt module loaded; Milestone 5b: the pandas keys h5py finds are exactly the tables
shown (13 in pandas_store.h5, none elsewhere), each ending ready (or empty) with a plot and a
CSV export done, and no ``ScanSpec`` built in this process nor any scan request sent to the
worker names a table target (rule 65); after closing, every handle is closed and
``hdf5_caches`` is back to 0. The walk's runtime per file
is printed and attached to the JUnit XML (``robustness_walk_s``).

The walk runs from a 1 ms ``PreciseTimer`` inside one ``qtbot.waitUntil``: each step starts as
soon as the previous one has loaded (a 10 ms poll per row would cost over a minute for zoo.h5).
"""

from __future__ import annotations

import contextlib
import csv
import math
import os
import sys
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest
from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtTest import QTest
from pytestqt.qtbot import QtBot

from tests.conftest import (
    ZOO_LONGDOUBLE,
    FixtureStore,
    _load_fixturegen_common,
    require_free_disk,
)
from tests.ui.test_responsiveness import (
    CI_FILES,
    WAIT_MS,
    Rig,
    ci_files,
    holds_nul,
    join,
    make_rig,
    selection_loaded,
    viewport_filled,
)
from tinyh5.core.adapters import is_table_target, split_target, table_target
from tinyh5.core.budget import HDF5_CACHES, MemoryBudget
from tinyh5.core.errors import TinyH5Error
from tinyh5.core.filehandle import LocalH5File
from tinyh5.core.nodeinfo import ENTRY_GROUP, child_entries, inspect_node
from tinyh5.core.util import MiB
from tinyh5.services.export_types import (
    EXPORT_PART_SUFFIX,
    DataExportDone,
    DataExportFailed,
    ExportFormat,
)
from tinyh5.services.image_types import image_shape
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
#: walk waits for the first painted curve (M4 8.7). Nothing else may fail, apart from
#: ``OPTIONAL_PLOT_REFUSALS``.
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
#: Designed refusals the walk may meet or not, per file: the worker's 76.8 MiB share refuses
#: ``/bigchunk_128m``'s 128 MiB chunk (its scan and range jobs) within a few milliseconds of
#: the coarse preview's view (M5a gate 2 traced 1 to 8 ms), so whether the walk sees the
#: preview's first painted frame or the refusal first is a race; either way the plot ends in
#: the error state with the raise offer.
OPTIONAL_PLOT_REFUSALS: Final[dict[str, frozenset[tuple[str, str]]]] = {
    "huge_sparse.h5": frozenset({("/bigchunk_128m", "ChunkTooLargeError")}),
}
#: The chart phases in which a plot draws (the content page).
PLOT_ACTIVE: Final = frozenset({"coarse", "scanning", "ready"})
#: M5a 8.5: the designed refusals the image steps meet at 512 MiB (worker share 76.8 MiB), per
#: file: (dataset, error kind) from ``ImageService.failed`` and the error state while the walk
#: waits for the first paint. Nothing else may fail. The worker's overview build cannot hold
#: one 128 MiB or 2 GiB chunk (the error state with the raise offer, 5.1).
EXPECTED_IMAGE_REFUSALS: Final[dict[str, frozenset[tuple[str, str]]]] = {
    "huge_sparse.h5": frozenset(
        {("/bigchunk_128m", "ChunkTooLargeError"), ("/bigchunk_2g", "ChunkTooLargeError")}
    ),
}
#: M5a 8.5: the designed refusals of the statistics steps (failed rows), per file.
EXPECTED_STATS_REFUSALS: Final[dict[str, frozenset[tuple[str, str]]]] = {}
#: M5a 8.5: the designed refusals of the export steps (``ExportService.failed``), per file:
#: (dataset, format, error kind). ``/bigchunk_128m``'s grid reads at 512 MiB, but the worker's
#: share cannot decode its 128 MiB chunk (the failure box with the raise offer, 5.3);
#: ``/bigchunk_2g`` has no grid to export from.
EXPECTED_EXPORT_REFUSALS: Final[dict[str, frozenset[tuple[str, str, str]]]] = {
    "huge_sparse.h5": frozenset(
        {
            ("/bigchunk_128m", "csv", "ChunkTooLargeError"),
            ("/bigchunk_128m", "npy", "ChunkTooLargeError"),
        }
    ),
}
#: M5a 8.5: how many of each file's datasets the Export Data dialog refuses as NPY (5.3's
#: "NPY cannot hold {kind} ('{column}'); ..."): variable-length strings, references, object
#: columns. The walk's selections are rectangular, so the rectangle refusal never appears.
EXPECTED_NPY_REFUSED: Final[dict[str, int]] = {
    "big_table.h5": 1,
    "pandas_store.h5": 4,
    "wide_group.h5": 3,
    "zoo.h5": 11,
}
NPY_REFUSAL_PREFIX: Final = "NPY cannot hold "
#: The image phases in which a canvas draws.
IMAGE_ACTIVE: Final = frozenset({"building", "ready", "stopped"})
#: A statistics row has settled in these phases.
STATS_DONE: Final = frozenset({"exact", "stopped", "failed", "unavailable", "not_numeric"})
#: The statistics pane is shown for one dataset with a grid in this many (the first, ...).
STATS_EVERY: Final = 10
#: The exported selection: the first rows and columns of the grid (8.5: at most 100 × 64,
#: 51 KB of int64 NPY), and the free disk the exports need (each export also wants the
#: worker's 1 GiB margin, M5a rule 53).
EXPORT_ROWS: Final = 100
EXPORT_COLS: Final = 64
EXPORT_WRITE_BYTES: Final = 1_000_000
#: Column kinds whose CSV text and NPY value the walk compares value by value.
NUMBER_KINDS: Final = frozenset({"int", "float"})
#: The longest CSV field the walk reads back (``csv``'s default limit is 128 KiB).
CSV_FIELD_MAX: Final = 1 << 30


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

    def __init__(
        self,
        rig: Rig,
        fid: int,
        file_name: str,
        export_dir: Path,
        oracles: dict[str, Any] | None = None,
    ) -> None:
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
        #: The image, statistics and export steps (M5a 8.5).
        self.image_shows: list[str] = []
        self.image_outcomes: list[ImageOutcome] = []
        self._image_stage: str | None = None
        self._image_expected = False
        self._image_kinds: set[str] = set()
        self._image_drawn_ns: int | None = None
        self.grids = 0  #: datasets with a grid (cells shown) so far
        self._has_grid = False
        self.stats_outcomes: list[StatsOutcome] = []
        self._stats_stage: str | None = None
        self.export_dir = export_dir
        self.export_outcomes: list[ExportOutcome] = []
        self.npy_refused: list[tuple[str, str]] = []  #: (dataset, the dialog's text)
        self._export_stage: str | None = None
        self._export_formats: list[ExportFormat] = []
        self._export_shape = (0, 0)
        self._export_out: Path | None = None
        self._exported = 0
        self._export_specs: dict[str, Any] = {}
        self._export_ends: dict[str, tuple[str, str]] = {}  #: out path -> ("done" | kind, text)
        self._last_csv: list[list[str]] | None = None  #: the dataset's CSV, read back
        #: The steps of a DATASET row, in order, and the next one to run.
        self._stages: tuple[Callable[[str], bool], ...] = (
            self._grid_step,
            self._plot_step,
            self._image_step,
            self._stats_step,
            self._export_step,
        )
        self._stage_i = 0
        #: Milestone 5b 8.5: a pandas key's group (``table_kind`` in its NodeInfo) shows its
        #: table: its Data tab (the first viewport), its Plot tab and a CSV export of its first
        #: cells, read back and compared with the h5py oracle's values (``oracles``: group ->
        #: ``tests.core.table_oracle.OracleTable``, read before the window opened the file).
        self.oracles = dict(oracles or {})
        self.tables_shown: list[str] = []
        self.table_grid_outcomes: list[GridOutcome] = []
        self.table_plot_outcomes: list[PlotOutcome] = []
        self.table_export_outcomes: list[ExportOutcome] = []
        #: group -> numeric columns of its CSV compared value by value with the oracle
        self.table_compared: dict[str, int] = {}
        self._table: str | None = None  #: the current row's table target
        self._table_stages: tuple[Callable[[str], bool], ...] = (
            self._table_grid_step,
            self._plot_step,
            self._export_step,
        )
        self._row_stages: tuple[Callable[[str], bool], ...] | None = None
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
        image = rig.services.image
        export = rig.services.export
        self._signals = (
            (grid.tilesReady, self._on_tiles),
            (grid.failed, self._on_failed),
            (plot.failed, self._on_plot_failed),
            (rig.window.plot_panel().controller.pointsChanged, self._on_plot_points),
            (image.failed, self._on_image_failed),
            # after the panel's slot, which hands the layers to the canvas
            (rig.window.image_panel().controller.layersChanged, self._on_image_layers),
            (export.finished, self._on_export_finished),
            (export.failed, self._on_export_failed),
        )
        for signal, slot in self._signals:
            signal.connect(slot)
        real_start = export.start

        def start(file_id: int, spec: Any, *, label: str) -> int:
            self._export_specs[_out_key(spec.out_path)] = spec
            return int(real_start(file_id, spec, label=label))

        export.start = start  # type: ignore[method-assign]
        self._export = export

    def close(self) -> None:
        for signal, slot in self._signals:
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        with contextlib.suppress(AttributeError):
            del self._export.start

    # The grid opens when the row is selected, while the walk still waits for the Inspector:
    # its failures are recorded from the selection on (the first viewport's kinds), and from
    # Ctrl/⌘+End on for the end's.
    def _on_tiles(self, delivery: Any) -> None:
        if delivery.path == self._shown():
            self._stage_kinds.update(f.error.kind for f in delivery.failed)

    def _on_failed(self, failed: Any) -> None:
        if failed.path == self._shown() and failed.error.kind != "Cancelled":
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

    def _on_image_failed(self, failed: Any) -> None:
        if self._image_stage == "show" and failed.error.kind != "Cancelled":
            self._image_kinds.add(failed.error.kind)

    def _on_image_layers(self) -> None:
        canvas = self.rig.window.image_panel().canvas()
        if self._image_stage != "show" or self._image_drawn_ns is not None or canvas is None:
            return
        if canvas.drawn_pieces("overview"):  # a frame that starts from now on draws it
            self._image_drawn_ns = time.perf_counter_ns()

    def _on_export_finished(self, done: Any) -> None:
        if isinstance(done, DataExportDone):
            summary = f"{done.rows} rows, {done.nbytes} B"
            self._export_ends[_out_key(done.out_path)] = ("done", summary)

    def _on_export_failed(self, failed: Any) -> None:
        if isinstance(failed, DataExportFailed):
            error = failed.error
            self._export_ends[_out_key(failed.out_path)] = (error.kind, error.user_message)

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

    def _actions_pending(self) -> bool:
        """The window updates its actions' states on a 0 ms timer after a change: a user's
        command comes after that pass, so the walk reads an action's state once it has run (it
        read it a pass early when I/O results came in batches)."""
        return bool(self.rig.window._actions_timer.isActive())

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
            if self._row_stages is None:
                self._row_stages = self._stages_for(current)
            while self._stage_i < len(self._row_stages):
                if not self._row_stages[self._stage_i](current) or self.failure is not None:
                    return
                self._stage_i += 1
            self.selected += 1
            self._current = None
            self._row_stages = None
            self._table = None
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
        self._stage_i = 0
        self._has_grid = False
        self._stage_kinds = set()
        rig.view.select_flat(flat)
        self._attrs = None
        self._wait_for(f"the inspector and summary of {path}")

    def _shown(self) -> str | None:
        """The path the center shows for the current row: its table target or itself."""
        return self._table if self._table is not None else self._current

    def _stages_for(self, path: str) -> tuple[Callable[[str], bool], ...]:
        """The steps of the selected row: a dataset's, a pandas key's table steps (its group's
        NodeInfo has ``table_kind``, 5b 3.6.1), else none."""
        kind = self.kinds.get(path)
        if kind == Kind.DATASET:
            return self._stages
        if kind == Kind.GROUP:
            info = self.rig.window.inspector().info()
            if info is not None and info.table_kind is not None:
                self._table = table_target(path)
                self.tables_shown.append(path)
                return self._table_stages
        return ()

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
            self._has_grid = (
                c.phase == "ready"
                and not grid.isHidden()
                and c.rows.count > 0
                and c.layout.visual_count > 0
            )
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

    def _table_grid_step(self, path: str) -> bool:
        """A pandas key's Data tab (5b 8.5): wait until the center shows its table's grid with
        the first viewport filled, or its designed state. True when done."""
        window = self.rig.window
        panel = window.grid_panel()
        c = panel.controller
        target = self._table
        if self._grid_stage is None:
            if window.center().page() != "data" and self._actions_pending():
                return False
            self._grid_stage = "table"
            self._has_grid = False
            if window.center().page() != "data":
                action = window.registry.action("view.center_data")
                if not action.isEnabled():
                    self._fail(f"{path}: View > Show Data is disabled on its table")
                    return False
                action.trigger()
            self._wait_for(f"the table of {path}")
        if not (
            window.table_shown() == (self.fid, path)
            and window.center().page() == "data"
            and panel.current() == (self.fid, target)
            and c.phase not in ("idle", "opening")
            and viewport_filled(c, panel.grid)
        ):
            self._what = (
                f"the table of {path} ({_grid_state(window)}; table shown "
                f"{window.table_shown()}, viewport filled {viewport_filled(c, panel.grid)})"
            )
            self._overdue()
            return False
        grid = panel.grid
        self.table_grid_outcomes.append(
            GridOutcome(path, "first", str(c.phase), frozenset(self._stage_kinds))
        )
        self._has_grid = (
            c.phase == "ready"
            and not grid.isHidden()
            and c.rows.count > 0
            and c.layout.visual_count > 0
        )
        self._grid_stage = None
        return True

    def _plot_step(self, path: str) -> bool:
        """The Plot tab of the selected dataset (M4 8.7): View > Show Plot, wait for the first
        painted curve, the empty state or the error state (:meth:`_plot_outcome`), then the
        Data tab again. True when done."""
        window = self.rig.window
        if self._plot_stage is None:
            if self._actions_pending():
                return False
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
            if self._actions_pending():  # View > Show Data below
                return False
            kinds = set(self._plot_kinds)
            c = panel.controller
            if outcome == "error":
                error = c.error if c.error is not None else panel._inspect_error
                if error is not None:
                    kinds.add(error.kind)
            plotted = PlotOutcome(path, outcome, str(c.phase), frozenset(kinds))
            (self.plot_outcomes if self._table is None else self.table_plot_outcomes).append(
                plotted
            )
            self._plot_stage = "back"
            action = window.registry.action("view.center_data")
            if not action.isEnabled():
                self._fail(f"{path}: View > Show Data is disabled")
                return False
            action.trigger()
            self._wait_for(f"the Data tab of {path} again")
            return False
        if not (
            window.center().page() == "data"
            and window.grid_panel().current() == (self.fid, self._shown())
        ):
            self._what = f"the Data tab of {path} again ({_plot_state(window)})"
            self._overdue()
            return False
        self._plot_stage = None
        return True

    def _plot_outcome(self, _path: str) -> str | None:
        """``"curve"``, ``"empty"`` or ``"error"`` once the Plot tab shows the plot of the
        current row (its table target for a pandas key) that way (its page applied); None while
        it is still loading or has drawn nothing."""
        window = self.rig.window
        panel = window.plot_panel()
        c = panel.controller
        if window.center().page() != "plot" or panel.current() != (self.fid, self._shown()):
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

    # -- M5a 8.5: the image -----------------------------------------------------------------
    def _image_step(self, path: str) -> bool:
        """The Image tab of the selected dataset when ``image_shape`` of its ``NodeInfo`` gives
        one (View > Show Image enabled exactly then): wait for the first frame after the
        overview was drawn, the empty state or the error state, then the Data tab again."""
        window = self.rig.window
        action = window.registry.action("view.center_image")
        if self._image_stage is None:
            info = window.inspector().info()  # None: its inspection failed (no Image tab)
            self._image_expected = info is not None and image_shape(info) is not None
            self._image_stage = "offer"
            self._wait_for(f"View > Show Image of {path} enabled == {self._image_expected}")
        if self._image_stage == "offer":
            if self._actions_pending():
                return False
            if action.isEnabled() != self._image_expected:
                self._overdue()
                return False
            if not self._image_expected:
                self._image_stage = None
                return True
            self._image_stage = "show"
            self._image_kinds = set()
            self._image_drawn_ns = None
            self.image_shows.append(path)
            action.trigger()
            self._wait_for(f"the image of {path}")
            return False
        panel = window.image_panel()
        if self._image_stage == "show":
            outcome = self._image_outcome(path)
            if outcome is None:
                c = panel.controller
                self._what = (
                    f"the image of {path} (center {window.center().page()}; image "
                    f"{panel.current()} phase {c.phase} status {c.status_text()!r})"
                )
                self._overdue()
                return False
            if self._actions_pending():  # View > Show Data below
                return False
            c = panel.controller
            kinds = set(self._image_kinds)
            if outcome == "error" and c.error is not None:
                kinds.add(c.error.kind)
            self.image_outcomes.append(ImageOutcome(path, outcome, str(c.phase), frozenset(kinds)))
            self._image_stage = "back"
            back = window.registry.action("view.center_data")
            if not back.isEnabled():
                self._fail(f"{path}: View > Show Data is disabled")
                return False
            back.trigger()
            self._wait_for(f"the Data tab of {path} after its image")
            return False
        if not (
            window.center().page() == "data" and window.grid_panel().current() == (self.fid, path)
        ):
            self._overdue()
            return False
        self._image_stage = None
        return True

    def _image_outcome(self, path: str) -> str | None:
        """``"paint"`` (a canvas frame started after the overview was first drawn), ``"empty"``
        or ``"error"`` once the Image tab shows ``path``; None while it is still loading."""
        window = self.rig.window
        panel = window.image_panel()
        c = panel.controller
        if window.center().page() != "image" or panel.current() != (self.fid, path):
            return None
        if c.phase in ("empty", "error"):
            return str(c.phase)
        since = self._image_drawn_ns
        if c.phase not in IMAGE_ACTIVE or panel.canvas() is None or since is None:
            return None
        painted = any(
            part == "image" and start >= since for part, start, _ms in panel.paint_trace.entries()
        )
        return "paint" if painted else None

    def image_refusals(self) -> set[tuple[str, str]]:
        return {(o.path, kind) for o in self.image_outcomes for kind in o.kinds}

    # -- M5a 8.5: the statistics pane --------------------------------------------------------
    def _stats_step(self, path: str) -> bool:
        """For the first dataset with a grid and every :data:`STATS_EVERY`-th after it: View >
        Show Column Statistics until the rows of the grid's target settle, then hidden."""
        if not self._has_grid:
            return True
        window = self.rig.window
        action = window.registry.action("view.column_stats")
        ctl = window.stats_controller()
        if self._stats_stage is None:
            self.grids += 1
            if (self.grids - 1) % STATS_EVERY != 0:
                return True
            if not action.isEnabled() or action.isChecked():
                self._fail(f"{path}: View > Show Column Statistics is not available to show")
                return False
            action.trigger()
            self._stats_stage = "shown"
            self._wait_for(f"the statistics of {path}")
            return False
        if self._stats_stage == "shown":
            target = window.grid_panel().controller.stats_selection()
            refs = target.refs
            rows = ctl.rows
            if refs:
                settled = [r.ref for r in rows] == list(refs) and all(
                    r.phase in STATS_DONE for r in rows
                )
            else:
                settled = ctl.empty_text is not None
            if not (ctl.active and not ctl.pending() and settled):
                self._what = (
                    f"the statistics of {path} (active {ctl.active}, rows "
                    f"{[(r.label, r.phase) for r in rows]}, empty {ctl.empty_text!r})"
                )
                self._overdue()
                return False
            kinds = frozenset(r.error.kind for r in rows if r.error is not None)
            phases = tuple(str(r.phase) for r in rows) if refs else ("empty",)
            self.stats_outcomes.append(StatsOutcome(path, phases, kinds))
            action.trigger()
            self._stats_stage = "hidden"
            self._wait_for(f"the statistics pane of {path} hidden")
            return False
        if ctl.active or window.stats_pane().isVisible():
            self._overdue()
            return False
        self._stats_stage = None
        return True

    def stats_refusals(self) -> set[tuple[str, str]]:
        return {(o.path, kind) for o in self.stats_outcomes for kind in o.kinds}

    # -- M5a 8.5: the exports ----------------------------------------------------------------
    def _export_step(self, path: str) -> bool:
        """The first :data:`EXPORT_ROWS` × :data:`EXPORT_COLS` cells of the grid selected and
        exported to CSV, then to NPY unless the dialog refuses it; each file read back and
        deleted (:meth:`_check_export`)."""
        if not self._has_grid:
            return True
        window = self.rig.window
        gc = window.grid_panel().controller
        if self._export_stage is None:
            rows = min(EXPORT_ROWS, int(gc.rows.count))
            cols = min(EXPORT_COLS, int(gc.layout.visual_count))
            self._export_shape = (rows, cols)
            self._last_csv = None
            gc.selection.click(0, 0)
            if rows * cols > 1:
                gc.selection.shift_click(rows - 1, cols - 1)
            # a table: CSV only (5b 8.5; NPY refuses its object columns, M5a's rules)
            self._export_formats = ["csv", "npy"] if self._table is None else ["csv"]
            self._export_stage = "open"
            self._wait_for(f"Data > Export Data… of {path}")
        if self._export_stage == "open":
            if not self._export_formats:
                self._export_stage = None
                return True
            action = window.registry.action("data.export")
            if not action.isEnabled():
                self._overdue()
                return False
            action.trigger()
            self._export_stage = "dialog"
            self._wait_for(f"the Export Data dialog of {path}")
            return False
        if self._export_stage == "dialog":
            dialog = window.export_dialog()
            if dialog is None or not dialog.isVisible():
                self._overdue()
                return False
            fmt = self._export_formats.pop(0)
            rows, cols = self._export_shape
            dialog.set_scope("selection" if rows * cols > 1 else "dataset")
            dialog.format_buttons[fmt].click()
            problem = dialog.problem()
            if fmt == "npy" and problem is not None:
                self.npy_refused.append((path, problem))
                dialog.close()
                self._export_stage = "closing"
                self._wait_for(f"the Export Data dialog of {path} closed")
                return False
            self._exported += 1
            out = self.export_dir / f"{self._exported}.{fmt}"
            self._export_out = out
            if not dialog.export_to(str(out)):
                self._fail(f"{path}: {fmt} export refused: {problem} {dialog.refusal_text()}")
                return False
            self._export_stage = "running"
            self._wait_for(f"the {fmt} export of {path}")
            return False
        if self._export_stage == "closing":
            if window.export_dialog() is not None:
                self._overdue()
                return False
            self._export_stage = "open"
            return False
        written = self._export_out
        assert written is not None
        end = self._export_ends.get(_out_key(written))
        if end is None or window.export_dialog() is not None:
            self._overdue()
            return False
        kind, text = end
        for box in window.export_boxes():  # a failure's non-modal box
            box.close()
        if window.export_boxes():
            self._overdue()
            return False
        suffix = written.suffix[1:]
        if kind == "done":
            problem = self._check_export(path, written, suffix)
            if problem is not None:
                self._fail(problem)
                return False
        exported = ExportOutcome(path, suffix, kind, text, self._export_shape)
        (self.export_outcomes if self._table is None else self.table_export_outcomes).append(
            exported
        )
        with contextlib.suppress(FileNotFoundError):
            written.unlink()  # at once (13 L-4)
        self._export_out = None
        self._export_stage = "open"
        return False

    def _check_export(self, path: str, out: Path, fmt: str) -> str | None:
        """Read the exported file back; the problem found, or None. CSV: a header line and one
        record per row, each a row number and one field per column; NPY (``mmap_mode="r"``):
        the rows, and the columns as the second axis or the fields; the numeric columns of
        the CSV written before equal to the NPY's values."""
        rows, cols = self._export_shape
        spec = self._export_specs.get(_out_key(out))
        if spec is None:
            return f"{path}: no ExportSpec was started for {out.name}"
        if fmt == "csv":
            limit = csv.field_size_limit()
            csv.field_size_limit(max(limit, CSV_FIELD_MAX))  # zoo's long texts exceed 128 KiB
            try:
                with out.open(encoding="utf-8", newline="") as fh:
                    records = list(csv.reader(fh))
            finally:
                csv.field_size_limit(limit)
            if len(records) != rows + 1:
                return f"{path}: {len(records)} CSV records for {rows} rows and a header"
            bad = [len(r) for r in records if len(r) != cols + 1]
            if bad:
                return f"{path}: CSV records of {sorted(set(bad))} fields, not {cols + 1}"
            self._last_csv = records
            if self._table is not None:
                return self._compare_table_csv(path, records, spec)
            return None
        arr = np.load(out, mmap_mode="r")
        try:
            return self._compare_npy(path, arr, spec, rows, cols)
        finally:
            mm = getattr(arr, "_mmap", None)
            del arr
            if mm is not None:
                mm.close()

    def _compare_npy(self, path: str, arr: Any, spec: Any, rows: int, cols: int) -> str | None:
        names = arr.dtype.names
        if arr.shape[:1] != (rows,):
            return f"{path}: NPY shape {arr.shape} for {rows} rows"
        if names is not None:
            ok = arr.ndim == 1 and len(names) == cols
        else:  # an array dtype's dimensions follow (a vector of 3 x 4 arrays: (rows, 3, 4))
            ok = cols == 1 or (arr.ndim >= 2 and arr.shape[1] == cols)
        if not ok:
            return f"{path}: NPY shape {arr.shape}, fields {names} for {rows} x {cols}"
        records = self._last_csv
        if records is None:
            return None
        for j in range(cols):
            column = spec.columns[j] if names is not None else spec.columns[0]
            if column.kind not in NUMBER_KINDS:
                continue
            values = arr[names[j]] if names is not None else (arr[:, j] if arr.ndim == 2 else arr)
            if values.dtype.kind not in "iuf" or values.ndim != 1:
                continue
            for i in range(rows):
                text = records[i + 1][j + 1]
                want = values[i]
                got = values.dtype.type(text)
                same = got == want or (
                    values.dtype.kind == "f" and math.isnan(float(got)) and math.isnan(float(want))
                )
                if not same:
                    return f"{path}: row {i} column {j}: CSV {text!r} but NPY {want!r}"
        return None

    def _compare_table_csv(self, path: str, records: list[list[str]], spec: Any) -> str | None:
        """A table's CSV against the h5py oracle (5b 8.5's round trip): each numeric column
        whose header names one column of the oracle exactly once, value by value."""
        oracle = self.oracles.get(path)
        if oracle is None:
            return f"{path}: no oracle was read for its table"
        header = records[0][1:]
        rows = len(records) - 1
        compared = 0
        for j, name in enumerate(header):
            column = spec.columns[j] if j < len(spec.columns) else None
            values = oracle.columns.get(name)
            if column is None or column.kind not in NUMBER_KINDS or header.count(name) != 1:
                continue
            if values is None or values.ndim != 1 or values.dtype.kind not in "iuf":
                continue
            if oracle.order.count(name) != 1:
                continue
            for i in range(rows):
                text = records[i + 1][j + 1]
                want = values[i]
                try:
                    got = values.dtype.type(text)
                except ValueError:
                    return f"{path}: row {i} column {name!r}: CSV {text!r} is no number"
                same = got == want or (
                    values.dtype.kind == "f" and math.isnan(float(got)) and math.isnan(float(want))
                )
                if not same:
                    return f"{path}: row {i} column {name!r}: CSV {text!r} but h5py {want!r}"
            compared += 1
        self.table_compared[path] = compared
        return None

    def export_refusals(self) -> set[tuple[str, str, str]]:
        return {(o.path, o.fmt, o.kind) for o in self.export_outcomes if o.kind != "done"}

    def plot_refusals(self) -> set[tuple[str, str]]:
        return {(o.path, kind) for o in self.plot_outcomes for kind in o.kinds}

    def _note_stage(self, path: str, stage: str, phase: str) -> None:
        self.grid_outcomes.append(GridOutcome(path, stage, phase, frozenset(self._stage_kinds)))

    def refusals(self) -> Counter[str]:
        """Error kinds over the viewports the walk reached (one per kind and viewport)."""
        return Counter(kind for o in self.grid_outcomes for kind in o.kinds)


def _out_key(path: str | Path) -> str:
    """An export target as the dialog and the service name it (``normcase(abspath)``)."""
    return os.path.normcase(os.path.abspath(str(path)))


@dataclass(frozen=True)
class ImageOutcome:
    """One dataset's Image tab in the walk: ``"paint"``, ``"empty"`` or ``"error"``, the
    controller's phase then and the error kinds met while the walk waited."""

    path: str
    outcome: str
    phase: str
    kinds: frozenset[str]


@dataclass(frozen=True)
class StatsOutcome:
    """One showing of the statistics pane: the rows' phases (``("empty",)`` for the pane's
    empty text) and the error kinds of failed rows."""

    path: str
    phases: tuple[str, ...]
    kinds: frozenset[str]


@dataclass(frozen=True)
class ExportOutcome:
    """One export of the walk: ``"done"`` or the failure's error kind, its text or summary,
    and the selection's (rows, columns)."""

    path: str
    fmt: str
    kind: str
    text: str
    shape: tuple[int, int]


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
# Milestone 5b 8.5: the tables, the search and the spies
# ---------------------------------------------------------------------------------------------
#: The pandas keys each file holds (every one plans as a table: ``table_kind`` is set).
EXPECTED_TABLES: Final[dict[str, int]] = {"pandas_store.h5": 13}
#: The whole-file search after each walk (the file alone open, so the selection's file is
#: searched; a file the window could not open leaves no file to search): ``(phase, matches,
#: links, groups, errors, stopped)`` per (file, attribute names and values matched). The
#: in-process search of the same file (``tests.fakes.search.run_search``, before the window
#: opens it) gives the same numbers for every file core opens.
SEARCH_QUERY: Final = "a"
_NO_FILE: Final = ("idle", 0, 0, 0, 0, None)
EXPECTED_SEARCH: Final[dict[tuple[str, bool], tuple[str, int, int, int, int, str | None]]] = {
    ("bad_base.h5", False): ("done", 7, 15, 6, 0, None),
    ("bad_corrupt.h5", False): ("done", 7, 15, 6, 0, None),
    ("bad_corrupt_header.h5", False): ("done", 7, 15, 6, 1, None),
    ("bad_empty.h5", False): _NO_FILE,
    ("bad_filter.h5", False): ("done", 1, 2, 1, 0, None),
    ("bad_hdf4.hdf", False): _NO_FILE,
    ("bad_matv5.mat", False): _NO_FILE,
    ("bad_netcdf3.nc", False): _NO_FILE,
    ("bad_not_hdf5.bin", False): _NO_FILE,
    ("bad_truncated.h5", False): ("done", 7, 15, 6, 0, None),
    ("bad_truncated_noopen.h5", False): _NO_FILE,
    ("big_table.h5", False): ("done", 1, 1, 1, 0, None),
    ("huge_contig.h5", False): ("done", 0, 3, 1, 0, None),
    ("huge_sparse.h5", False): ("done", 1, 5, 1, 0, None),
    ("pandas_store.h5", False): ("done", 102, 203, 30, 0, None),
    ("wide_group.h5", False): ("done", 3, 21_096, 1_028, 0, None),
    ("mat73.mat", False): ("done", 0, 1, 1, 0, None),
    ("userblock.h5", False): ("done", 1, 1, 1, 0, None),
    ("vds_src_0.h5", False): ("done", 1, 1, 1, 0, None),
    ("vds_src_1.h5", False): ("done", 1, 1, 1, 0, None),
    ("vds_src_2.h5", False): ("done", 1, 1, 1, 0, None),
    ("vds_src_3.h5", False): ("done", 1, 1, 1, 0, None),
    # x86_64 Linux's zoo.h5 has /dtypes/longdouble too: one more link, no match of "a"
    ("zoo.h5", False): ("done", 55, 5_156 + ZOO_LONGDOUBLE, 5_022, 0, None),
    ("zoo.h5", True): ("done", 448, 5_156 + ZOO_LONGDOUBLE, 5_022, 0, None),
    ("zoo_external.h5", False): ("done", 1, 1, 1, 0, None),
    ("zoo_external.raw", False): _NO_FILE,
}


def search_options(file_name: str) -> tuple[bool, ...]:
    """Names only, and for zoo.h5 also attribute names and values (8.5)."""
    return (False, True) if file_name == "zoo.h5" else (False,)


def core_search(path: Path, attrs: bool) -> tuple[str, int, int, int, int, str | None] | None:
    """The search of :data:`SEARCH_QUERY` run in this process (None: core cannot open it)."""
    from tests.fakes.search import run_search
    from tinyh5.services.search_types import SearchSpec

    try:
        run = run_search(path, SearchSpec(1, SEARCH_QUERY, attrs, attrs))
    except TinyH5Error:
        return None
    done = run.done
    return ("done", len(run.hits()), done.links, done.groups, done.errors, done.stopped)


def table_oracles(path: Path) -> dict[str, Any]:
    """Every pandas key of ``path`` (a group with a ``pandas_type`` attribute) and its h5py
    oracle (``tests.core.table_oracle``), read before the window opens the file."""
    import h5py

    from tests import guard
    from tests.core.table_oracle import oracle_table

    keys: list[str] = []
    out: dict[str, Any] = {}
    with guard.allow_direct_reads(), h5py.File(path, "r") as f:

        def visit(name: str, obj: object) -> None:
            if isinstance(obj, h5py.Group) and "pandas_type" in obj.attrs:
                keys.append("/" + name)

        f.visititems(visit)
        for key in sorted(keys):
            out[key] = oracle_table(f, key)
    return out


def spy_scan_specs(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every ``ScanSpec`` built in this process from now on (rule 65)."""
    from tinyh5.services.plot_types import ScanSpec

    built: list[Any] = []
    real = ScanSpec.__post_init__

    def recording(spec: ScanSpec) -> None:
        real(spec)
        built.append(spec)

    monkeypatch.setattr(ScanSpec, "__post_init__", recording)
    return built


def spy_scan_requests(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The keywords of every scan-type request sent to the worker (``SCAN``, ``M4_RANGE``,
    ``IMAGE_OVERVIEW``, ``IMAGE_REGION``, ``EXPORT``... named by :data:`SCAN_OPS`)."""
    worker = rig.services.worker
    real = worker.submit
    sent: list[Any] = []

    def submit(op: WOp, *args: Any, **kwargs: Any) -> Any:
        if op in SCAN_OPS:
            sent.append(kwargs)
        return real(op, *args, **kwargs)

    monkeypatch.setattr(worker, "submit", submit)
    return sent


#: The worker requests that read a column or an image: none may name a table target (rule 65).
SCAN_OPS: Final = frozenset({WOp.SCAN, WOp.M4_RANGE, WOp.IMAGE_OVERVIEW, WOp.IMAGE_REGION})


def search_through_window(
    rig: Rig, fid: int, attrs: bool
) -> tuple[str, int, int, int, int, str | None]:
    """The file row selected, :data:`SEARCH_QUERY` typed into the Search Results pane's field
    with attribute names and values matched or not (its Options menu), Return; waited to the
    end or the designed state: ``(phase, matches, links, groups, errors, stopped)``."""
    window = rig.window
    action = window.registry.action("view.search_results")
    if not action.isChecked():
        action.trigger()
    pane = window.search_pane()
    rig.qtbot.waitUntil(pane.isVisible, timeout=WAIT_MS)
    pane.attr_names_action.setChecked(attrs)
    pane.attr_values_action.setChecked(attrs)
    rig.view.select_flat(rig.flat(fid, "/"))
    rig.qtbot.waitUntil(
        lambda: (ref := rig.view.current_ref()) is not None and ref.file_id == fid,
        timeout=WAIT_MS,
    )
    controller = pane.controller
    pane.field.setText(SEARCH_QUERY)
    QTest.keyClick(pane.field, Qt.Key.Key_Return)
    rig.qtbot.waitUntil(
        lambda: controller.state().phase != "running" and controller.pending() == 0,
        timeout=WAIT_MS,
    )
    state = controller.state()
    got = (
        str(state.phase),
        int(state.matches),
        int(state.links),
        int(state.groups),
        int(state.errors),
        state.stopped,
    )
    assert controller.model.rowCount() == state.matches, state
    assert state.attributes == attrs or state.phase == "idle", state
    assert state.has_file == (state.phase != "idle"), state
    return got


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
def test_walk_every_object(  # noqa: PLR0917  (pytest passes fixtures positionally)
    make_rig: Callable[..., Rig],
    fixtures: FixtureStore,
    file_name: str,
    record_property: Callable[[str, object], None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    export_dir = tmp_path / "exports"
    export_dir.mkdir()
    require_free_disk(export_dir, EXPORT_WRITE_BYTES, what="the walk's exports", export=True)
    paths = ci_files(fixtures)
    target = next(p for p in paths if p.name == file_name)
    # before the window opens anything (HDF5 shares one file object per process)
    expected = core_walk(target)
    searches = {attrs: core_search(target, attrs) for attrs in search_options(file_name)}
    oracles = table_oracles(target) if file_name in EXPECTED_TABLES else {}
    scans = spy_scan_specs(monkeypatch)
    # a file with pandas keys is walked in a 1200 x 800 window: at the 796 px default the
    # center is 202 px wide and a table's index and row labels (53 + 161 px for /fixed) leave
    # its cells no width, so no tile would be read
    rig = make_rig(plot_ready=file_name in EXPECTED_TABLES)
    worker_requests = spy_scan_requests(rig, monkeypatch)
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
    walker = Walker(rig, fid, file_name, export_dir, oracles)
    try:
        walker.run(rig.qtbot)
    finally:
        walker.close()
    walked_s = time.perf_counter() - t0
    refusals = walker.refusals()
    plotted = Counter(o.outcome for o in walker.plot_outcomes)
    imaged = Counter(o.outcome for o in walker.image_outcomes)
    exported = Counter(f"{o.fmt}:{o.kind}" for o in walker.export_outcomes)
    summary = (
        f"{file_name}: {len(walker.visited):,} links visited, {walker.selected:,} rows "
        f"selected, {walker.shown_more:,} Show more ({len(walker.attr_errors)} refused or "
        f"failed), {len(walker.datasets_selected):,} datasets shown in the grid "
        f"({len(walker.grid_outcomes):,} viewports, refusals {dict(sorted(refusals.items()))}), "
        f"{len(walker.plot_outcomes):,} plots ({dict(sorted(plotted.items()))}, refusals "
        f"{sorted(walker.plot_refusals())}), {len(walker.image_outcomes):,} images "
        f"({dict(sorted(imaged.items()))}, refusals {sorted(walker.image_refusals())}), "
        f"{len(walker.stats_outcomes):,} statistics panes (refusals "
        f"{sorted(walker.stats_refusals())}), {len(walker.export_outcomes):,} exports "
        f"({dict(sorted(exported.items()))}; {len(walker.npy_refused):,} NPY refused by the "
        f"dialog), {len(walker.tables_shown):,} pandas tables (grids "
        f"{Counter(o.phase for o in walker.table_grid_outcomes)}, plots "
        f"{Counter(o.outcome for o in walker.table_plot_outcomes)}, CSV exports "
        f"{Counter(o.kind for o in walker.table_export_outcomes)}, oracle columns compared "
        f"{sum(walker.table_compared.values())}), {len(rig.errors):,} errors delivered, "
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

    # Milestone 5b (4.5 #6): a pandas key's group row shows its table (a table target) on the
    # tab last chosen; only table targets of GROUP rows the walk selected, compared apart from
    # the datasets' views (the table views themselves are 8.5's additions)
    groups = {p for p in walker.to_select if walker.kinds.get(p) == Kind.GROUP}
    tables = [split_target(p) for p in [*grid_opens, *plot_shows]]
    assert {target[0] for target in tables if target is not None} <= groups, tables
    grid_opens = [p for p in grid_opens if not is_table_target(p)]
    plot_shows = [p for p in plot_shows if not is_table_target(p)]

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
    required = EXPECTED_PLOT_REFUSALS.get(file_name, frozenset())
    optional = OPTIONAL_PLOT_REFUSALS.get(file_name, frozenset())
    met_plot = walker.plot_refusals()
    assert required <= met_plot <= required | optional, [o for o in walker.plot_outcomes if o.kinds]
    for plot_outcome in walker.plot_outcomes:  # a refusal is shown as the plot's error state
        if plot_outcome.kinds:
            assert plot_outcome.outcome == "error", plot_outcome

    # M5a 8.5: the image of every dataset image_shape names, the designed refusals only, each
    # shown as the image's error state; the statistics and the exports likewise
    assert [o.path for o in walker.image_outcomes] == walker.image_shows
    met_image = walker.image_refusals()
    assert met_image == EXPECTED_IMAGE_REFUSALS.get(file_name, frozenset()), [
        o for o in walker.image_outcomes if o.kinds or o.outcome == "error"
    ]
    for image_outcome in walker.image_outcomes:
        assert (image_outcome.outcome == "error") == bool(image_outcome.kinds), image_outcome
    met_stats = walker.stats_refusals()
    assert met_stats == EXPECTED_STATS_REFUSALS.get(file_name, frozenset()), walker.stats_outcomes
    met_export = walker.export_refusals()
    assert met_export == EXPECTED_EXPORT_REFUSALS.get(file_name, frozenset()), [
        o for o in walker.export_outcomes if o.kind != "done"
    ]
    assert len(walker.npy_refused) == EXPECTED_NPY_REFUSED.get(file_name, 0), walker.npy_refused
    for _dataset, text in walker.npy_refused:
        assert text.startswith(NPY_REFUSAL_PREFIX), text
    csv_paths = [o.path for o in walker.export_outcomes if o.fmt == "csv"]
    assert len(csv_paths) == walker.grids, (len(csv_paths), walker.grids)  # one per grid
    assert len(walker.stats_outcomes) == math.ceil(walker.grids / STATS_EVERY)
    # Milestone 5b 8.5: every pandas key's table (h5py finds the keys), its Data tab, its Plot
    # tab and its CSV, the designed states only; no ScanSpec or scan request names a target
    assert sorted(walker.tables_shown) == sorted(oracles), (walker.tables_shown, sorted(oracles))
    assert len(walker.tables_shown) == EXPECTED_TABLES.get(file_name, 0), walker.tables_shown
    for table_grid in walker.table_grid_outcomes:  # "empty": the table without rows
        assert not table_grid.kinds, table_grid
        assert table_grid.phase in ("ready", "empty"), table_grid
    assert [o.path for o in walker.table_plot_outcomes] == walker.tables_shown
    for table_plot in walker.table_plot_outcomes:
        assert table_plot.outcome in ("curve", "empty"), table_plot
        assert not table_plot.kinds, table_plot
    for table_export in walker.table_export_outcomes:
        assert (table_export.fmt, table_export.kind) == ("csv", "done"), table_export
    assert len(walker.table_export_outcomes) == len(walker.table_compared)
    if walker.tables_shown:
        assert sum(walker.table_compared.values()) > 0, walker.table_compared
    assert not [s for s in scans if holds_nul(s)], "a ScanSpec names a table target (rule 65)"
    assert not [r for r in worker_requests if holds_nul(r)], "a scan request names a target"
    assert not list(export_dir.iterdir()), sorted(p.name for p in export_dir.iterdir())
    assert not list(export_dir.glob(f"*{EXPORT_PART_SUFFIX}"))

    # Milestone 5b 8.5: a whole-file search for "a" through the window, the file alone open
    for open_id, _name in model.files():
        if open_id != fid:
            rig.browse.close_file(open_id)
    rig.qtbot.waitUntil(lambda: [f for f, _n in model.files()] == [fid], timeout=WAIT_MS)
    for attrs, in_process in searches.items():
        got = search_through_window(rig, fid, attrs)
        record_property(f"robustness_search_{int(attrs)}", repr(got))
        sys.stdout.write(f"{file_name}: search 'a' (attributes {attrs}): {got}\n")
        assert got == EXPECTED_SEARCH[(file_name, attrs)], got
        if in_process is not None:  # the worker's search equals the in-process one
            assert got == in_process, (got, in_process)
    assert rig.internal_errors() == [], [f"{e.kind}: {e.detail}" for e in rig.internal_errors()]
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
